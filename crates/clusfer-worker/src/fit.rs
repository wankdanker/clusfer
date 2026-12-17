//! Do the weights fit? Checked before any engine starts, so a model too big for its GPUs
//! fails at once with a clear message instead of an engine crashing in a restart loop.
//!
//! The size comes from the Hugging Face file listing (the chosen quant's `.gguf` files, or
//! the top-level `.safetensors` files) or from a local file. The budget is what the plan
//! gives the instance: for vLLM `tp x mem x GPU memory`; for llama.cpp the memory of its
//! GPUs, or the machine's memory on CPU and Apple. Weights that do not fit a GPU budget are
//! an error; on CPU only a warning, since llama.cpp maps the file and runs (slowly) anyway.
//! Leaving less than a tenth of the budget (for the KV cache) is a warning. When the size
//! cannot be found (offline, a URL, an unknown layout) the check is skipped.

use crate::engine::{Kind, Plan};
use crate::hw::Hardware;
use crate::spec::ModelSpec;
use std::time::Duration;

const MIB: u64 = 1024 * 1024;
/// llama.cpp's default quant when a GGUF repo is named without one.
const DEFAULT_QUANT: &str = "Q4_K_M";

/// One file of a repo listing.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct RepoFile {
    #[serde(rename = "type")]
    pub kind: String,
    pub path: String,
    #[serde(default)]
    pub size: u64,
}

/// What the plan gives an instance, in MiB, and whether going over it is fatal.
pub fn budget_mib(plan: &Plan, hw: &Hardware) -> (u64, bool) {
    let gpu_mem: u64 = hw.gpus.iter().filter(|g| plan.gpus.contains(&g.index)).map(|g| g.mem_mib).sum();
    match plan.kind {
        Kind::Vllm => ((gpu_mem as f64 * plan.mem.unwrap_or(crate::engine::MEM_DEFAULT)) as u64, true),
        _ if gpu_mem > 0 => (gpu_mem, true),
        _ => (hw.mem_mib, false),
    }
}

/// `Ok(None)` if it fits, `Ok(Some(warning))` if it is tight or over a soft budget, `Err` if
/// it cannot fit.
pub fn verdict(label: &str, weights: u64, budget_mib: u64, strict: bool) -> Result<Option<String>, String> {
    let (w, b) = (weights / MIB, budget_mib);
    if b == 0 {
        return Ok(None);
    }
    let what = format!("{label}: the weights are {:.1} GiB and it has {:.1} GiB", w as f64 / 1024.0, b as f64 / 1024.0);
    if w > b {
        let hint = "use a smaller quant, more GPUs (gpus=, tp=), or a larger mem= share";
        return if strict {
            Err(format!("{what}; {hint}"))
        } else {
            Ok(Some(format!("{what}; it will page from disk")))
        };
    }
    if w * 10 > b * 9 {
        return Ok(Some(format!("{what}: little is left for the context (KV cache)")));
    }
    Ok(None)
}

/// The files llama.cpp loads for `quant` from a repo listing (all shards; no projectors).
pub fn gguf_files<'a>(files: &'a [RepoFile], quant: &str) -> Vec<&'a RepoFile> {
    let q = quant.to_ascii_lowercase();
    files
        .iter()
        .filter(|f| f.kind == "file")
        .filter(|f| {
            let p = f.path.to_ascii_lowercase();
            p.ends_with(".gguf") && !p.contains("mmproj") && has_token(&p, &q)
        })
        .collect()
}

/// `needle` in `hay` with no letter or digit right before or after it (`q4_k_m` is not in
/// `iq4_k_m.gguf`).
fn has_token(hay: &str, needle: &str) -> bool {
    hay.match_indices(needle).any(|(i, _)| {
        let before = hay[..i].chars().next_back();
        let after = hay[i + needle.len()..].chars().next();
        !before.is_some_and(|c| c.is_ascii_alphanumeric()) && !after.is_some_and(|c| c.is_ascii_alphanumeric())
    })
}

/// The weights vLLM loads from a repo listing: top-level safetensors, else PyTorch bins.
pub fn safetensors_files(files: &[RepoFile]) -> Vec<&RepoFile> {
    let top = |ext: &str| -> Vec<&RepoFile> {
        files.iter().filter(|f| f.kind == "file" && !f.path.contains('/') && f.path.ends_with(ext)).collect()
    };
    let st = top(".safetensors");
    if st.is_empty() { top(".bin") } else { st }
}

/// Size in bytes of what `source` loads on `kind`, if it can be found.
async fn weights_size(source: &str, kind: Kind) -> Option<u64> {
    let path = std::path::Path::new(source);
    if path.is_file() {
        return std::fs::metadata(path).ok().map(|m| m.len());
    }
    if source.starts_with("http://") || source.starts_with("https://") || path.is_dir() {
        return None;
    }
    let (repo, quant) = match source.split_once(':') {
        Some((r, q)) => (r, Some(q)),
        None => (source, None),
    };
    if repo.split('/').count() != 2 {
        return None;
    }
    let files = list(repo).await?;
    let chosen = match kind {
        Kind::LlamaCpp => gguf_files(&files, quant.unwrap_or(DEFAULT_QUANT)),
        _ => safetensors_files(&files),
    };
    let total: u64 = chosen.iter().map(|f| f.size).sum();
    (total > 0).then_some(total)
}

/// A Hugging Face repo's files (`HF_ENDPOINT` for a mirror, `HF_TOKEN` for gated repos).
async fn list(repo: &str) -> Option<Vec<RepoFile>> {
    let endpoint = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into());
    let url = format!("{}/api/models/{repo}/tree/main?recursive=true", endpoint.trim_end_matches('/'));
    let client = reqwest::Client::builder().timeout(Duration::from_secs(15)).build().ok()?;
    let mut req = client.get(&url);
    if let Ok(t) = std::env::var("HF_TOKEN")
        && !t.is_empty()
    {
        req = req.bearer_auth(t);
    }
    match req.send().await {
        Ok(r) if r.status().is_success() => r.json().await.ok(),
        Ok(r) => {
            tracing::debug!(%url, status = %r.status(), "no file listing; not checking the fit");
            None
        }
        Err(e) => {
            tracing::debug!(%url, error = %e, "no file listing; not checking the fit");
            None
        }
    }
}

/// Check every planned instance. Errors name each instance that cannot fit.
pub async fn check(specs: &[ModelSpec], plans: &[Plan], hw: &Hardware) -> Result<(), String> {
    let mut sizes = std::collections::HashMap::new();
    let mut errors = Vec::new();
    for p in plans.iter().filter(|p| p.kind != Kind::External) {
        let Some(source) = specs[p.spec].source.as_deref() else { continue };
        let key = (source.to_string(), p.kind == Kind::LlamaCpp);
        if !sizes.contains_key(&key) {
            sizes.insert(key.clone(), weights_size(source, p.kind).await);
        }
        let Some(weights) = sizes[&key] else {
            tracing::info!(instance = %p.label(), %source, "weights size unknown; not checking the fit");
            continue;
        };
        let (budget, strict) = budget_mib(p, hw);
        match verdict(&p.label(), weights, budget, strict) {
            Ok(None) => {
                tracing::info!(instance = %p.label(), weights_mib = weights / MIB, budget_mib = budget, "weights fit")
            }
            Ok(Some(w)) => tracing::warn!("{w}"),
            Err(e) => errors.push(e),
        }
    }
    if errors.is_empty() { Ok(()) } else { Err(errors.join("\n")) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hw::{Accel, Gpu};

    fn f(path: &str, size: u64) -> RepoFile {
        RepoFile { kind: "file".into(), path: path.into(), size }
    }

    #[test]
    fn picks_the_quant_files() {
        let files = vec![
            f("M-Q4_K_M.gguf", 100),
            f("M-IQ4_K_M.gguf", 90),
            f("M-Q8_0.gguf", 200),
            f("mmproj-M-Q4_K_M.gguf", 10),
            f("Q6_K/M-Q6_K-00001-of-00002.gguf", 300),
            f("Q6_K/M-Q6_K-00002-of-00002.gguf", 300),
            f("README.md", 1),
        ];
        let sum = |q: &str| gguf_files(&files, q).iter().map(|f| f.size).sum::<u64>();
        assert_eq!(sum("Q4_K_M"), 100);
        assert_eq!(sum("q8_0"), 200);
        assert_eq!(sum("Q6_K"), 600);
        assert_eq!(sum("Q5_K_M"), 0);
        let st = vec![
            f("model-00001-of-00002.safetensors", 5),
            f("model-00002-of-00002.safetensors", 5),
            f("original/x.safetensors", 9),
        ];
        assert_eq!(safetensors_files(&st).iter().map(|f| f.size).sum::<u64>(), 10);
        assert_eq!(safetensors_files(&[f("pytorch_model.bin", 7)]).len(), 1);
    }

    #[test]
    fn budgets_and_verdicts() {
        let hw = Hardware {
            accel: Accel::Cuda,
            gpus: (0..2).map(|i| Gpu { index: i, name: "g".into(), mem_mib: 24576 }).collect(),
            cpus: 8,
            mem_mib: 65536,
        };
        let plan = |kind, gpus: Vec<usize>, mem| Plan { spec: 0, model: "m".into(), kind, n: 0, gpus, mem, slots: 1 };
        assert_eq!(budget_mib(&plan(Kind::Vllm, vec![0, 1], Some(0.5)), &hw), (24576, true));
        assert_eq!(budget_mib(&plan(Kind::LlamaCpp, vec![1], None), &hw), (24576, true));
        assert_eq!(budget_mib(&plan(Kind::LlamaCpp, vec![], None), &hw), (65536, false));

        let gib = 1024 * MIB;
        assert_eq!(verdict("m/0", 10 * gib, 24576, true), Ok(None));
        assert!(verdict("m/0", 23 * gib, 24576, true).unwrap().unwrap().contains("little is left"));
        let err = verdict("m/0", 30 * gib, 24576, true).unwrap_err();
        assert!(err.contains("30.0 GiB") && err.contains("24.0 GiB"), "{err}");
        assert!(verdict("m/0", 30 * gib, 24576, false).unwrap().unwrap().contains("page from disk"));
    }
}
