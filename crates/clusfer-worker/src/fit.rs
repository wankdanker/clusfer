//! Do the weights fit? Checked before any engine starts, so a model too big for its GPUs
//! fails at once with a clear message instead of an engine crashing in a restart loop.
//!
//! The size comes from the Hugging Face file listing (the chosen quant's `.gguf` files, or
//! the top-level `.safetensors` files) or from a local file. The budget is what the plan
//! gives the instance: for vLLM `tp x mem x GPU memory`; for llama.cpp the memory of its
//! GPUs, or the machine's memory on CPU and Apple. Weights that do not fit a GPU budget are
//! an error; on CPU only a warning, since llama.cpp maps the file and runs (slowly) anyway.
//! Leaving too little of the budget is a warning: a tenth for llama.cpp (its KV cache), a
//! quarter for vLLM, which also needs room for activations, CUDA graphs and a KV cache for up
//! to 64 sequences (such a model may still run out of memory at start until `mem=` or
//! `max-len=` is tuned). When the size cannot be found (offline, a URL, an unknown layout)
//! the check is skipped.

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

/// The share of an instance's budget that should stay free beyond the weights.
pub fn headroom(kind: Kind) -> f64 {
    match kind {
        Kind::Vllm => 0.25,
        _ => 0.10,
    }
}

/// `Ok(None)` if it fits, `Ok(Some(warning))` if it is tight (less than `headroom` of the
/// budget left) or over a soft budget, `Err` if it cannot fit.
pub fn verdict(
    label: &str,
    weights: u64,
    budget_mib: u64,
    strict: bool,
    headroom: f64,
) -> Result<Option<String>, String> {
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
    if w as f64 > b as f64 * (1.0 - headroom) {
        return Ok(Some(format!(
            "{what}: little is left for the context (KV cache); if the engine runs out of memory, \
             lower max-len= or slots=, or raise mem="
        )));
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
/// Subfolders are left out on purpose: vLLM loads a repo's top level only, and subfolders
/// such as `original/` hold second copies that would double the size. A repo with weights
/// only in subfolders gives nothing here, so its check is skipped.
pub fn safetensors_files(files: &[RepoFile]) -> Vec<&RepoFile> {
    let top = |ext: &str| -> Vec<&RepoFile> {
        files.iter().filter(|f| f.kind == "file" && !f.path.contains('/') && f.path.ends_with(ext)).collect()
    };
    let st = top(".safetensors");
    if st.is_empty() { top(".bin") } else { st }
}

/// Size in bytes of what `source` loads on `kind`, if it can be found.
async fn weights_size(endpoint: &str, source: &str, kind: Kind) -> Option<u64> {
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
    let files = list(endpoint, repo).await?;
    let chosen = match kind {
        Kind::LlamaCpp => gguf_files(&files, quant.unwrap_or(DEFAULT_QUANT)),
        _ => safetensors_files(&files),
    };
    let total: u64 = chosen.iter().map(|f| f.size).sum();
    (total > 0).then_some(total)
}

/// A Hugging Face repo's files from `endpoint` (`HF_TOKEN` for gated repos).
async fn list(endpoint: &str, repo: &str) -> Option<Vec<RepoFile>> {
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

/// Check every planned instance. Errors name each instance that cannot fit. File listings
/// come from Hugging Face, or the mirror in `HF_ENDPOINT`.
pub async fn check(specs: &[ModelSpec], plans: &[Plan], hw: &Hardware) -> Result<(), String> {
    let endpoint = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into());
    check_at(&endpoint, specs, plans, hw).await
}

/// [`check`] with file listings from `endpoint`.
pub async fn check_at(endpoint: &str, specs: &[ModelSpec], plans: &[Plan], hw: &Hardware) -> Result<(), String> {
    let mut sizes = std::collections::HashMap::new();
    let mut errors = Vec::new();
    for p in plans.iter().filter(|p| !matches!(p.kind, Kind::External | Kind::Remote)) {
        let Some(source) = specs[p.spec].source.as_deref() else { continue };
        let key = (source.to_string(), p.kind == Kind::LlamaCpp);
        if !sizes.contains_key(&key) {
            sizes.insert(key.clone(), weights_size(endpoint, source, p.kind).await);
        }
        let Some(weights) = sizes[&key] else {
            tracing::info!(instance = %p.label(), %source, "weights size unknown; not checking the fit");
            continue;
        };
        let (budget, strict) = budget_mib(p, hw);
        match verdict(&p.label(), weights, budget, strict, headroom(p.kind)) {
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
        assert_eq!(verdict("m/0", 10 * gib, 24576, true, 0.1), Ok(None));
        assert!(verdict("m/0", 23 * gib, 24576, true, 0.1).unwrap().unwrap().contains("little is left"));
        // vLLM wants a quarter free: 20 of 24 GiB is fine for llama.cpp, tight for vLLM.
        assert_eq!(verdict("m/0", 20 * gib, 24576, true, headroom(Kind::LlamaCpp)), Ok(None));
        assert!(verdict("m/0", 20 * gib, 24576, true, headroom(Kind::Vllm)).unwrap().unwrap().contains("max-len"));
        let err = verdict("m/0", 30 * gib, 24576, true, 0.1).unwrap_err();
        assert!(err.contains("30.0 GiB") && err.contains("24.0 GiB"), "{err}");
        assert!(verdict("m/0", 30 * gib, 24576, false, 0.1).unwrap().unwrap().contains("page from disk"));
    }

    /// A Hugging Face stand-in: listings for two repos, 404 for the rest.
    async fn hub() -> String {
        use axum::routing::get;
        let gib = 1024 * MIB;
        let listing = move |axum::extract::Path((org, name)): axum::extract::Path<(String, String)>| async move {
            let files = match (org.as_str(), name.as_str()) {
                ("org", "big-GGUF") => serde_json::json!([
                    {"type": "file", "path": "big-Q4_K_M.gguf", "size": 30 * gib},
                    {"type": "file", "path": "big-Q2_K.gguf", "size": 8 * gib},
                    {"type": "directory", "path": "sub"}
                ]),
                ("org", "dense") => serde_json::json!([
                    {"type": "file", "path": "model-00001-of-00002.safetensors", "size": 20 * gib},
                    {"type": "file", "path": "model-00002-of-00002.safetensors", "size": 20 * gib}
                ]),
                _ => return Err(axum::http::StatusCode::NOT_FOUND),
            };
            Ok(axum::Json(files))
        };
        let app = axum::Router::new().route("/api/models/{org}/{name}/tree/main", get(listing));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        url
    }

    #[tokio::test]
    async fn checks_against_the_hub_listing() {
        crate::install_crypto();
        let hub = hub().await;
        let hw = Hardware {
            accel: Accel::Cuda,
            gpus: (0..2).map(|i| Gpu { index: i, name: "g".into(), mem_mib: 24576 }).collect(),
            cpus: 8,
            mem_mib: 65536,
        };
        let run = |models: &'static [&'static str]| {
            let hub = hub.clone();
            let hw = hw.clone();
            async move {
                let specs: Vec<ModelSpec> = models.iter().map(|m| crate::spec::parse(m).unwrap()).collect();
                let plans = crate::engine::plan(&specs, &hw)?;
                check_at(&hub, &specs, &plans, &hw).await
            }
        };
        // 30 GiB of Q4_K_M on one 24 GiB GPU: an error naming the instance.
        let err = run(&["big=org/big-GGUF:Q4_K_M,gpus=0"]).await.unwrap_err();
        assert!(err.starts_with("big/0: the weights are 30.0 GiB"), "{err}");
        // The default quant is Q4_K_M; a smaller quant fits.
        assert!(run(&["big=org/big-GGUF,gpus=0"]).await.is_err());
        run(&["big=org/big-GGUF:Q2_K,gpus=0"]).await.unwrap();
        // 40 GiB of safetensors with tp=2 at 0.9 of 2 x 24 GiB: fits, barely (a warning).
        run(&["dense=org/dense,engine=vllm,tp=2"]).await.unwrap();
        let err = run(&["dense=org/dense,engine=vllm,tp=1"]).await.unwrap_err();
        assert!(err.contains("dense/0") && err.contains("dense/1"), "every instance is named: {err}");
        // Unknown repos, URLs and external engines are not checked.
        run(&["m=org/missing-GGUF:Q4_K_M"]).await.unwrap();
        run(&["m=https://example.com/m.gguf"]).await.unwrap();
        run(&["m,engine=external,url=http://127.0.0.1:9,slots=1"]).await.unwrap();
    }

    #[tokio::test]
    async fn local_files_are_measured() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("m.gguf");
        std::fs::write(&file, vec![0u8; 4096]).unwrap();
        let src = file.display().to_string();
        assert_eq!(weights_size("http://127.0.0.1:9", &src, Kind::LlamaCpp).await, Some(4096));
        assert_eq!(weights_size("http://127.0.0.1:9", &dir.path().display().to_string(), Kind::Vllm).await, None);
        assert_eq!(weights_size("http://127.0.0.1:9", "not-a-repo", Kind::Vllm).await, None);
        // An unreachable hub skips the check.
        crate::install_crypto();
        assert_eq!(weights_size("http://127.0.0.1:9", "org/repo", Kind::Vllm).await, None);
    }
}
