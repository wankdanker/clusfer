//! llama.cpp's `llama-server`: CPU, Apple Metal, and GPUs through Vulkan.

use super::Plan;
use crate::engine::{Settings, extra_args, visible_devices};
use crate::hw::{Accel, Hardware};
use crate::install::{self, Asset};
use crate::process;
use crate::spec::ModelSpec;
use std::path::{Path, PathBuf};

/// The llama.cpp release the worker installs when no `llama-server` is found.
pub const BUILD: &str = "b13385";
/// Jobs in flight per instance when `slots=` is not given (llama-server `--parallel`).
pub const DEFAULT_SLOTS: usize = 4;
/// Context per slot when `max-len=` is not given.
pub const DEFAULT_MAX_LEN: usize = 4096;

const BASE: &str = "https://github.com/ggml-org/llama.cpp/releases/download/b13385";

/// Release builds by platform, with their SHA-256. GPU machines on Linux and Windows get
/// the Vulkan build, which runs on NVIDIA and AMD alike and falls back to the CPU.
const ASSETS: &[(&str, &str, bool, Asset)] = &[
    (
        "linux",
        "x86_64",
        false,
        asset("llama-b13385-bin-ubuntu-x64.tar.gz", "a2c21b2991bfeb288d178a7d8ec14ccdf015a8efed5705d1284b659fa1b4f687"),
    ),
    (
        "linux",
        "x86_64",
        true,
        asset(
            "llama-b13385-bin-ubuntu-vulkan-x64.tar.gz",
            "24f846398d81569ac178b6860d439576c2d562e2965d2ede7ec5df98f5fa12a3",
        ),
    ),
    (
        "linux",
        "aarch64",
        false,
        asset(
            "llama-b13385-bin-ubuntu-arm64.tar.gz",
            "6f23a6aa79f82314ac46ea9d2e9bd723a3ed15a5a789d01380caa694c8fc1902",
        ),
    ),
    (
        "linux",
        "aarch64",
        true,
        asset(
            "llama-b13385-bin-ubuntu-vulkan-arm64.tar.gz",
            "26e78ee8e3f5016412ed0e3f02bce398c59f835728a467ad62c0c3b4d35fcaad",
        ),
    ),
    (
        "macos",
        "aarch64",
        false,
        asset(
            "llama-b13385-bin-macos-arm64.tar.gz",
            "7452697d8b16dade819838c5c66aa9b71da2b31a6db9208ccbb06eaed6454d25",
        ),
    ),
    (
        "macos",
        "aarch64",
        true,
        asset(
            "llama-b13385-bin-macos-arm64.tar.gz",
            "7452697d8b16dade819838c5c66aa9b71da2b31a6db9208ccbb06eaed6454d25",
        ),
    ),
    (
        "windows",
        "x86_64",
        false,
        asset("llama-b13385-bin-win-cpu-x64.zip", "151375d72b371fdc4b8eb3c888eae307a38db0a0e37b75c33dfb552edd80ff59"),
    ),
    (
        "windows",
        "x86_64",
        true,
        asset(
            "llama-b13385-bin-win-vulkan-x64.zip",
            "ac22c05456292832788abea7e6f904e540d4dd3051be223dee4287c86ba3916e",
        ),
    ),
    (
        "windows",
        "aarch64",
        false,
        asset("llama-b13385-bin-win-cpu-arm64.zip", "0cce9470c3dc49ede131ab40a621ef5de7c31f9727fcba56cce745caff553955"),
    ),
    (
        "windows",
        "aarch64",
        true,
        asset("llama-b13385-bin-win-cpu-arm64.zip", "0cce9470c3dc49ede131ab40a621ef5de7c31f9727fcba56cce745caff553955"),
    ),
];

const fn asset(file: &'static str, sha256: &'static str) -> Asset {
    Asset { url_base: BASE, file, sha256 }
}

/// The release asset for a platform, if llama.cpp publishes one.
pub fn asset_for(os: &str, arch: &str, gpu: bool) -> Option<&'static Asset> {
    ASSETS.iter().find(|(o, a, g, _)| *o == os && *a == arch && *g == gpu).map(|(_, _, _, asset)| asset)
}

/// Find `llama-server`: `--llama-server`, then `PATH`, then a managed install (made if missing).
pub async fn ensure(hw: &Hardware, settings: &Settings) -> Result<PathBuf, String> {
    if let Some(p) = &settings.llama_server {
        return if p.is_file() { Ok(p.clone()) } else { Err(format!("llama-server not found at {}", p.display())) };
    }
    if let Some(p) = install::which("llama-server") {
        tracing::info!(path = %p.display(), "using llama-server from PATH");
        return Ok(p);
    }
    let gpu = hw.accel.is_gpu();
    let Some(asset) = asset_for(std::env::consts::OS, std::env::consts::ARCH, gpu) else {
        return Err(format!(
            "llama.cpp publishes no build for {}/{}: install it (e.g. 'brew install llama.cpp') so llama-server is on PATH, \
             or set CLUSFER_LLAMA_SERVER",
            std::env::consts::OS,
            std::env::consts::ARCH
        ));
    };
    let dir = settings.engines_dir().join(asset.file.trim_end_matches(".tar.gz").trim_end_matches(".zip"));
    if !dir.is_dir() {
        tracing::info!(build = BUILD, file = asset.file, dir = %dir.display(), "installing llama.cpp");
    }
    let dir = install::ensure_extracted(asset, &dir).await?;
    let bin = install::find_executable(&dir, "llama-server")
        .ok_or_else(|| format!("no llama-server in {}", dir.display()))?;
    tracing::info!(path = %bin.display(), "using llama.cpp {BUILD}");
    Ok(bin)
}

/// How llama-server loads a source: a local `.gguf` file, a URL, or a Hugging Face repo
/// (`org/repo[:quant]`).
fn model_args(source: &str) -> Vec<String> {
    let flag = if source.starts_with("http://") || source.starts_with("https://") {
        "--model-url"
    } else if source.to_ascii_lowercase().ends_with(".gguf") || Path::new(source).is_file() {
        "--model"
    } else {
        "--hf-repo"
    };
    vec![flag.into(), source.into()]
}

/// The whole context llama-server is started with: `tokens=` with `kv=shared`, else max-len
/// for each slot.
pub fn context(spec: &ModelSpec, slots: usize) -> Result<u64, String> {
    let max_len = spec.count("max-len")?.unwrap_or(DEFAULT_MAX_LEN);
    Ok(match (spec.get("kv"), spec.count("tokens")?) {
        (Some("shared"), Some(t)) => t as u64,
        _ => (max_len * slots) as u64,
    })
}

/// The llama-server command for one instance.
pub fn command(
    spec: &ModelSpec,
    plan: &Plan,
    hw: &Hardware,
    program: &Path,
    port: u16,
    settings: &Settings,
    loras: &[std::path::PathBuf],
) -> Result<process::Spec, String> {
    let source = spec.source.as_deref().ok_or_else(|| format!("model '{}': no source", spec.name))?;
    let context = context(spec, plan.slots)?;
    let mut args = model_args(source);
    let gpu_layers = if hw.accel.is_gpu() { "999" } else { "0" };
    args.extend(
        [
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--alias",
            &spec.name,
            "--parallel",
            &plan.slots.to_string(),
            // Split among the slots (max-len each), or with kv=shared one pool for all of them.
            "--ctx-size",
            &context.to_string(),
            "--n-gpu-layers",
            gpu_layers,
            // Prometheus metrics at /metrics, passed through by the worker's metrics listener.
            "--metrics",
        ]
        .map(String::from),
    );
    if spec.get("kv") == Some("shared") {
        args.push("--kv-unified".into());
    } else if spec.get("args").is_some_and(|a| a.split_whitespace().any(|w| w == "--kv-unified" || w == "-kvu")) {
        tracing::warn!(model = %spec.name, "--kv-unified in args=: use kv=shared, so the worker keeps a token budget and running requests are not failed when the cache fills");
    }
    // llama-server serves embeddings and reranking only when told to, and then nothing else.
    let endpoints = spec.endpoints()?.unwrap_or_default();
    if endpoints.contains("rerank") {
        args.push("--reranking".into());
    } else if endpoints.contains("embeddings") {
        args.push("--embeddings".into());
    }
    if !loras.is_empty() {
        // Every request says which to apply (see engine::start); not applying them at load
        // is only a default some builds ignore.
        let list = loras.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(",");
        args.extend(["--lora".into(), list, "--lora-init-without-apply".into()]);
    }
    args.extend(extra_args(spec));
    let mut env = vec![
        ("HF_HOME".to_string(), settings.hf_home.display().to_string()),
        // Same layout as the Hugging Face hub cache, so llama.cpp and vLLM share downloads.
        ("LLAMA_CACHE".to_string(), settings.hf_home.join("hub").display().to_string()),
    ];
    env.extend(visible_devices(hw.accel, &plan.gpus));
    if matches!(hw.accel, Accel::Cuda | Accel::Rocm) && !plan.gpus.is_empty() {
        // The Vulkan build numbers devices itself; usually the same order.
        let list = plan.gpus.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
        env.push(("GGML_VK_VISIBLE_DEVICES".into(), list));
    }
    Ok(process::Spec { label: plan.label(), program: program.to_path_buf(), args, env })
}

/// Where a LoRA adapter's GGUF file is: `source` as a path, or downloaded once from a URL
/// or from `org/repo/file.gguf` on Hugging Face into `<data-dir>/lora`.
pub async fn lora_file(source: &str, settings: &Settings) -> Result<std::path::PathBuf, String> {
    let path = Path::new(source);
    if path.is_file() {
        return Ok(path.canonicalize().unwrap_or_else(|_| path.to_path_buf()));
    }
    let url = lora_url(source).ok_or_else(|| {
        format!("LoRA '{source}': llama.cpp needs a GGUF adapter: a file, a URL, or org/repo/file.gguf on Hugging Face")
    })?;
    let file = url.rsplit('/').next().unwrap_or("adapter.gguf");
    let dir = settings.data_dir.join("lora");
    let dest = dir.join(format!("{:08x}-{file}", clusfer_proto::registry::fnv1a(url.as_bytes()) as u32));
    if dest.is_file() {
        return Ok(dest);
    }
    tokio::fs::create_dir_all(&dir).await.map_err(|e| format!("{}: {e}", dir.display()))?;
    crate::install::download(&url, &dest, "").await?;
    Ok(dest)
}

/// The download URL of a LoRA source that is not a local file.
pub fn lora_url(source: &str) -> Option<String> {
    if source.starts_with("https://") || source.starts_with("http://") {
        return Some(source.to_string());
    }
    let parts: Vec<&str> = source.split('/').collect();
    (parts.len() >= 3 && source.to_ascii_lowercase().ends_with(".gguf") && !source.starts_with('.'))
        .then(|| format!("https://huggingface.co/{}/{}/resolve/main/{}", parts[0], parts[1], parts[2..].join("/")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Kind, plan};
    use crate::hw::Gpu;
    use crate::spec::parse;

    fn settings() -> Settings {
        Settings {
            data_dir: "/data".into(),
            hf_home: "/data/hf".into(),
            llama_server: None,
            vllm: None,
            whisper_server: None,
            worker_name: "w".into(),
        }
    }

    #[test]
    fn every_platform_we_ship_has_a_build_except_intel_macs() {
        for (os, arch) in [
            ("linux", "x86_64"),
            ("linux", "aarch64"),
            ("macos", "aarch64"),
            ("windows", "x86_64"),
            ("windows", "aarch64"),
        ] {
            for gpu in [false, true] {
                let a = asset_for(os, arch, gpu).unwrap_or_else(|| panic!("{os}/{arch}/{gpu}"));
                assert!(a.file.contains(BUILD) && a.sha256.len() == 64);
            }
        }
        assert!(asset_for("macos", "x86_64", false).is_none());
        assert!(asset_for("linux", "x86_64", true).unwrap().file.contains("vulkan"));
    }

    #[test]
    fn a_shared_cache_is_one_pool_for_every_slot() {
        let hw = Hardware { accel: Accel::Cpu, gpus: vec![], cpus: 4, mem_mib: 8192 };
        for (line, ctx) in [
            ("q=Qwen/Q-GGUF:Q8_0,slots=4,kv=shared,tokens=262144", 262_144),
            ("q=Qwen/Q-GGUF:Q8_0,slots=4,kv=shared,max-len=65536", 262_144),
        ] {
            let spec = parse(line).unwrap();
            let p = &plan(std::slice::from_ref(&spec), &hw).unwrap()[0];
            assert_eq!(context(&spec, p.slots).unwrap(), ctx);
            let c = command(&spec, p, &hw, Path::new("/bin/llama-server"), 9000, &settings(), &[]).unwrap().display();
            assert!(c.contains(&format!("--parallel 4 --ctx-size {ctx} ")) && c.contains("--kv-unified"), "{c}");
        }
        let spec = parse("q=Qwen/Q-GGUF:Q8_0,slots=4,tokens=1000,max-len=100").unwrap();
        let p = &plan(std::slice::from_ref(&spec), &hw).unwrap()[0];
        let c = command(&spec, p, &hw, Path::new("/bin/llama-server"), 9000, &settings(), &[]).unwrap().display();
        assert!(c.contains("--ctx-size 400 ") && !c.contains("--kv-unified"), "split: tokens= is only a budget: {c}");
    }

    #[test]
    fn cpu_command() {
        let hw = Hardware { accel: Accel::Cpu, gpus: vec![], cpus: 4, mem_mib: 8192 };
        let spec = parse(r#"tiny=Qwen/Qwen3-0.6B-GGUF:Q8_0,slots=2,max-len=2048,args="--threads 3""#).unwrap();
        let p = &plan(std::slice::from_ref(&spec), &hw).unwrap()[0];
        assert_eq!(p.kind, Kind::LlamaCpp);
        let c = command(&spec, p, &hw, Path::new("/bin/llama-server"), 9000, &settings(), &[]).unwrap();
        let line = c.display();
        assert!(
            line.starts_with("/bin/llama-server --hf-repo Qwen/Qwen3-0.6B-GGUF:Q8_0 --host 127.0.0.1 --port 9000"),
            "{line}"
        );
        assert!(
            line.contains("--alias tiny --parallel 2 --ctx-size 4096 --n-gpu-layers 0 --metrics --threads 3"),
            "{line}"
        );
        assert!(c.env.contains(&("LLAMA_CACHE".into(), "/data/hf/hub".into())));
        assert!(!c.env.iter().any(|(k, _)| k.contains("VISIBLE")));
        assert_eq!(c.label, "tiny/0");
        assert!(!line.contains("--embeddings") && !line.contains("--reranking"));
        for (eps, flag) in
            [("embeddings", "--embeddings"), ("rerank", "--reranking"), ("embeddings+rerank", "--reranking")]
        {
            let spec = parse(&format!("e=org/bge-GGUF:Q8_0,endpoints={eps}")).unwrap();
            let p = &plan(std::slice::from_ref(&spec), &hw).unwrap()[0];
            let line = command(&spec, p, &hw, Path::new("/l"), 9000, &settings(), &[]).unwrap().display();
            assert!(line.contains(&format!("--metrics {flag}")), "{eps}: {line}");
        }
    }

    #[test]
    fn gpu_command_and_sources() {
        let hw = Hardware {
            accel: Accel::Cuda,
            gpus: vec![Gpu { index: 0, name: "g".into(), mem_mib: 1 }, Gpu { index: 1, name: "g".into(), mem_mib: 1 }],
            cpus: 4,
            mem_mib: 8192,
        };
        let spec = parse("big=/models/big.gguf,gpus=1").unwrap();
        let p = &plan(std::slice::from_ref(&spec), &hw).unwrap()[0];
        let c = command(&spec, p, &hw, Path::new("llama-server"), 9001, &settings(), &[]).unwrap();
        assert_eq!(&c.args[..2], &["--model".to_string(), "/models/big.gguf".to_string()]);
        assert!(c.args.windows(2).any(|w| w == ["--n-gpu-layers", "999"]));
        assert!(c.env.contains(&("CUDA_VISIBLE_DEVICES".into(), "1".into())));
        assert!(c.env.contains(&("GGML_VK_VISIBLE_DEVICES".into(), "1".into())));
        assert_eq!(model_args("https://x/y.gguf")[0], "--model-url");
    }

    #[test]
    fn loras() {
        let hw = Hardware { accel: Accel::Cpu, gpus: vec![], cpus: 4, mem_mib: 8192 };
        let spec = parse("base=org/m-GGUF:Q4_K_M,lora=a=/l/a.gguf,lora=b=/l/b.gguf").unwrap();
        let p = &plan(std::slice::from_ref(&spec), &hw).unwrap()[0];
        let files = ["/l/a.gguf".into(), "/l/b.gguf".into()];
        let line = command(&spec, p, &hw, Path::new("llama-server"), 9002, &settings(), &files).unwrap().display();
        assert!(line.contains("--lora /l/a.gguf,/l/b.gguf --lora-init-without-apply"), "{line}");
        assert_eq!(
            lora_url("org/repo/sub/f16.gguf").as_deref(),
            Some("https://huggingface.co/org/repo/resolve/main/sub/f16.gguf")
        );
        assert_eq!(lora_url("https://x/a.gguf").as_deref(), Some("https://x/a.gguf"));
        assert_eq!(lora_url("org/repo"), None);
        assert_eq!(lora_url("./local/a.gguf"), None);
    }
}
