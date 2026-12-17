//! whisper.cpp's `whisper-server`: speech to text on CPU (or a GPU, with a GPU build).
//!
//! whisper.cpp publishes no Linux binaries, so the worker does not install it: it runs the
//! `whisper-server` given with `--whisper-server`, else the one on PATH. The model is a
//! ggml file: a path, a URL, or `org/repo/file.bin` on Hugging Face, downloaded once into
//! `<data-dir>/models`.

use super::{Plan, Settings, extra_args, visible_devices};
use crate::hw::Hardware;
use crate::process;
use crate::spec::ModelSpec;
use std::path::{Path, PathBuf};

/// whisper-server handles one request at a time.
pub const DEFAULT_SLOTS: usize = 1;
/// The one path it serves; translations go there too, with `translate=true` in the form.
pub const PATH: &str = "/v1/audio/transcriptions";

/// Whether `source` names a whisper.cpp model (`ggml-*.bin`).
pub fn is_model(source: &str) -> bool {
    let file = source.rsplit('/').next().unwrap_or(source).to_ascii_lowercase();
    file.starts_with("ggml-") && file.ends_with(".bin")
}

/// The `whisper-server` to run.
pub fn ensure(settings: &Settings) -> Result<PathBuf, String> {
    if let Some(p) = &settings.whisper_server {
        return if p.is_file() { Ok(p.clone()) } else { Err(format!("whisper-server: {} is not a file", p.display())) };
    }
    crate::install::which("whisper-server").ok_or_else(|| {
        "engine=whispercpp needs whisper-server: build whisper.cpp (cmake -B build && cmake --build build -j \
         --target whisper-server) and put build/bin/whisper-server on PATH or pass --whisper-server"
            .to_string()
    })
}

/// The download URL of a model source that is not a local file.
pub fn model_url(source: &str) -> Option<String> {
    if source.starts_with("https://") || source.starts_with("http://") {
        return Some(source.to_string());
    }
    let parts: Vec<&str> = source.split('/').collect();
    (parts.len() >= 3 && !source.starts_with('.') && !source.starts_with('/'))
        .then(|| format!("https://huggingface.co/{}/{}/resolve/main/{}", parts[0], parts[1], parts[2..].join("/")))
}

/// Where the model file is: `source` as a path, or downloaded once.
pub async fn model_file(source: &str, settings: &Settings) -> Result<PathBuf, String> {
    let path = Path::new(source);
    if path.is_file() {
        return Ok(path.canonicalize().unwrap_or_else(|_| path.to_path_buf()));
    }
    let url = model_url(source).ok_or_else(|| {
        format!("'{source}': whisper.cpp needs a ggml model: a file, a URL, or org/repo/file.bin on Hugging Face (e.g. ggerganov/whisper.cpp/ggml-base.en.bin)")
    })?;
    let file = url.rsplit('/').next().unwrap_or("model.bin");
    let dir = settings.data_dir.join("models");
    let dest = dir.join(format!("{:08x}-{file}", clusfer_proto::registry::fnv1a(url.as_bytes()) as u32));
    if dest.is_file() {
        return Ok(dest);
    }
    tokio::fs::create_dir_all(&dir).await.map_err(|e| format!("{}: {e}", dir.display()))?;
    crate::install::download(&url, &dest, "").await?;
    Ok(dest)
}

/// The whisper-server command for one instance. `share` is how many instances of this model
/// split the CPUs.
pub fn command(
    spec: &ModelSpec,
    plan: &Plan,
    hw: &Hardware,
    program: &Path,
    model: &Path,
    port: u16,
    share: usize,
) -> Result<process::Spec, String> {
    let threads = match spec.count("threads")? {
        Some(t) => t,
        None => (hw.cpus / share.max(1)).clamp(1, 16),
    };
    let mut args: Vec<String> = [
        "--model",
        &model.display().to_string(),
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--inference-path",
        PATH,
        "--threads",
        &threads.to_string(),
    ]
    .map(String::from)
    .into();
    if !hw.accel.is_gpu() {
        args.push("--no-gpu".into());
    }
    // With ffmpeg, it takes any audio format (mp3, m4a, ogg...) instead of only WAV.
    if crate::install::which("ffmpeg").is_some() {
        args.push("--convert".into());
    }
    args.extend(extra_args(spec));
    Ok(process::Spec {
        label: plan.label(),
        program: program.to_path_buf(),
        args,
        env: visible_devices(hw.accel, &plan.gpus),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Kind, plan};
    use crate::hw::Accel;
    use crate::spec::parse;

    fn cpu() -> Hardware {
        Hardware { accel: Accel::Cpu, gpus: vec![], cpus: 8, mem_mib: 16384 }
    }

    #[test]
    fn ggml_bin_files_are_whisper_models() {
        assert!(is_model("ggerganov/whisper.cpp/ggml-base.en.bin"));
        assert!(is_model("/models/GGML-large-v3.bin"));
        assert!(!is_model("Qwen/Qwen3-0.6B-GGUF:Q8_0"));
        assert!(!is_model("model.bin"));
    }

    #[test]
    fn model_urls() {
        assert_eq!(
            model_url("ggerganov/whisper.cpp/ggml-tiny.en.bin").unwrap(),
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin"
        );
        assert_eq!(model_url("https://x/m.bin").unwrap(), "https://x/m.bin");
        assert_eq!(model_url("./ggml-tiny.bin"), None);
        assert_eq!(model_url("/abs/missing/ggml-tiny.bin"), None);
        assert_eq!(model_url("ggml-tiny.bin"), None);
    }

    #[tokio::test]
    async fn a_local_model_is_used_where_it_is() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("ggml-tiny.bin");
        std::fs::write(&f, b"x").unwrap();
        let s = Settings {
            data_dir: dir.path().into(),
            hf_home: dir.path().into(),
            llama_server: None,
            vllm: None,
            whisper_server: None,
            worker_name: "w".into(),
        };
        assert_eq!(model_file(f.to_str().unwrap(), &s).await.unwrap(), f.canonicalize().unwrap());
        let e = model_file("nope.bin", &s).await.unwrap_err();
        assert!(e.contains("ggml model"), "{e}");
        let missing = Settings { whisper_server: Some(dir.path().join("none")), ..s.clone() };
        assert!(ensure(&missing).unwrap_err().contains("is not a file"));
        let given = Settings { whisper_server: Some(f.clone()), ..s };
        assert_eq!(ensure(&given).unwrap(), f);
    }

    #[test]
    fn the_command_splits_the_cpus_between_instances() {
        let specs = vec![parse("stt=ggerganov/whisper.cpp/ggml-tiny.en.bin,replicas=2").unwrap()];
        let plans = plan(&specs, &cpu()).unwrap();
        assert_eq!(plans.len(), 2);
        assert_eq!((plans[0].kind, plans[0].slots), (Kind::WhisperCpp, 1));
        let c = command(&specs[0], &plans[1], &cpu(), Path::new("/bin/ws"), Path::new("/m.bin"), 9000, 2).unwrap();
        let a = c.args.join(" ");
        assert!(a.starts_with("--model /m.bin --host 127.0.0.1 --port 9000 --inference-path /v1/audio/transcriptions --threads 4 --no-gpu"), "{a}");
        assert_eq!(c.label, "stt/1");
        let specs = vec![parse("stt=/m/ggml-tiny.bin,threads=3,args=-bs 2").unwrap()];
        let plans = plan(&specs, &cpu()).unwrap();
        let c = command(&specs[0], &plans[0], &cpu(), Path::new("/bin/ws"), Path::new("/m.bin"), 9000, 1).unwrap();
        let a = c.args.join(" ");
        assert!(a.contains("--threads 3") && a.ends_with("-bs 2"), "{a}");
    }
}
