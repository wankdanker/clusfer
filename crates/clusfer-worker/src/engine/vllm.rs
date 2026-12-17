//! vLLM: NVIDIA GPUs (installed by the worker), and AMD GPUs with a ROCm build you provide.

use super::Plan;
use crate::engine::{Settings, extra_args, visible_devices};
use crate::hw::{Accel, Hardware};
use crate::install::{self, Asset};
use crate::process;
use crate::spec::ModelSpec;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tokio::io::{AsyncBufReadExt, BufReader};

/// The vLLM release the worker installs.
pub const VERSION: &str = "0.35.0";
/// The uv release used to install it.
pub const UV_VERSION: &str = "0.13.17";
/// Python for vLLM's virtual environment (uv downloads it when the system has none).
pub const PYTHON: &str = "3.12";
/// Jobs in flight per instance when `slots=` is not given (vLLM `--max-num-seqs`).
pub const DEFAULT_SLOTS: usize = 64;

const UV_BASE: &str = "https://github.com/astral-sh/uv/releases/download/0.13.17";
const UV_ASSETS: &[(&str, Asset)] = &[
    (
        "x86_64",
        Asset {
            url_base: UV_BASE,
            file: "uv-x86_64-unknown-linux-musl.tar.gz",
            sha256: "fc144c577172cbfa374cba6d7c5495007e9d176cc8eea57b028797e8cce817d5",
        },
    ),
    (
        "aarch64",
        Asset {
            url_base: UV_BASE,
            file: "uv-aarch64-unknown-linux-musl.tar.gz",
            sha256: "3dbbf7b37a9d0af4522ac710a56b76217ee99679f4aded4b1ceb6f72ee37d825",
        },
    ),
];

/// Marks a virtual environment whose install finished.
const COMPLETE: &str = ".clusfer-complete";

/// Find `vllm`: `--vllm`, then `PATH`, then a managed install (made if missing, NVIDIA on
/// Linux only).
pub async fn ensure(hw: &Hardware, settings: &Settings) -> Result<PathBuf, String> {
    if let Some(p) = &settings.vllm {
        return if p.is_file() { Ok(p.clone()) } else { Err(format!("vllm not found at {}", p.display())) };
    }
    if let Some(p) = install::which("vllm") {
        tracing::info!(path = %p.display(), "using vllm from PATH");
        return Ok(p);
    }
    if std::env::consts::OS != "linux" || hw.accel != Accel::Cuda {
        return Err(format!(
            "the worker installs vLLM on Linux with NVIDIA GPUs only (this is {}/{}): put a vllm build on PATH \
             or set CLUSFER_VLLM, or serve a GGUF model with llama.cpp",
            std::env::consts::OS,
            hw.accel
        ));
    }
    let venv = settings.engines_dir().join(format!("vllm-{VERSION}"));
    let bin = venv.join("bin").join("vllm");
    if venv.join(COMPLETE).is_file() && bin.is_file() {
        return Ok(bin);
    }
    let uv = uv(settings).await?;
    install_venv(&uv, &venv, settings).await
}

/// Install vLLM into `venv` with `uv`, returning its `vllm`.
async fn install_venv(uv: &Path, venv: &Path, settings: &Settings) -> Result<PathBuf, String> {
    let bin = venv.join("bin").join("vllm");
    tracing::info!(version = VERSION, dir = %venv.display(), "installing vLLM (several GB; once per data directory)");
    let _ = tokio::fs::remove_dir_all(venv).await;
    let env = [
        ("UV_PYTHON_INSTALL_DIR", settings.engines_dir().join("python")),
        ("UV_CACHE_DIR", settings.data_dir.join("cache").join("uv")),
    ];
    let venv_s = venv.display().to_string();
    run(uv, &["venv", "--python", PYTHON, &venv_s], &env).await?;
    let python = venv.join("bin").join("python").display().to_string();
    let pkg = format!("vllm=={VERSION}");
    // --torch-backend auto picks the PyTorch build for the installed NVIDIA driver.
    run(uv, &["pip", "install", "--python", &python, &pkg, "--torch-backend", "auto"], &env).await?;
    if !bin.is_file() {
        return Err(format!("vLLM install finished but {} is missing", bin.display()));
    }
    tokio::fs::write(venv.join(COMPLETE), VERSION).await.map_err(|e| e.to_string())?;
    tracing::info!(path = %bin.display(), "vLLM installed");
    Ok(bin)
}

/// The pinned uv, downloaded if missing.
async fn uv(settings: &Settings) -> Result<PathBuf, String> {
    let asset = UV_ASSETS
        .iter()
        .find(|(arch, _)| *arch == std::env::consts::ARCH)
        .map(|(_, a)| a)
        .ok_or_else(|| format!("no uv build for {}", std::env::consts::ARCH))?;
    let dir = install::ensure_extracted(asset, &settings.engines_dir().join(format!("uv-{UV_VERSION}"))).await?;
    install::find_executable(&dir, "uv").ok_or_else(|| format!("no uv in {}", dir.display()))
}

/// Run an install step, logging its output.
async fn run(program: &Path, args: &[&str], env: &[(&str, PathBuf)]) -> Result<(), String> {
    tracing::info!(command = %format!("{} {}", program.display(), args.join(" ")), "running");
    let mut child = tokio::process::Command::new(program)
        .args(args)
        .envs(env.iter().map(|(k, v)| (k, v)))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("{}: {e}", program.display()))?;
    let out = child.stdout.take().map(|s| tokio::spawn(log_lines(s)));
    let err = child.stderr.take().map(|s| tokio::spawn(log_lines(s)));
    let status = child.wait().await.map_err(|e| e.to_string())?;
    for t in [out, err].into_iter().flatten() {
        let _ = t.await;
    }
    if status.success() { Ok(()) } else { Err(format!("{} {} failed: {status}", program.display(), args.join(" "))) }
}

async fn log_lines(s: impl tokio::io::AsyncRead + Unpin) {
    let mut lines = BufReader::new(s).lines();
    while let Ok(Some(l)) = lines.next_line().await {
        tracing::info!(target: "clusfer::install", "{l}");
    }
}

/// The `vllm serve` command for one instance.
pub fn command(
    spec: &ModelSpec,
    plan: &Plan,
    hw: &Hardware,
    program: &Path,
    port: u16,
    settings: &Settings,
) -> Result<process::Spec, String> {
    let source = spec.source.as_deref().ok_or_else(|| format!("model '{}': no source", spec.name))?;
    let mut args: Vec<String> = [
        "serve",
        source,
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--served-model-name",
        &spec.name,
        "--max-num-seqs",
        &plan.slots.to_string(),
        "--tensor-parallel-size",
        &plan.gpus.len().max(1).to_string(),
    ]
    .map(String::from)
    .to_vec();
    if let Some(mem) = plan.mem {
        args.extend(["--gpu-memory-utilization".into(), format!("{mem}")]);
    }
    if let Some(len) = spec.count("max-len")? {
        args.extend(["--max-model-len".into(), len.to_string()]);
    }
    if !spec.loras.is_empty() {
        args.extend([
            "--enable-lora".into(),
            "--max-loras".into(),
            spec.loras.len().to_string(),
            "--lora-modules".into(),
        ]);
        args.extend(spec.loras.iter().map(|l| format!("{}={}", l.name, l.source)));
    }
    args.extend(extra_args(spec));
    let mut env = vec![
        ("HF_HOME".to_string(), settings.hf_home.display().to_string()),
        ("VLLM_NO_USAGE_STATS".to_string(), "1".to_string()),
        ("DO_NOT_TRACK".to_string(), "1".to_string()),
    ];
    env.extend(visible_devices(hw.accel, &plan.gpus));
    Ok(process::Spec { label: plan.label(), program: program.to_path_buf(), args, env })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::plan;
    use crate::hw::Gpu;
    use crate::spec::parse;

    fn gpus(accel: Accel, n: usize) -> Hardware {
        Hardware {
            accel,
            gpus: (0..n).map(|i| Gpu { index: i, name: "L40S".into(), mem_mib: 46068 }).collect(),
            cpus: 32,
            mem_mib: 262144,
        }
    }

    fn settings_in(dir: &Path) -> Settings {
        Settings {
            data_dir: dir.to_path_buf(),
            hf_home: dir.join("hf"),
            llama_server: None,
            vllm: None,
            whisper_server: None,
            worker_name: "w".into(),
        }
    }

    /// A fake `uv`: `venv` makes `bin/python`; `pip install` makes `bin/vllm` unless
    /// `make_vllm` is false; exits with `code`.
    #[cfg(unix)]
    fn fake_uv(dir: &Path, make_vllm: bool, code: i32) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let p = dir.join(format!("uv-{make_vllm}-{code}"));
        let touch = if make_vllm { r#"touch "$(dirname "$4")/vllm""# } else { "true" };
        std::fs::write(
            &p,
            format!(
                "#!/bin/sh\necho \"uv $*\"\necho \"cache $UV_CACHE_DIR\" >&2\n\
                 case \"$1\" in venv) mkdir -p \"$4/bin\" && touch \"$4/bin/python\";; pip) {touch};; esac\nexit {code}\n"
            ),
        )
        .unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        p
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn installs_into_a_venv_with_uv() {
        let dir = tempfile::tempdir().unwrap();
        let settings = settings_in(dir.path());
        let venv = dir.path().join("engines").join("vllm-test");
        let bin = install_venv(&fake_uv(dir.path(), true, 0), &venv, &settings).await.unwrap();
        assert_eq!(bin, venv.join("bin").join("vllm"));
        assert_eq!(std::fs::read_to_string(venv.join(COMPLETE)).unwrap(), VERSION);

        // A failed step, or a "successful" install with no vllm in it, is an error and
        // leaves no completion marker.
        let err = install_venv(&fake_uv(dir.path(), true, 3), &venv, &settings).await.unwrap_err();
        assert!(err.contains("venv --python 3.12") && err.contains("failed"), "{err}");
        assert!(!venv.join(COMPLETE).exists());
        let err = install_venv(&fake_uv(dir.path(), false, 0), &venv, &settings).await.unwrap_err();
        assert!(err.contains("is missing"), "{err}");
        let err = install_venv(&dir.path().join("no-uv"), &venv, &settings).await.unwrap_err();
        assert!(err.contains("no-uv"), "{err}");
    }

    #[tokio::test]
    async fn finds_vllm() {
        let dir = tempfile::tempdir().unwrap();
        let mut settings = settings_in(dir.path());
        // --vllm names the program.
        let given = dir.path().join("my-vllm");
        std::fs::write(&given, "").unwrap();
        settings.vllm = Some(given.clone());
        assert_eq!(ensure(&gpus(Accel::Rocm, 1), &settings).await.unwrap(), given);
        settings.vllm = Some(dir.path().join("nope"));
        assert!(ensure(&gpus(Accel::Cuda, 1), &settings).await.unwrap_err().contains("vllm not found at"));
        settings.vllm = None;
        if install::which("vllm").is_some() {
            return; // the rest is about machines without vllm on PATH
        }
        // Only NVIDIA on Linux gets a managed install.
        let err = ensure(&gpus(Accel::Rocm, 1), &settings).await.unwrap_err();
        assert!(err.contains("NVIDIA GPUs only"), "{err}");
        assert!(ensure(&gpus(Accel::Cpu, 0), &settings).await.is_err());
        // A finished managed install is reused without running uv.
        if std::env::consts::OS == "linux" {
            let venv = settings.engines_dir().join(format!("vllm-{VERSION}"));
            std::fs::create_dir_all(venv.join("bin")).unwrap();
            std::fs::write(venv.join("bin").join("vllm"), "").unwrap();
            std::fs::write(venv.join(COMPLETE), VERSION).unwrap();
            assert_eq!(ensure(&gpus(Accel::Cuda, 1), &settings).await.unwrap(), venv.join("bin").join("vllm"));
        }
    }

    #[test]
    fn rocm_devices_and_errors() {
        let hw = gpus(Accel::Rocm, 2);
        let settings = settings_in(Path::new("/d"));
        let spec = parse("q=Qwen/Qwen3-8B,engine=vllm").unwrap();
        let plans = plan(std::slice::from_ref(&spec), &hw).unwrap();
        let c = command(&spec, &plans[1], &hw, Path::new("vllm"), 8100, &settings).unwrap();
        assert!(c.env.iter().any(|(k, v)| k == "HIP_VISIBLE_DEVICES" && v == "1"), "{:?}", c.env);
        assert!(c.env.contains(&("HF_HOME".into(), "/d/hf".into())));
        let mut nosource = spec.clone();
        nosource.source = None;
        assert!(
            command(&nosource, &plans[0], &hw, Path::new("vllm"), 8100, &settings).unwrap_err().contains("no source")
        );
    }

    #[test]
    fn serve_command() {
        let hw = gpus(Accel::Cuda, 4);
        let settings = Settings {
            data_dir: "/d".into(),
            hf_home: "/d/hf".into(),
            llama_server: None,
            vllm: None,
            whisper_server: None,
            worker_name: "w".into(),
        };
        let spec = parse(r#"qwen=Qwen/Qwen3-32B,tp=2,max-len=32768,args="--enforce-eager""#).unwrap();
        let plans = plan(std::slice::from_ref(&spec), &hw).unwrap();
        assert_eq!(plans.len(), 2);
        let c = command(&spec, &plans[1], &hw, Path::new("/v/bin/vllm"), 8100, &settings).unwrap();
        assert_eq!(
            c.display(),
            "/v/bin/vllm serve Qwen/Qwen3-32B --host 127.0.0.1 --port 8100 --served-model-name qwen --max-num-seqs 64 \
             --tensor-parallel-size 2 --gpu-memory-utilization 0.9 --max-model-len 32768 --enforce-eager"
        );
        let spec = parse("q=Qwen/Qwen3-8B,lora=sql=org/sql-lora,lora=chat=/loras/chat").unwrap();
        let p = &plan(std::slice::from_ref(&spec), &hw).unwrap()[0];
        let line = command(&spec, p, &hw, Path::new("vllm"), 8101, &settings).unwrap().display();
        assert!(
            line.contains("--enable-lora --max-loras 2 --lora-modules sql=org/sql-lora chat=/loras/chat"),
            "{line}"
        );
        assert!(c.env.contains(&("CUDA_VISIBLE_DEVICES".into(), "2,3".into())));
        assert_eq!(c.label, "qwen/1");
    }
}
