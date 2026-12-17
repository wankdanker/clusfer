//! Engine processes: start, forward output to the log, restart with backoff, stop.

use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio_util::sync::CancellationToken;

/// One engine process to keep running.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spec {
    /// Shown on every log line, e.g. `tiny/0`.
    pub label: String,
    pub program: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
}

impl Spec {
    /// The command line, for logs.
    pub fn display(&self) -> String {
        std::iter::once(self.program.display().to_string())
            .chain(self.args.iter().map(|a| if a.contains(' ') { format!("'{a}'") } else { a.clone() }))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// How long a stopped engine gets to exit after SIGTERM before it is killed.
pub const STOP_GRACE: Duration = Duration::from_secs(20);
const BACKOFF_MAX: Duration = Duration::from_secs(60);
/// A run this long resets the restart backoff.
const STABLE: Duration = Duration::from_secs(300);

/// Keep `spec` running until `stop` is cancelled, then stop it. Restarts after an exit with
/// exponential backoff (1 s up to 60 s). `instance` labels its restarts in the metrics, as
/// the pull loop labels the instance's jobs (`<worker>/<model>/<n>`).
pub async fn supervise(spec: Spec, instance: String, stop: CancellationToken) {
    let mut backoff = Duration::from_secs(1);
    loop {
        if stop.is_cancelled() {
            return;
        }
        tracing::info!(instance = %spec.label, command = %spec.display(), "starting engine");
        let started = Instant::now();
        match spawn(&spec) {
            Ok(mut child) => {
                tokio::select! {
                    status = child.wait() => {
                        let sigill = status.as_ref().is_ok_and(illegal_instruction);
                        let status = status.map(|s| s.to_string()).unwrap_or_else(|e| e.to_string());
                        tracing::warn!(instance = %spec.label, %status, "engine exited");
                        if sigill {
                            tracing::error!(
                                instance = %spec.label,
                                program = %spec.program.display(),
                                "illegal instruction: the engine was built for a newer CPU than this one; \
                                 rebuild it here, or for any CPU (llama.cpp/whisper.cpp: -DGGML_NATIVE=OFF)"
                            );
                        }
                        crate::metrics::global().restarted(&instance);
                    }
                    _ = stop.cancelled() => {
                        terminate(&mut child, &spec.label).await;
                        return;
                    }
                }
            }
            Err(e) => tracing::error!(instance = %spec.label, error = %e, "cannot start engine"),
        }
        if started.elapsed() > STABLE {
            backoff = Duration::from_secs(1);
        }
        tracing::info!(instance = %spec.label, delay_s = backoff.as_secs(), "restarting engine");
        tokio::select! {
            _ = tokio::time::sleep(backoff) => {}
            _ = stop.cancelled() => return,
        }
        backoff = (backoff * 2).min(BACKOFF_MAX);
    }
}

/// Whether an engine died of an illegal instruction (a build for another CPU).
fn illegal_instruction(status: &std::process::ExitStatus) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        status.signal() == Some(libc::SIGILL)
    }
    #[cfg(not(unix))]
    {
        let _ = status;
        false
    }
}

fn spawn(spec: &Spec) -> std::io::Result<tokio::process::Child> {
    let mut cmd = tokio::process::Command::new(&spec.program);
    cmd.args(&spec.args)
        .envs(spec.env.iter().map(|(k, v)| (k, v)))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    {
        // Its own process group, so stopping it reaches the workers it starts (vLLM with tp > 1).
        cmd.process_group(0);
    }
    #[cfg(target_os = "linux")]
    // SAFETY: prctl is async-signal-safe; this only asks the kernel to stop the engine if the
    // worker dies without stopping it.
    unsafe {
        cmd.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
            Ok(())
        });
    }
    let mut child = cmd.spawn()?;
    if let Some(out) = child.stdout.take() {
        tokio::spawn(forward(out, spec.label.clone()));
    }
    if let Some(err) = child.stderr.take() {
        tokio::spawn(forward(err, spec.label.clone()));
    }
    Ok(child)
}

async fn forward(stream: impl AsyncRead + Unpin, label: String) {
    let mut lines = BufReader::new(stream).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let line = line.trim_end();
        if !line.is_empty() {
            tracing::info!(target: "clusfer::engine", instance = %label, "{line}");
        }
    }
}

async fn terminate(child: &mut tokio::process::Child, label: &str) {
    tracing::info!(instance = %label, "stopping engine");
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        // SAFETY: plain syscall; the negative pid addresses the engine's process group.
        unsafe {
            libc::kill(-(pid as i32), libc::SIGTERM);
        }
        if let Ok(Ok(status)) = tokio::time::timeout(STOP_GRACE, child.wait()).await {
            tracing::info!(instance = %label, %status, "engine stopped");
            return;
        }
        tracing::warn!(instance = %label, "engine did not stop in time; killing it");
        unsafe {
            libc::kill(-(pid as i32), libc::SIGKILL);
        }
    }
    let _ = child.kill().await;
}

/// A free TCP port on 127.0.0.1 for an engine to listen on.
pub fn free_port() -> std::io::Result<u16> {
    Ok(std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn restarts_then_stops() {
        let dir = tempfile::tempdir().unwrap();
        let count = dir.path().join("count");
        let script = format!("echo run >> {}; sleep 0.2", count.display());
        let spec = Spec { label: "t/0".into(), program: "sh".into(), args: vec!["-c".into(), script], env: vec![] };
        let stop = CancellationToken::new();
        let task = tokio::spawn(supervise(spec, "host/t/0".into(), stop.clone()));
        tokio::time::sleep(Duration::from_millis(1800)).await;
        stop.cancel();
        tokio::time::timeout(Duration::from_secs(5), task).await.unwrap().unwrap();
        let runs = std::fs::read_to_string(&count).unwrap().lines().count();
        assert!(runs >= 2, "expected a restart, got {runs} runs");
        // Restarts carry the instance label the pull loop's metrics use.
        let m = crate::metrics::global().render();
        assert!(m.contains(r#"clusfer_worker_engine_restarts_total{instance="host/t/0"}"#), "{m}");
    }

    #[tokio::test]
    async fn an_illegal_instruction_is_recognised() {
        let status = tokio::process::Command::new("sh").args(["-c", "kill -ILL $$"]).status().await.unwrap();
        assert!(illegal_instruction(&status));
        let status = tokio::process::Command::new("sh").args(["-c", "exit 1"]).status().await.unwrap();
        assert!(!illegal_instruction(&status));
    }

    #[tokio::test]
    async fn stop_terminates_a_long_running_engine() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("term");
        let script = format!("trap 'echo bye > {}; exit 0' TERM; while true; do sleep 0.05; done", marker.display());
        let spec = Spec { label: "t/0".into(), program: "sh".into(), args: vec!["-c".into(), script], env: vec![] };
        let stop = CancellationToken::new();
        let task = tokio::spawn(supervise(spec, "host/t/1".into(), stop.clone()));
        tokio::time::sleep(Duration::from_millis(300)).await;
        stop.cancel();
        tokio::time::timeout(Duration::from_secs(5), task).await.unwrap().unwrap();
        assert!(marker.exists(), "engine did not get SIGTERM");
    }
}
