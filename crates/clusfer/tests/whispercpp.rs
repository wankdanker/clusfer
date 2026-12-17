//! End to end with whisper.cpp: the `clusfer` binary as gateway and worker, the worker
//! running `whisper-server` with whisper's tiny English model (78 MB, downloaded from
//! Hugging Face), answering OpenAI-style multipart uploads.
//!
//! Runs only when `CLUSFER_E2E_WHISPERCPP` names a whisper.cpp checkout built with
//! `cmake -B build && cmake --build build --target whisper-server`; it uses its
//! `build/bin/whisper-server` and `samples/jfk.wav`. CI runs it in its own job. Needs
//! `nats-server` on PATH.

use lictor_store_nats::testing::NatsServer;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const KEY: &str = "e2e-key";
const MODEL: &str = "stt=ggerganov/whisper.cpp/ggml-tiny.en.bin";

struct Proc(Child);

impl Drop for Proc {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: plain syscall on our own child.
        unsafe {
            libc::kill(self.0.id() as i32, libc::SIGTERM);
        }
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.0.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn clusfer(args: &[&str], nats: &str, log: &Path) -> Proc {
    let log = std::fs::File::create(log).unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_clusfer"))
        .args(args)
        .env("CLUSFER_NATS_URL", nats)
        .env("CLUSFER_API_KEY", KEY)
        .env_remove("CLUSFER_MODEL")
        .stdout(Stdio::null())
        .stderr(log)
        .spawn()
        .unwrap();
    Proc(child)
}

/// A multipart form with text fields and one file.
fn form(fields: &[(&str, &str)], audio: &[u8]) -> (String, Vec<u8>) {
    let b = "e2e-boundary-41c9";
    let mut body = Vec::new();
    for (k, v) in fields {
        body.extend(format!("--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").bytes());
    }
    body.extend(
        format!("--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"jfk.wav\"\r\nContent-Type: audio/wav\r\n\r\n")
            .bytes(),
    );
    body.extend_from_slice(audio);
    body.extend(format!("\r\n--{b}--\r\n").bytes());
    (format!("multipart/form-data; boundary={b}"), body)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_whispercpp_worker_transcribes_uploads() {
    let Some(src) = std::env::var_os("CLUSFER_E2E_WHISPERCPP").map(PathBuf::from) else {
        eprintln!("skipping: set CLUSFER_E2E_WHISPERCPP to a built whisper.cpp checkout to run");
        return;
    };
    let server_bin = src.join("build/bin/whisper-server");
    let audio = std::fs::read(src.join("samples/jfk.wav")).expect("samples/jfk.wav");
    clusfer_worker::install_crypto();
    let nats = NatsServer::start().expect("nats-server on PATH");
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let listen = format!("127.0.0.1:{port}");
    let gw = format!("http://{listen}");
    let _gateway = clusfer(&["gateway", "--listen", &listen], &nats.url(), &dir.path().join("gw.log"));
    let _worker = clusfer(
        &[
            "worker",
            "--name",
            "a",
            "--accel",
            "cpu",
            "--data-dir",
            data.to_str().unwrap(),
            "--whisper-server",
            server_bin.to_str().unwrap(),
            "--model",
            MODEL,
        ],
        &nats.url(),
        &dir.path().join("a.log"),
    );
    let logs = || {
        ["gw", "a"]
            .iter()
            .map(|n| {
                format!(
                    "--- {n}.log\n{}",
                    std::fs::read_to_string(dir.path().join(format!("{n}.log"))).unwrap_or_default()
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    let client = reqwest::Client::builder().timeout(Duration::from_secs(120)).build().unwrap();
    let post = |path: &str, fields: &[(&str, &str)]| {
        let (ct, body) = form(fields, &audio);
        client.post(format!("{gw}{path}")).bearer_auth(KEY).header("content-type", ct).body(body).send()
    };

    let started = Instant::now();
    let first = loop {
        if let Ok(r) = post("/v1/audio/transcriptions", &[("model", "stt")]).await
            && r.status() == 200
        {
            break r.json::<Value>().await.unwrap();
        }
        assert!(started.elapsed() < Duration::from_secs(300), "no answer within 5 minutes\n{}", logs());
        tokio::time::sleep(Duration::from_secs(2)).await;
    };
    let text = first["text"].as_str().unwrap_or_default().to_lowercase();
    assert!(text.contains("country"), "transcript: {first}\n{}", logs());

    // Other response formats pass through, and translations reach the same server.
    let r = post("/v1/audio/transcriptions", &[("model", "stt"), ("response_format", "text")]).await.unwrap();
    assert_eq!(r.status(), 200);
    assert!(r.text().await.unwrap().to_lowercase().contains("country"));
    let r = post("/v1/audio/translations", &[("model", "stt")]).await.unwrap();
    assert_eq!(r.status(), 200, "{}", logs());
    assert!(r.json::<Value>().await.unwrap()["text"].as_str().unwrap_or_default().to_lowercase().contains("country"));

    // The model lists what it serves, and a chat request for it is refused up front.
    let models: Value =
        client.get(format!("{gw}/v1/models")).bearer_auth(KEY).send().await.unwrap().json().await.unwrap();
    let stt = models["data"].as_array().unwrap().iter().find(|m| m["id"] == "stt").expect("stt listed").clone();
    let eps = stt.to_string();
    assert!(eps.contains("transcriptions") && eps.contains("translations"), "{stt}");
    let r = client
        .post(format!("{gw}/v1/chat/completions"))
        .bearer_auth(KEY)
        .json(&serde_json::json!({"model": "stt", "messages": []}))
        .send()
        .await
        .unwrap();
    assert!(r.status().is_client_error(), "chat on a speech model: {}", r.status());
}
