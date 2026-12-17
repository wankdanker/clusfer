//! End to end with a real engine: the `clusfer` binary as gateway and workers, each worker
//! installing llama.cpp and serving a 135M-parameter GGUF model on the CPU.
//!
//! Downloads about 25 MB (llama.cpp) and 100 MB (the model), so it runs only when
//! `CLUSFER_E2E_LLAMACPP=1`; CI runs it in its own job. Needs `nats-server` on PATH.

use lictor_store_nats::testing::NatsServer;
use serde_json::{Value, json};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// SmolLM2 with a LoRA adapter for it (4.9 MB), served as `bt`.
const MODEL: &str = "tiny=unsloth/SmolLM2-135M-Instruct-GGUF:Q4_K_M,slots=2,max-len=1024,\
                     lora=bt=unileon-robotics/SmolLM2-135M-Instruct-BehaviorTree-LoRA-GGUF/f16.gguf";
/// llama.cpp's own test decision model (331 KB): answers System One questions, no text.
const DECISION: &str = "dec=ggml-org-dev/tiny-Decision-2.0-Kai-0.6B-for-testing-GGUF:Q4_0,slots=2,max-len=512";
/// BGE small (36 MB), an embedding model: llama.cpp serves it with `--embeddings`.
const EMBED: &str = "embed=ggml-org/bge-small-en-v1.5-Q8_0-GGUF:Q8_0,endpoints=embeddings,slots=2,max-len=512";
const KEY: &str = "e2e-key";

struct Proc(Child);

impl Drop for Proc {
    fn drop(&mut self) {
        terminate(&mut self.0);
    }
}

fn terminate(child: &mut Child) {
    #[cfg(unix)]
    // SAFETY: plain syscall on our own child.
    unsafe {
        libc::kill(child.id() as i32, libc::SIGTERM);
    }
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        if let Ok(Some(_)) = child.try_wait() {
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let _ = child.kill();
    let _ = child.wait();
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

async fn chat(client: reqwest::Client, gw: String, prompt: String) -> reqwest::Response {
    client
        .post(format!("{gw}/v1/chat/completions"))
        .bearer_auth(KEY)
        .json(&json!({"model": "tiny", "messages": [{"role": "user", "content": prompt}], "max_tokens": 8}))
        .send()
        .await
        .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn two_llamacpp_workers_answer_and_survive_one_stopping() {
    if std::env::var("CLUSFER_E2E_LLAMACPP").is_err() {
        eprintln!("skipping: set CLUSFER_E2E_LLAMACPP=1 to run (downloads llama.cpp and a small model)");
        return;
    }
    clusfer_worker::install_crypto();
    let server = NatsServer::start().expect("nats-server on PATH");
    let dir = tempfile::tempdir().unwrap();
    // Both workers share one data directory, as two workers on one machine would: the
    // second finds the install and the weights the first made, or makes them at the same time.
    let data = dir.path().join("data");
    let data = data.to_str().unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let listen = format!("127.0.0.1:{port}");
    let metrics_port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let metrics_addr = format!("127.0.0.1:{metrics_port}");
    let gw = format!("http://{listen}");
    let _gateway = clusfer(&["gateway", "--listen", &listen], &server.url(), &dir.path().join("gw.log"));
    let mut a = clusfer(
        &["worker", "--name", "a", "--accel", "cpu", "--data-dir", data, "--model", MODEL, "--model", EMBED],
        &server.url(),
        &dir.path().join("a.log"),
    );
    let _b = clusfer(
        &[
            "worker",
            "--name",
            "b",
            "--accel",
            "cpu",
            "--data-dir",
            data,
            "--model",
            MODEL,
            "--model",
            DECISION,
            "--metrics-listen",
            &metrics_addr,
        ],
        &server.url(),
        &dir.path().join("b.log"),
    );
    let client = reqwest::Client::builder().timeout(Duration::from_secs(120)).build().unwrap();
    let logs = || {
        ["gw", "a", "b"]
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

    // First answer: both workers install and load within a few minutes.
    let started = Instant::now();
    let first = loop {
        if let Ok(r) = client
            .post(format!("{gw}/v1/chat/completions"))
            .bearer_auth(KEY)
            .json(&json!({"model": "tiny", "messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 8}))
            .send()
            .await
            && r.status() == 200
        {
            break r;
        }
        assert!(started.elapsed() < Duration::from_secs(300), "no answer within 5 minutes\n{}", logs());
        tokio::time::sleep(Duration::from_secs(2)).await;
    };
    let worker = first.headers()["x-clusfer-worker"].to_str().unwrap().to_string();
    let body: Value = first.json().await.unwrap();
    assert_eq!(body["model"], "tiny");
    assert!(body["usage"]["completion_tokens"].as_u64().unwrap() > 0, "{body}");
    assert!(body["choices"][0]["message"]["content"].as_str().is_some_and(|c| !c.is_empty()), "{body}");
    assert!(worker == "a/tiny/0" || worker == "b/tiny/0", "{worker}");

    // A streamed answer: several chunks of deltas, then [DONE].
    let resp = client
        .post(format!("{gw}/v1/chat/completions"))
        .bearer_auth(KEY)
        .json(&json!({
            "model": "tiny", "stream": true, "max_tokens": 16,
            "stream_options": {"include_usage": true},
            "messages": [{"role": "user", "content": "Count from one to ten"}],
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200, "{}", logs());
    assert!(resp.headers()["content-type"].to_str().unwrap().starts_with("text/event-stream"));
    let text = resp.text().await.unwrap();
    let deltas = text.matches("\"delta\"").count();
    assert!(deltas >= 4, "expected several deltas, got {deltas}:\n{text}");
    assert!(text.trim_end().ends_with("data: [DONE]"), "{text}");
    assert!(text.contains("\"usage\""), "{text}");

    // Affinity: a conversation's next turn goes to the instance that answered it, which
    // still has its prompt cached, so llama.cpp reuses it (timings.cache_n).
    let system = "You are a careful assistant. ".repeat(40);
    let turn = |messages: Value| {
        client
            .post(format!("{gw}/v1/chat/completions"))
            .bearer_auth(KEY)
            .json(&json!({"model": "tiny", "max_tokens": 8, "messages": messages}))
            .send()
    };
    let first = json!([{"role": "system", "content": system}, {"role": "user", "content": "Name a colour"}]);
    let r1 = turn(first.clone()).await.unwrap();
    let w1 = r1.headers()["x-clusfer-worker"].to_str().unwrap().to_string();
    assert_eq!(r1.headers()["x-clusfer-affinity"], "new");
    let b1: Value = r1.json().await.unwrap();
    let mut second = first.as_array().unwrap().clone();
    second.push(b1["choices"][0]["message"].clone());
    second.push(json!({"role": "user", "content": "And another"}));
    let r2 = turn(Value::Array(second)).await.unwrap();
    // Logs on failure: this once came back "new" in CI (w1 not seen as healthy?).
    assert_eq!(r2.headers()["x-clusfer-affinity"], "pinned", "turn 1 went to {w1}\n{}", logs());
    assert_eq!(r2.headers()["x-clusfer-worker"].to_str().unwrap(), w1);
    let b2: Value = r2.json().await.unwrap();
    let cached = b2["timings"]["cache_n"].as_u64().unwrap_or(0);
    assert!(cached > 100, "expected the first turn's prompt to be reused: {}", b2["timings"]);

    // Both workers serve once both are loaded.
    let mut seen = std::collections::BTreeSet::new();
    let deadline = Instant::now() + Duration::from_secs(180);
    while seen.len() < 2 {
        assert!(Instant::now() < deadline, "only {seen:?} answered\n{}", logs());
        let batch: Vec<_> = (0..6).map(|i| chat(client.clone(), gw.clone(), format!("Count to {i}"))).collect();
        for r in futures::future::join_all(batch).await {
            if r.status() == 200 {
                seen.insert(r.headers()["x-clusfer-worker"].to_str().unwrap().to_string());
            }
        }
    }

    // The registry has both instances, probed: what llama.cpp answers, and the context
    // each slot has (max-len).
    let deadline = Instant::now() + Duration::from_secs(60);
    let model = loop {
        let list: Value =
            client.get(format!("{gw}/v1/models")).bearer_auth(KEY).send().await.unwrap().json().await.unwrap();
        let m = list["data"].as_array().unwrap().iter().find(|m| m["id"] == "tiny").cloned().unwrap_or_default();
        if m["clusfer"]["healthy"] == 2 && m["capabilities"]["endpoints"].is_array() {
            break m;
        }
        assert!(Instant::now() < deadline, "capabilities never appeared: {list}\n{}", logs());
        tokio::time::sleep(Duration::from_millis(500)).await;
    };
    assert_eq!(model["id"], "tiny");
    assert_eq!(model["clusfer"]["slots"], 4, "{model}");
    assert_eq!(model["max_model_len"], 1024, "{model}");
    assert_eq!(model["clusfer"]["sources"], json!(["unsloth/SmolLM2-135M-Instruct-GGUF:Q4_K_M"]), "{model}");
    let endpoints = model["capabilities"]["endpoints"].as_array().unwrap();
    assert!(endpoints.contains(&json!("chat")) && endpoints.contains(&json!("completions")), "{model}");
    assert!(!endpoints.contains(&json!("embeddings")), "started without --embeddings: {model}");
    let refused = client
        .post(format!("{gw}/v1/embeddings"))
        .bearer_auth(KEY)
        .json(&json!({"model": "tiny", "input": "hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(refused.status(), 400);

    // The LoRA adapter is its own model on the same instances, and changes the answer.
    let list: Value =
        client.get(format!("{gw}/v1/models")).bearer_auth(KEY).send().await.unwrap().json().await.unwrap();
    let bt = list["data"].as_array().unwrap().iter().find(|m| m["id"] == "bt").expect("the adapter is listed");
    assert_eq!(bt["parent"], "tiny", "{bt}");
    assert_eq!(bt["clusfer"]["healthy"], 2, "{bt}");
    assert_eq!(
        bt["clusfer"]["sources"],
        json!(["unileon-robotics/SmolLM2-135M-Instruct-BehaviorTree-LoRA-GGUF/f16.gguf"]),
        "{bt}"
    );
    let answer = |model: &'static str| {
        let client = client.clone();
        let gw = gw.clone();
        async move {
            let r = client
                .post(format!("{gw}/v1/chat/completions"))
                .bearer_auth(KEY)
                .json(&json!({
                    "model": model, "max_tokens": 24, "temperature": 0, "seed": 1,
                    "messages": [{"role": "user", "content": "Make the robot pick up the cup"}],
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(r.status(), 200);
            let b: Value = r.json().await.unwrap();
            b["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string()
        }
    };
    let (base, adapted, base_again) = (answer("tiny").await, answer("bt").await, answer("tiny").await);
    assert_eq!(base, base_again, "greedy answers repeat");
    assert_ne!(base, adapted, "the adapter changed nothing:\n{base}");
    // The decision model, on worker b only: System One answers, and chat is refused.
    let started = Instant::now();
    let decision = loop {
        let r = client
            .post(format!("{gw}/v1/systemone"))
            .bearer_auth(KEY)
            .json(&json!({"model": "dec", "state": "The cat sat on the mat.", "questions": {
                "animal": {"type": "noul", "instructions": "Is there an animal?"},
                "where": {"type": "choice", "instructions": "Where is the cat?",
                    "criteria": {"mat": "on a mat", "roof": "on a roof"}}}}))
            .send()
            .await
            .unwrap();
        if r.status() == 200 {
            break r;
        }
        assert!(
            started.elapsed() < Duration::from_secs(120),
            "{}: {}\n{}",
            r.status(),
            r.text().await.unwrap(),
            logs()
        );
        tokio::time::sleep(Duration::from_secs(1)).await;
    };
    assert_eq!(decision.headers()["x-clusfer-worker"], "b/dec/0");
    let d: Value = decision.json().await.unwrap();
    assert!(d["answers"]["animal"]["noul"].as_f64().is_some_and(|p| (0.0..=1.0).contains(&p)), "{d}");
    assert!(["mat", "roof"].contains(&d["answers"]["where"]["choice"].as_str().unwrap_or("")), "{d}");
    let list: Value =
        client.get(format!("{gw}/v1/models")).bearer_auth(KEY).send().await.unwrap().json().await.unwrap();
    let dec = list["data"].as_array().unwrap().iter().find(|m| m["id"] == "dec").expect("dec is listed");
    assert_eq!(dec["capabilities"]["endpoints"], json!(["systemone"]), "{dec}");
    let refused = client
        .post(format!("{gw}/v1/chat/completions"))
        .bearer_auth(KEY)
        .json(&json!({"model": "dec", "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(refused.status(), 400);

    // The embedding model, on worker a only: vectors for each input, and chat is refused.
    let started = Instant::now();
    let embedded = loop {
        let r = client
            .post(format!("{gw}/v1/embeddings"))
            .bearer_auth(KEY)
            .json(&json!({"model": "embed", "input": ["The cat sat on the mat.", "A dog ran in the park."]}))
            .send()
            .await
            .unwrap();
        if r.status() == 200 {
            break r;
        }
        assert!(
            started.elapsed() < Duration::from_secs(120),
            "{}: {}\n{}",
            r.status(),
            r.text().await.unwrap(),
            logs()
        );
        tokio::time::sleep(Duration::from_secs(1)).await;
    };
    assert_eq!(embedded.headers()["x-clusfer-worker"], "a/embed/0");
    let e: Value = embedded.json().await.unwrap();
    let vectors = e["data"].as_array().unwrap();
    assert_eq!(vectors.len(), 2, "{e}");
    assert_eq!(vectors[0]["embedding"].as_array().map(Vec::len), Some(384), "bge-small has 384 dimensions");
    let refused = client
        .post(format!("{gw}/v1/chat/completions"))
        .bearer_auth(KEY)
        .json(&json!({"model": "embed", "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(refused.status(), 400);

    // Worker b's metrics: its own, and llama.cpp's passed through.
    let own = client.get(format!("http://{metrics_addr}/metrics")).send().await.unwrap().text().await.unwrap();
    assert!(own.contains(r#"clusfer_worker_jobs_total{instance="b/dec/0",model="dec",result="2xx"}"#), "{own}");
    assert!(own.contains(r#"clusfer_worker_engine_healthy{instance="b/tiny/0"} 1"#), "{own}");
    let engine = client.get(format!("http://{metrics_addr}/engines/b/tiny/0/metrics")).send().await.unwrap();
    assert_eq!(engine.status(), 200);
    let engine = engine.text().await.unwrap();
    assert!(engine.contains("llamacpp:"), "{engine}");

    let status = Command::new(env!("CARGO_BIN_EXE_clusfer"))
        .args(["status", "--json"])
        .env("CLUSFER_NATS_URL", server.url())
        .output()
        .unwrap();
    assert!(status.status.success(), "{}", String::from_utf8_lossy(&status.stderr));
    let status: Value = serde_json::from_slice(&status.stdout).unwrap();
    // Two instances, each registered under the model's name and the adapter's, dec and embed.
    assert_eq!(status["instances"].as_array().unwrap().len(), 6, "{status}");
    let names: Vec<&str> = status["models"].as_array().unwrap().iter().filter_map(|m| m["model"].as_str()).collect();
    assert_eq!(names, ["bt", "dec", "embed", "tiny"], "{status}");

    // Stop worker a (drains, then stops its engine); b keeps answering everything.
    terminate(&mut a.0);
    let a_log = std::fs::read_to_string(dir.path().join("a.log")).unwrap();
    assert!(a_log.contains("engine stopped"), "worker a did not stop its engine\n{a_log}");
    for i in 0..4 {
        let r = chat(client.clone(), gw.clone(), format!("Again {i}")).await;
        assert_eq!(r.status(), 200, "{}", logs());
        assert_eq!(r.headers()["x-clusfer-worker"], "b/tiny/0");
    }
}
