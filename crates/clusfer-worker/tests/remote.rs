//! `engine=remote` against a stub OpenAI-compatible provider: credentials from the
//! environment or Google, templated headers, the model's name at the remote, a refused key
//! resting the instance, and a rate limit sending the job back.

use axum::http::{HeaderMap, StatusCode};
use axum::routing::post;
use bytes::Bytes;
use clusfer_worker::engine::{self, Programs, Settings};
use clusfer_worker::hw::{Accel, Hardware};
use clusfer_worker::spec::parse;
use clusfer_worker::{Body, ExecError, Instance};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// A provider at `/api/v1` that wants `Bearer sk-remote` or a Google token, and
/// `X-Project: proj-9`. It answers with the model it was asked for, and 429 for `rate/limited`.
async fn provider() -> String {
    let chat = post(|headers: HeaderMap, body: Bytes| async move {
        let h = |n: &str| headers.get(n).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
        if !matches!(h("authorization").as_str(), "Bearer sk-remote" | "Bearer ya29.from-google") {
            return (StatusCode::UNAUTHORIZED, axum::Json(serde_json::json!({"error": "bad key"})));
        }
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        if v["model"] == "rate/limited" {
            return (StatusCode::TOO_MANY_REQUESTS, axum::Json(serde_json::json!({"error": "slow down"})));
        }
        (StatusCode::OK, axum::Json(serde_json::json!({"model": v["model"], "project": h("x-project")})))
    });
    let token = post(|body: String| async move {
        assert!(body.contains("grant_type=refresh_token"), "{body}");
        axum::Json(serde_json::json!({"access_token": "ya29.from-google", "expires_in": 3600}))
    });
    let app = axum::Router::new().route("/api/v1/chat/completions", chat).route("/token", token);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}

fn start(spec: &str) -> (Vec<Instance>, Vec<Vec<clusfer_worker::announce::InstanceInfo>>) {
    let hw = Hardware { accel: Accel::Cpu, gpus: vec![], cpus: 4, mem_mib: 8192 };
    let specs = vec![parse(spec).unwrap()];
    let plans = engine::plan(&specs, &hw).unwrap();
    let settings = Settings {
        data_dir: "/nonexistent".into(),
        hf_home: "/nonexistent/hf".into(),
        llama_server: None,
        vllm: None,
        whisper_server: None,
        worker_name: "box".into(),
    };
    let stop = CancellationToken::new();
    let started = engine::start(&specs, &plans, &hw, &Programs::default(), &settings, &stop, &stop).unwrap();
    (started.instances, started.infos)
}

fn job(model: &str) -> clusfer_proto::Job {
    clusfer_proto::Job {
        id: "j".into(),
        model: model.into(),
        path: "/v1/chat/completions".into(),
        reply_to: "r".into(),
        deadline_ms: clusfer_proto::now_ms() + 10_000,
        content_type: "application/json".into(),
        key_id: String::new(),
        body: Bytes::from(format!(r#"{{"model":"{model}","messages":[]}}"#)),
        body_ref: None,
    }
}

async fn answer(inst: &Instance, model: &str) -> Result<serde_json::Value, ExecError> {
    let resp = inst.executor.run(&job(model)).await?;
    assert_eq!(resp.status, 200);
    let Body::Whole(b) = resp.body else { panic!("a stream") };
    Ok(serde_json::from_slice(&b).unwrap())
}

#[tokio::test]
async fn a_remote_gets_its_own_model_name_the_key_and_the_headers() {
    clusfer_worker::install_crypto();
    let url = provider().await;
    // SAFETY: names used by this test only, set before anything reads them.
    unsafe {
        std::env::set_var("REMOTE_T1_KEY", "sk-remote");
        std::env::set_var("CLUSFER_VAR_REMOTE_T1_PROJECT", "proj-9");
    }
    let (instances, infos) = start(&format!(
        "fast=google/gemini-2.5-flash,engine=remote,url={url}/api/v1/,key-env=REMOTE_T1_KEY,\
         header=X-Project=${{CLUSFER_VAR_REMOTE_T1_PROJECT}},alias=gem,tier=overflow,overflow-after=3s"
    ));
    let inst = &instances[0];
    assert_eq!(inst.models, ["fast", "gem"]);
    assert_eq!(inst.slots, engine::remote::DEFAULT_SLOTS);
    for asked in ["fast", "gem"] {
        let v = answer(inst, asked).await.unwrap();
        assert_eq!(v["model"], "google/gemini-2.5-flash", "asked {asked}");
        assert_eq!(v["project"], "proj-9");
    }
    let info = &infos[0][0];
    assert_eq!(info.base_url, url, "only the origin is registered");
    assert_eq!(info.source.as_deref(), Some(format!("google/gemini-2.5-flash at {url}").as_str()));
    assert!(info.self_health && info.health_url.is_none());
    assert_eq!(info.tier.as_deref(), Some("overflow"));
    assert_eq!(info.endpoints, Some(["chat".to_string()].into()));
    let reg = info.registration();
    reg.validate().unwrap();
    assert!(!format!("{reg:?}").contains("sk-remote"), "the key never reaches the registry");
}

#[tokio::test]
async fn a_refused_key_rests_the_instance_and_a_rate_limit_retries() {
    clusfer_worker::install_crypto();
    let url = provider().await;
    unsafe {
        std::env::set_var("REMOTE_T2_KEY", "sk-wrong");
        std::env::set_var("REMOTE_T2_GOOD", "sk-remote");
        std::env::set_var("CLUSFER_VAR_REMOTE_T2", "x");
    }
    let (instances, _) =
        start(&format!("m=some/model,engine=remote,url={url}/api/v1,key-env=REMOTE_T2_KEY,header=X-Project=p"));
    let inst = &instances[0];
    assert!(*inst.healthy.borrow());
    let e = answer(inst, "m").await.unwrap_err();
    assert!(matches!(&e, ExecError::Retryable(m) if m.contains("refused the credentials")), "{e:?}");
    assert!(!*inst.healthy.borrow(), "unhealthy, so the pull loop stops taking jobs");

    let (instances, _) = start(&format!("m=rate/limited,engine=remote,url={url}/api/v1,key-env=REMOTE_T2_GOOD"));
    let e = answer(&instances[0], "m").await.unwrap_err();
    assert!(matches!(&e, ExecError::Retryable(m) if m.contains("429")), "{e:?}");
    assert!(*instances[0].healthy.borrow(), "a rate limit is not a health problem");
}

#[tokio::test]
async fn google_credentials_become_bearer_tokens() {
    clusfer_worker::install_crypto();
    let url = provider().await;
    let dir = tempfile::tempdir().unwrap();
    let creds = dir.path().join("adc.json");
    std::fs::write(
        &creds,
        serde_json::json!({"type": "authorized_user", "client_id": "id", "client_secret": "s",
            "refresh_token": "1//r", "token_uri": format!("{url}/token")})
        .to_string(),
    )
    .unwrap();
    // Only this test in this binary reads Google's variable.
    unsafe { std::env::set_var("GOOGLE_APPLICATION_CREDENTIALS", &creds) };
    let (instances, _) = start(&format!(
        "vertex=google/gemini-2.5-flash,engine=remote,url={url}/api/v1,auth=google,header=X-Project=p,slots=4"
    ));
    assert_eq!(instances[0].slots, 4);
    let v = tokio::time::timeout(Duration::from_secs(5), answer(&instances[0], "vertex")).await.unwrap().unwrap();
    assert_eq!(v["model"], "google/gemini-2.5-flash");
}

#[test]
fn bad_remote_specs_fail_at_start() {
    let hw = Hardware { accel: Accel::Cpu, gpus: vec![], cpus: 4, mem_mib: 8192 };
    let plan = |s: &str| engine::plan(&[parse(s).unwrap()], &hw);
    assert!(plan("m,engine=remote").unwrap_err().contains("needs url="));
    assert!(plan("m=a/b,engine=remote,url=https://x,lora=l=c/d").unwrap_err().contains("LoRA"));
    assert!(plan("m=a/b-GGUF:Q4,header=X-A=b").unwrap_err().contains("engine=remote"));
    assert_eq!(plan("m,engine=remote,url=https://x/v1").unwrap()[0].slots, engine::remote::DEFAULT_SLOTS);
}
