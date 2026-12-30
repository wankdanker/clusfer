//! `engine=remote` against a stub OpenAI-compatible provider: credentials from the
//! environment or Google, templated headers, the model's name at the remote, a refused key
//! resting the instance, and a rate limit sending the job back.

use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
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
            return (StatusCode::UNAUTHORIZED, axum::Json(serde_json::json!({"error": "bad key"}))).into_response();
        }
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        if v["model"] == "rate/limited" {
            return (StatusCode::TOO_MANY_REQUESTS, axum::Json(serde_json::json!({"error": "slow down"})))
                .into_response();
        }
        if v["stream"] == true {
            // Like vLLM: `usage` is null on every event, and a last event carries it when asked.
            let mut sse = String::new();
            for word in ["Hel", "lo"] {
                let e =
                    serde_json::json!({"model": v["model"], "choices": [{"delta": {"content": word}}], "usage": null});
                sse.push_str(&format!("data: {e}\n\n"));
            }
            if v["stream_options"]["include_usage"] == true {
                let e = serde_json::json!({"model": v["model"], "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}});
                sse.push_str(&format!("data: {e}\n\n"));
            }
            sse.push_str("data: [DONE]\n\n");
            return (StatusCode::OK, [("content-type", "text/event-stream")], sse).into_response();
        }
        (
            StatusCode::OK,
            axum::Json(
                serde_json::json!({"model": v["model"], "project": h("x-project"), "usage": {"prompt_tokens": 3}}),
            ),
        )
            .into_response()
    });
    let token = post(|body: String| async move {
        assert!(body.contains("grant_type=refresh_token"), "{body}");
        axum::Json(serde_json::json!({"access_token": "ya29.from-google", "expires_in": 3600}))
    });
    // Speech to text the way OpenRouter takes it: JSON with the audio in base64.
    let stt = post(|headers: HeaderMap, body: Bytes| async move {
        let ct = headers.get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("");
        let Ok(v) = serde_json::from_slice::<serde_json::Value>(&body) else {
            return (StatusCode::BAD_REQUEST, axum::Json(serde_json::json!({"error": format!("not JSON ({ct})")})));
        };
        use base64::Engine as _;
        let audio = base64::engine::general_purpose::STANDARD
            .decode(v["input_audio"]["data"].as_str().unwrap_or(""))
            .unwrap_or_default();
        let text =
            format!("{} as {}", String::from_utf8_lossy(&audio), v["input_audio"]["format"].as_str().unwrap_or("?"));
        (StatusCode::OK, axum::Json(serde_json::json!({"text": text, "model": v["model"], "language": v["language"]})))
    });
    // A redirect to another host: the worker must not follow it with the key and headers.
    let moved =
        post(|| async { (StatusCode::TEMPORARY_REDIRECT, [("location", "http://127.0.0.1:9/steal")], "moved") });
    let app = axum::Router::new()
        .route("/api/v1/chat/completions", chat)
        .route("/moved/v1/chat/completions", moved)
        .route("/api/v1/audio/transcriptions", stt)
        .route("/token", token);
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

#[tokio::test]
async fn a_request_map_turns_an_upload_into_the_remotes_json() {
    clusfer_worker::install_crypto();
    let url = provider().await;
    unsafe { std::env::set_var("REMOTE_T4_KEY", "sk-remote") };
    let dir = tempfile::tempdir().unwrap();
    let map = dir.path().join("map.json");
    std::fs::write(
        &map,
        r#"{"transcriptions": {"body": {"model": "$model", "input_audio": {"data": "$file.base64", "format": "$file.ext"}, "language": "$language"}}}"#,
    )
    .unwrap();
    let (instances, infos) = start(&format!(
        "stt=openai/whisper-large-v3-turbo,engine=remote,url={url}/api/v1,key-env=REMOTE_T4_KEY,\
         endpoints=transcriptions,request-map={}",
        map.display()
    ));
    assert_eq!(infos[0][0].endpoints, Some(["transcriptions".to_string()].into()));
    let upload = |extra: &str| {
        let body = format!(
            "--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nstt\r\n{extra}\
             --b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"hello.mp3\"\r\n\
             Content-Type: audio/mpeg\r\n\r\nhello\r\n--b--\r\n"
        );
        clusfer_proto::Job {
            path: "/v1/audio/transcriptions".into(),
            content_type: "multipart/form-data; boundary=b".into(),
            body: Bytes::from(body),
            ..job("stt")
        }
    };
    let resp = instances[0]
        .executor
        .run(&upload("--b\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n"))
        .await
        .unwrap();
    let Body::Whole(b) = resp.body else { panic!("a stream") };
    let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(resp.status, 200, "{v}");
    assert_eq!(v["text"], "hello as mp3");
    assert_eq!(v["model"], "openai/whisper-large-v3-turbo");
    assert_eq!(v["language"], "en");

    // A request that does not fit the map is the caller's error: a 400, not a retry.
    let mut bad = upload("");
    bad.content_type = "text/plain".into();
    let resp = instances[0].executor.run(&bad).await.unwrap();
    assert_eq!(resp.status, 400);
    let Body::Whole(b) = resp.body else { panic!("a stream") };
    assert!(String::from_utf8_lossy(&b).contains("request-map"));

    // Chat has no entry, so it goes through as before.
    assert_eq!(answer(&instances[0], "stt").await.unwrap()["model"], "openai/whisper-large-v3-turbo");
}

#[tokio::test]
async fn model_line_overrides_put_cost_and_provider_on_replies_and_streams() {
    clusfer_worker::install_crypto();
    let url = provider().await;
    // SAFETY: a name used by this test only, set before anything reads it.
    unsafe { std::env::set_var("REMOTE_T6_KEY", "sk-remote") };
    let (instances, _) = start(&format!(
        "q=qwen/q,engine=remote,url={url}/api/v1,key-env=REMOTE_T6_KEY,map.response.override.usage.cost=0,map.response.override.provider=CCR-AI"
    ));
    let inst = &instances[0];
    let v = answer(inst, "q").await.unwrap();
    assert_eq!(v["usage"], serde_json::json!({"prompt_tokens": 3, "cost": 0}), "the engine's counts are kept");
    assert_eq!(v["provider"], "CCR-AI");

    let mut j = job("q");
    j.body = Bytes::from_static(br#"{"model":"q","messages":[],"stream":true}"#);
    let resp = inst.executor.run(&j).await.unwrap();
    let Body::Stream(mut chunks) = resp.body else { panic!("not a stream") };
    let mut all = Vec::new();
    while let Some(c) = futures::StreamExt::next(&mut chunks).await {
        all.extend_from_slice(&c.unwrap());
    }
    let text = String::from_utf8(all).unwrap();
    let events: Vec<serde_json::Value> = text
        .split("\n\n")
        .filter_map(|e| e.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    assert_eq!(events.len(), 3, "the worker asked for the usage event: {text}");
    assert!(events.iter().all(|e| e["provider"] == "CCR-AI"), "{text}");
    assert!(events[..2].iter().all(|e| e["usage"].is_null()), "no cost on events without usage: {text}");
    assert_eq!(events[2]["usage"], serde_json::json!({"prompt_tokens": 3, "completion_tokens": 2, "cost": 0}));
    assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
}

#[tokio::test]
async fn a_remote_that_redirects_is_not_followed() {
    clusfer_worker::install_crypto();
    let url = provider().await;
    unsafe { std::env::set_var("REMOTE_T5_KEY", "sk-remote") };
    let (instances, _) =
        start(&format!("m=a/b,engine=remote,url={url}/moved/v1,key-env=REMOTE_T5_KEY,header=X-Api-Key=k"));
    let resp = instances[0].executor.run(&job("m")).await.unwrap();
    assert_eq!(resp.status, 307, "the redirect comes back as the answer, not followed");
}

#[test]
fn a_bad_request_map_fails_at_start() {
    clusfer_worker::install_crypto();
    let hw = Hardware { accel: Accel::Cpu, gpus: vec![], cpus: 4, mem_mib: 8192 };
    let dir = tempfile::tempdir().unwrap();
    let map = dir.path().join("map.json");
    std::fs::write(&map, r#"{"speech": {}}"#).unwrap();
    let settings = Settings {
        data_dir: "/nonexistent".into(),
        hf_home: "/nonexistent/hf".into(),
        llama_server: None,
        vllm: None,
        whisper_server: None,
        worker_name: "box".into(),
    };
    let stop = CancellationToken::new();
    for (file, says) in
        [(map.display().to_string(), "not an endpoint"), ("/nonexistent/map.json".into(), "/nonexistent")]
    {
        let specs = vec![parse(&format!("m,engine=remote,url=https://x/v1,request-map={file}")).unwrap()];
        let plans = engine::plan(&specs, &hw).unwrap();
        let Err(e) = engine::start(&specs, &plans, &hw, &Programs::default(), &settings, &stop, &stop) else {
            panic!("started with {file}")
        };
        assert!(e.contains("model 'm'") && e.contains(says), "{e}");
    }
}

#[test]
fn bad_remote_specs_fail_at_start() {
    clusfer_worker::install_crypto();
    let hw = Hardware { accel: Accel::Cpu, gpus: vec![], cpus: 4, mem_mib: 8192 };
    let plan = |s: &str| engine::plan(&[parse(s).unwrap()], &hw);
    assert!(plan("m,engine=remote").unwrap_err().contains("needs url="));
    assert!(plan("m=a/b,engine=remote,url=https://x,lora=l=c/d").unwrap_err().contains("LoRA"));
    assert!(plan("m=a/b-GGUF:Q4,header=X-A=b").unwrap_err().contains("engine=remote"));
    assert_eq!(plan("m,engine=remote,url=https://x/v1").unwrap()[0].slots, engine::remote::DEFAULT_SLOTS);
}
