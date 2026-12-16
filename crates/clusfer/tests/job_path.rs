//! The whole job path against a real `nats-server`: gateway → JetStream → worker → stub engine → reply.
//!
//! Skipped when `nats-server` is not on PATH, unless `CLUSFER_REQUIRE_NATS=1` (CI sets it).

use async_nats::jetstream;
use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use clusfer_gateway::{Auth, Config, Gateway};
use clusfer_worker::announce::{Announcer, InstanceInfo, RegistrySettings};
use clusfer_worker::{HttpEngine, Instance, PullOptions, health, pull};
use futures::StreamExt;
use lictor_store_nats::testing::NatsServer;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

const KEY: &str = "test-key";

fn nats() -> Option<NatsServer> {
    let server = NatsServer::start();
    if server.is_none() {
        assert!(
            std::env::var("CLUSFER_REQUIRE_NATS").is_err(),
            "nats-server is required (CLUSFER_REQUIRE_NATS is set)"
        );
        eprintln!("skipping: nats-server not on PATH");
    }
    server
}

/// How the stub engine answers.
#[derive(Clone, Copy)]
enum Mode {
    Ok,
    Fail,
    Sleep(Duration),
}

struct Stub {
    url: String,
    hits: Arc<AtomicUsize>,
}

async fn stub(mode: Mode, name: &'static str) -> Stub {
    #[derive(Clone)]
    struct S {
        mode: Mode,
        name: &'static str,
        hits: Arc<AtomicUsize>,
    }
    async fn chat(State(s): State<S>, body: axum::body::Bytes) -> (StatusCode, axum::Json<Value>) {
        s.hits.fetch_add(1, Ordering::SeqCst);
        let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        match s.mode {
            Mode::Fail => {
                return (StatusCode::INTERNAL_SERVER_ERROR, axum::Json(json!({"error": {"message": "boom"}})));
            }
            Mode::Sleep(d) => tokio::time::sleep(d).await,
            Mode::Ok => {}
        }
        (
            StatusCode::OK,
            axum::Json(json!({
                "object": "chat.completion",
                "model": req["model"],
                "served_by": s.name,
                "echo": req["messages"][0]["content"],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
            })),
        )
    }
    let hits = Arc::new(AtomicUsize::new(0));
    let app = Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/health", get(|| async { "ok" }))
        .with_state(S { mode, name, hits: hits.clone() });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    Stub { url, hits }
}

struct Gw {
    url: String,
    #[allow(dead_code)]
    gw: Arc<Gateway>,
}

async fn gateway(nats_url: &str, tweak: impl FnOnce(&mut Config)) -> Gw {
    let client = async_nats::connect(nats_url).await.unwrap();
    let mut cfg = Config::new(format!("gw-{}", rand_id()), Auth::single(KEY));
    tweak(&mut cfg);
    let gw = Gateway::start(client, cfg).await.unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let router = gw.router();
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    Gw { url, gw }
}

fn rand_id() -> String {
    format!("{:x}", Instant::now().elapsed().as_nanos() ^ (std::process::id() as u128) << 32 ^ rand_u64() as u128)
}

fn rand_u64() -> u64 {
    use std::hash::{BuildHasher, RandomState};
    RandomState::new().hash_one(0u8)
}

fn opts(ack_wait: Duration) -> PullOptions {
    PullOptions {
        fetch_wait: Duration::from_millis(500),
        drain_timeout: Duration::from_secs(5),
        ack_wait,
        ..Default::default()
    }
}

async fn worker(
    nats_url: &str,
    model: &str,
    name: &str,
    stub: &Stub,
    slots: usize,
    ack_wait: Duration,
) -> CancellationToken {
    let client = async_nats::connect(nats_url).await.unwrap();
    let stop = CancellationToken::new();
    let inst = Instance {
        model: model.into(),
        worker: name.into(),
        slots,
        executor: Arc::new(HttpEngine::new(&stub.url)),
        healthy: health::always(),
    };
    let announcer = register(nats_url, model, name, slots, None).await;
    tokio::spawn(pull::run(client, inst, opts(ack_wait), stop.clone()));
    // The worker leaves the registry when it stops, as `clusfer worker` does.
    let s = stop.clone();
    tokio::spawn(async move {
        s.cancelled().await;
        announcer.shutdown().await;
    });
    stop
}

/// Register an instance of `model` in the registry, as a worker does. Its endpoints are
/// given (chat only), so nothing probes the stub engines. `health_url` adds a Lictor check.
async fn register(nats_url: &str, model: &str, name: &str, slots: usize, health_url: Option<String>) -> Arc<Announcer> {
    let client = async_nats::connect(nats_url).await.unwrap();
    let hw = clusfer_worker::hw::detect(Some(clusfer_worker::hw::Accel::Cpu));
    let node = format!("test-{}", rand_id());
    let announcer = Announcer::start(client, &RegistrySettings::default(), node, &hw).await.unwrap();
    let info = InstanceInfo {
        model: model.into(),
        n: 0,
        engine: "external".into(),
        engine_version: None,
        source: None,
        accel: hw.accel,
        gpus: vec![],
        mem: None,
        slots,
        context_length: Some(4096),
        endpoints: Some(["chat".to_string()].into()),
        features: Some(Default::default()),
        base_url: "http://127.0.0.1:9".into(),
        health_url,
        worker: name.into(),
    };
    announcer.announce(info, health::always()).await.unwrap();
    announcer
}

/// Wait until the gateway's registry catalog lists `model` (it loads in the background
/// when the gateway starts before any worker).
async fn wait_for_model(gw: &Gw, model: &str) {
    for _ in 0..200 {
        if gw.gw.model_summaries().contains_key(model) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("the gateway never saw model {model}");
}

async fn models(gw: &Gw) -> Value {
    reqwest::Client::new()
        .get(format!("{}/v1/models", gw.url))
        .bearer_auth(KEY)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap()
}

/// Wait until the model's consumer exists, so the gateway knows the model.
async fn wait_for_consumer(nats_url: &str, model: &str) {
    let js = jetstream::new(async_nats::connect(nats_url).await.unwrap());
    for _ in 0..100 {
        if let Ok(s) = js.get_stream(clusfer_proto::STREAM).await
            && s.consumer_info(clusfer_proto::consumer_name(model)).await.is_ok()
        {
            // Give the pull loop a moment to issue its first fetch.
            tokio::time::sleep(Duration::from_millis(200)).await;
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("consumer for {model} never appeared");
}

async fn chat(gw: &Gw, model: &str, key: Option<&str>) -> (u16, reqwest::header::HeaderMap, Value) {
    let mut req = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", gw.url))
        .json(&json!({"model": model, "messages": [{"role": "user", "content": "hello"}]}));
    if let Some(k) = key {
        req = req.bearer_auth(k);
    }
    let resp = req.send().await.unwrap();
    let status = resp.status().as_u16();
    let headers = resp.headers().clone();
    let body = resp.json::<Value>().await.unwrap_or(Value::Null);
    (status, headers, body)
}

fn setup() {
    clusfer_worker::install_crypto();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn request_round_trip_and_metering() {
    setup();
    let Some(server) = nats() else { return };
    let engine = stub(Mode::Ok, "a").await;
    let _w = worker(&server.url(), "tiny", "host-a/tiny/0", &engine, 4, Duration::from_secs(30)).await;
    wait_for_consumer(&server.url(), "tiny").await;
    let gw = gateway(&server.url(), |_| {}).await;
    wait_for_model(&gw, "tiny").await;

    let (status, headers, body) = chat(&gw, "tiny", Some(KEY)).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["echo"], "hello");
    assert_eq!(body["model"], "tiny");
    assert_eq!(headers["x-clusfer-worker"], "host-a/tiny/0");
    assert!(headers.contains_key("x-clusfer-job-id"));

    let models = models(&gw).await;
    assert_eq!(models["data"][0]["id"], "tiny", "{models}");

    let metrics = reqwest::get(format!("{}/metrics", gw.url)).await.unwrap().text().await.unwrap();
    assert!(metrics.contains(r#"clusfer_tokens_total{key="default",model="tiny",kind="prompt"} 11"#), "{metrics}");
    assert!(metrics.contains(r#"clusfer_requests_total{key="default",model="tiny",status="200"} 1"#), "{metrics}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rejects_bad_keys_unknown_models_and_streaming() {
    setup();
    let Some(server) = nats() else { return };
    let gw = gateway(&server.url(), |_| {}).await;
    assert_eq!(chat(&gw, "tiny", None).await.0, 401);
    assert_eq!(chat(&gw, "tiny", Some("wrong")).await.0, 401);
    let (status, _, body) = chat(&gw, "nobody-serves-this", Some(KEY)).await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", gw.url))
        .bearer_auth(KEY)
        .json(&json!({"model": "tiny", "stream": true, "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 400);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_5xx_is_retried_on_another_worker() {
    setup();
    let Some(server) = nats() else { return };
    let bad = stub(Mode::Fail, "bad").await;
    let good = stub(Mode::Ok, "good").await;
    // The bad worker starts first and is the only one at first, so it takes the job.
    let _b = worker(&server.url(), "m", "bad/m/0", &bad, 1, Duration::from_secs(30)).await;
    wait_for_consumer(&server.url(), "m").await;
    let gw = gateway(&server.url(), |_| {}).await;
    wait_for_model(&gw, "m").await;
    let request = tokio::spawn({
        let url = gw.url.clone();
        async move { chat(&Gw { url, gw: gw.gw.clone() }, "m", Some(KEY)).await }
    });
    // Once the bad engine has failed it, a good worker joins.
    for _ in 0..100 {
        if bad.hits.load(Ordering::SeqCst) > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let _g = worker(&server.url(), "m", "good/m/0", &good, 1, Duration::from_secs(30)).await;
    let (status, headers, body) = request.await.unwrap();
    assert_eq!(status, 200, "{body}");
    assert!(bad.hits.load(Ordering::SeqCst) >= 1);
    assert_eq!(good.hits.load(Ordering::SeqCst), 1);
    assert_eq!(body["served_by"], "good");
    assert_eq!(headers["x-clusfer-worker"], "good/m/0");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn three_failures_give_502() {
    setup();
    let Some(server) = nats() else { return };
    let bad = stub(Mode::Fail, "bad").await;
    let _b = worker(&server.url(), "m", "bad/m/0", &bad, 1, Duration::from_secs(30)).await;
    wait_for_consumer(&server.url(), "m").await;
    let gw = gateway(&server.url(), |_| {}).await;
    wait_for_model(&gw, "m").await;
    let (status, _, body) = chat(&gw, "m", Some(KEY)).await;
    assert_eq!(status, 502, "{body}");
    assert_eq!(bad.hits.load(Ordering::SeqCst), 3);
    assert!(body["error"]["message"].as_str().unwrap().contains("after 3 attempts"), "{body}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_slow_engine_past_the_deadline_gives_504() {
    setup();
    let Some(server) = nats() else { return };
    let slow = stub(Mode::Sleep(Duration::from_secs(5)), "slow").await;
    let _w = worker(&server.url(), "m", "slow/m/0", &slow, 1, Duration::from_secs(30)).await;
    wait_for_consumer(&server.url(), "m").await;
    let gw = gateway(&server.url(), |c| c.request_timeout = Duration::from_secs(1)).await;
    wait_for_model(&gw, "m").await;
    let started = Instant::now();
    let (status, _, body) = chat(&gw, "m", Some(KEY)).await;
    assert_eq!(status, 504, "{body}");
    assert!(started.elapsed() < Duration::from_secs(4), "took {:?}", started.elapsed());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_job_held_by_a_dead_worker_is_redelivered_and_answered_once() {
    setup();
    let Some(server) = nats() else { return };
    let url = server.url();
    let js = jetstream::new(async_nats::connect(&url).await.unwrap());
    // Create the consumer with a short ack wait, as if a worker had.
    let consumer = pull::consumer(&js, "m", 1, Duration::from_secs(2)).await.unwrap();
    let _dead = register(&url, "m", "dead/m/0", 1, None).await;
    let gw = gateway(&url, |_| {}).await;
    wait_for_model(&gw, "m").await;
    let request = tokio::spawn({
        let gw = Gw { url: gw.url.clone(), gw: gw.gw.clone() };
        async move { chat(&gw, "m", Some(KEY)).await }
    });

    // A "worker" takes the job and dies without answering or acking.
    let mut batch = consumer.fetch().max_messages(1).expires(Duration::from_secs(5)).messages().await.unwrap();
    let taken = batch.next().await.expect("a job").unwrap();
    assert!(taken.headers.as_ref().unwrap().get(clusfer_proto::header::JOB_ID).is_some());
    drop(taken);
    drop(batch);

    // A live worker joins; after the ack wait the job comes back to it.
    let engine = stub(Mode::Ok, "live").await;
    let _w = worker(&url, "m", "live/m/0", &engine, 1, Duration::from_secs(2)).await;
    let (status, _, body) = request.await.unwrap();
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["served_by"], "live");
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert_eq!(engine.hits.load(Ordering::SeqCst), 1, "the job ran more than once");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_backed_up_queue_answers_429() {
    setup();
    let Some(server) = nats() else { return };
    let url = server.url();
    let js = jetstream::new(async_nats::connect(&url).await.unwrap());
    // The model is known (registered, with a consumer) but no worker is pulling.
    pull::consumer(&js, "m", 1, Duration::from_secs(30)).await.unwrap();
    let _idle = register(&url, "m", "idle/m/0", 1, None).await;
    let gw = gateway(&url, |c| {
        c.max_queue_age = Duration::from_millis(500);
        c.request_timeout = Duration::from_secs(5);
    })
    .await;
    wait_for_model(&gw, "m").await;
    let waiting = tokio::spawn({
        let gw = Gw { url: gw.url.clone(), gw: gw.gw.clone() };
        async move { chat(&gw, "m", Some(KEY)).await }
    });
    tokio::time::sleep(Duration::from_millis(1600)).await;
    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", gw.url))
        .bearer_auth(KEY)
        .json(&json!({"model": "m", "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 429);
    assert_eq!(resp.headers()["retry-after"], "30");
    assert_eq!(waiting.await.unwrap().0, 504);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn work_spreads_across_workers() {
    setup();
    let Some(server) = nats() else { return };
    let url = server.url();
    let a = stub(Mode::Sleep(Duration::from_millis(300)), "a").await;
    let b = stub(Mode::Sleep(Duration::from_millis(300)), "b").await;
    let _wa = worker(&url, "m", "a/m/0", &a, 2, Duration::from_secs(30)).await;
    let _wb = worker(&url, "m", "b/m/0", &b, 2, Duration::from_secs(30)).await;
    wait_for_consumer(&url, "m").await;
    let gw = Arc::new(gateway(&url, |_| {}).await);
    wait_for_model(&gw, "m").await;
    let mut reqs = Vec::new();
    for _ in 0..8 {
        let gw = gw.clone();
        reqs.push(tokio::spawn(async move { chat(&gw, "m", Some(KEY)).await.0 }));
    }
    for r in reqs {
        assert_eq!(r.await.unwrap(), 200);
    }
    let (ha, hb) = (a.hits.load(Ordering::SeqCst), b.hits.load(Ordering::SeqCst));
    assert_eq!(ha + hb, 8);
    assert!(ha > 0 && hb > 0, "a={ha} b={hb}: one worker did everything");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn models_come_from_the_registry() {
    setup();
    let Some(server) = nats() else { return };
    let url = server.url();
    // The gateway starts first: no worker has created the registry yet.
    let gw = gateway(&url, |c| c.request_timeout = Duration::from_secs(1)).await;
    assert_eq!(models(&gw).await["data"], json!([]));

    let engine = stub(Mode::Ok, "a").await;
    let a = worker(&url, "tiny", "a/tiny/0", &engine, 4, Duration::from_secs(30)).await;
    let _b = worker(&url, "tiny", "b/tiny/0", &engine, 2, Duration::from_secs(30)).await;
    wait_for_model(&gw, "tiny").await;
    let mut listed = Value::Null;
    for _ in 0..100 {
        listed = models(&gw).await;
        if listed["data"][0]["clusfer"]["healthy"] == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let m = &listed["data"][0];
    assert_eq!(m["id"], "tiny", "{listed}");
    assert_eq!(m["object"], "model");
    assert_eq!(m["clusfer"]["slots"], 6, "{listed}");
    assert_eq!(m["max_model_len"], 4096);
    assert_eq!(m["capabilities"]["endpoints"], json!(["chat"]));
    let one: Value = reqwest::Client::new()
        .get(format!("{}/v1/models/tiny", gw.url))
        .bearer_auth(KEY)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(one["id"], "tiny");

    // An endpoint no instance answers is refused at once.
    let resp = reqwest::Client::new()
        .post(format!("{}/v1/embeddings", gw.url))
        .bearer_auth(KEY)
        .json(&json!({"model": "tiny", "input": "hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 400);
    let body: Value = resp.json().await.unwrap();
    assert!(body["error"]["message"].as_str().unwrap().contains("does not support /v1/embeddings"), "{body}");

    // A model whose only instance fails its health check is not listed, but still queues.
    let _sick = register(&url, "sick", "c/sick/0", 1, Some("http://127.0.0.1:9/health".into())).await;
    wait_for_model(&gw, "sick").await;
    let ids: Vec<Value> = models(&gw).await["data"].as_array().unwrap().iter().map(|m| m["id"].clone()).collect();
    assert_eq!(ids, vec![json!("tiny")]);
    assert_eq!(chat(&gw, "sick", Some(KEY)).await.0, 504, "queued, then timed out");

    // A worker that stops leaves the registry: its slots go away at once.
    a.cancel();
    for _ in 0..100 {
        if models(&gw).await["data"][0]["clusfer"]["slots"] == 2 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("worker a never left: {}", models(&gw).await);
}
