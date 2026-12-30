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
    /// Streams a chunk every 100 ms and never finishes.
    Endless,
}

struct Stub {
    url: String,
    hits: Arc<AtomicUsize>,
    /// Streams the client (the worker) closed before they finished.
    hung_up: Arc<AtomicUsize>,
}

/// Counts a stream dropped before its end.
struct HangUp(Arc<AtomicUsize>, bool);

impl Drop for HangUp {
    fn drop(&mut self) {
        if !self.1 {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
}

/// An OpenAI-style event stream: three words 300 ms apart, a usage chunk and `[DONE]`;
/// with `endless`, a word every 100 ms forever.
fn sse(name: &'static str, endless: bool, hung_up: Arc<AtomicUsize>) -> axum::response::Response {
    let words = ["one", "two", "three"];
    let body = futures::stream::unfold((0usize, HangUp(hung_up, false)), move |(i, mut guard)| async move {
        let event = if endless {
            tokio::time::sleep(Duration::from_millis(100)).await;
            json!({"choices": [{"delta": {"content": "more"}}]}).to_string()
        } else if i < words.len() {
            if i > 0 {
                tokio::time::sleep(Duration::from_millis(300)).await;
            }
            json!({"choices": [{"delta": {"content": words[i]}}], "served_by": name}).to_string()
        } else if i == words.len() {
            json!({"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 3}}).to_string()
        } else if i == words.len() + 1 {
            guard.1 = true;
            "[DONE]".to_string()
        } else {
            return None;
        };
        Some((Ok::<_, std::convert::Infallible>(format!("data: {event}\n\n")), (i + 1, guard)))
    });
    axum::response::Response::builder()
        .header("content-type", "text/event-stream")
        .body(axum::body::Body::from_stream(body))
        .unwrap()
}

async fn stub(mode: Mode, name: &'static str) -> Stub {
    use axum::response::IntoResponse;
    #[derive(Clone)]
    struct S {
        mode: Mode,
        name: &'static str,
        hits: Arc<AtomicUsize>,
        hung_up: Arc<AtomicUsize>,
    }
    async fn chat(State(s): State<S>, body: axum::body::Bytes) -> axum::response::Response {
        s.hits.fetch_add(1, Ordering::SeqCst);
        let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        match s.mode {
            Mode::Fail => {
                return (StatusCode::INTERNAL_SERVER_ERROR, axum::Json(json!({"error": {"message": "boom"}})))
                    .into_response();
            }
            Mode::Sleep(d) => tokio::time::sleep(d).await,
            Mode::Endless => return sse(s.name, true, s.hung_up.clone()),
            Mode::Ok => {}
        }
        if req["stream"] == true {
            return sse(s.name, false, s.hung_up.clone());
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
            .into_response()
    }
    // vidx's VideoJev server: the answer names the clip this server encoded and caches.
    async fn systemone(State(s): State<S>, body: axum::body::Bytes) -> axum::response::Response {
        s.hits.fetch_add(1, Ordering::SeqCst);
        if let Mode::Sleep(d) = s.mode {
            tokio::time::sleep(d).await;
        }
        let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        let clip = match req["video"]["clip"].as_str() {
            Some(c) if !c.starts_with(s.name) => {
                return (StatusCode::BAD_REQUEST, axum::Json(json!({"error": "unknown clip"}))).into_response();
            }
            Some(c) => c.to_string(),
            None => format!("{}-{}", s.name, s.hits.load(Ordering::SeqCst)),
        };
        axum::Json(json!({"model": req["model"], "clip": clip, "served_by": s.name,
            "answers": {"q": {"type": "noul", "noul": 0.9}}}))
        .into_response()
    }
    // A speech-to-text server: says what upload arrived, unchanged.
    async fn transcribe(headers: axum::http::HeaderMap, body: axum::body::Bytes) -> axum::response::Response {
        let ct = headers.get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
        axum::Json(json!({"text": format!("{} bytes", body.len()), "content_type": ct,
            "has_audio": body.windows(4).any(|w| w == b"RIFF")}))
        .into_response()
    }
    let hits = Arc::new(AtomicUsize::new(0));
    let hung_up = Arc::new(AtomicUsize::new(0));
    let app = Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/v1/systemone", post(systemone))
        .route("/v1/audio/transcriptions", post(transcribe))
        .route("/health", get(|| async { "ok" }))
        .with_state(S { mode, name, hits: hits.clone(), hung_up: hung_up.clone() });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    Stub { url, hits, hung_up }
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
        idle_sweep: Duration::from_millis(500),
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
        models: vec![model.into()],
        worker: name.into(),
        slots,
        executor: Arc::new(HttpEngine::new(&stub.url)),
        healthy: health::always(),
        gate: None,
        budget: None,
        handoff_to: None,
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
    register_tier(nats_url, model, name, slots, health_url, None).await
}

async fn register_tier(
    nats_url: &str,
    model: &str,
    name: &str,
    slots: usize,
    health_url: Option<String>,
    tier: Option<&str>,
) -> Arc<Announcer> {
    let client = async_nats::connect(nats_url).await.unwrap();
    let hw = clusfer_worker::hw::detect(Some(clusfer_worker::hw::Accel::Cpu));
    let node = format!("test-{}", rand_id());
    let announcer = Announcer::start(client, &RegistrySettings::default(), node, &hw).await.unwrap();
    let info = InstanceInfo {
        model: model.into(),
        base: None,
        n: 0,
        engine: "external".into(),
        engine_version: None,
        source: None,
        accel: hw.accel,
        gpus: vec![],
        mem: None,
        slots,
        context_length: Some(4096),
        // "jev" stands for a decision model: System One only, no text generation.
        endpoints: Some(match model {
            "jev" => ["systemone".to_string()].into(),
            "stt" => ["transcriptions".to_string(), "translations".to_string()].into(),
            _ => ["chat".to_string()].into(),
        }),
        features: Some(Default::default()),
        base_url: "http://127.0.0.1:9".into(),
        health_url,
        worker: name.into(),
        upstream: None,
        tier: tier.map(str::to_string),
        self_health: false,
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
    if let Ok(dir) = std::env::var("CLUSFER_SPEC_SAMPLES") {
        std::fs::write(format!("{dir}/models.json"), models.to_string()).unwrap();
    }

    let metrics = reqwest::get(format!("{}/metrics", gw.url)).await.unwrap().text().await.unwrap();
    assert!(metrics.contains(r#"clusfer_tokens_total{key="default",model="tiny",kind="prompt"} 11"#), "{metrics}");
    assert!(metrics.contains(r#"clusfer_requests_total{key="default",model="tiny",status="200"} 1"#), "{metrics}");
    for line in [
        r#"clusfer_request_duration_seconds_count{model="tiny"} 1"#,
        r#"clusfer_requests_in_flight{model="tiny"} 0"#,
        r#"clusfer_model_healthy_instances{model="tiny"} 1"#,
        r#"clusfer_model_slots{model="tiny"} 4"#,
        r#"clusfer_queue_waiting{model="tiny"} 0"#,
    ] {
        assert!(metrics.contains(line), "missing {line}\n{metrics}");
    }
    // The worker's own registry (the workers in these tests share the process's).
    let own = clusfer_worker::metrics::global().render();
    assert!(own.contains(r#"clusfer_worker_jobs_total{instance="host-a/tiny/0",model="tiny",result="2xx"}"#), "{own}");
    assert!(own.contains(r#"clusfer_worker_engine_healthy{instance="host-a/tiny/0"} 1"#), "{own}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_model_name_with_a_slash_is_served_as_it_is() {
    setup();
    let Some(server) = nats() else { return };
    let name = "acme/tiny-1.5";
    let engine = stub(Mode::Ok, "a").await;
    let _w = worker(&server.url(), name, "host-a/acme/tiny-1.5/0", &engine, 2, Duration::from_secs(30)).await;
    wait_for_consumer(&server.url(), name).await;
    let gw = gateway(&server.url(), |_| {}).await;
    wait_for_model(&gw, name).await;

    let (status, _, body) = chat(&gw, name, Some(KEY)).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["model"], name);

    let one = reqwest::Client::new().get(format!("{}/v1/models/{name}", gw.url)).bearer_auth(KEY).send().await.unwrap();
    assert_eq!(one.status(), 200);
    let one: Value = one.json().await.unwrap();
    assert_eq!(one["id"], name, "{one}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_overflow_tier_waits_until_the_queue_ages_or_no_primary_is_left() {
    use clusfer_worker::overflow::Overflow;
    setup();
    let Some(server) = nats() else { return };
    let url = server.url();
    // Owned hardware that is registered and healthy but busy: it takes nothing here.
    let primary = register(&url, "ovf", "gpu/ovf/0", 4, None).await;
    // A paid API in the overflow tier.
    let paid = stub(Mode::Ok, "paid").await;
    let announcer = register_tier(&url, "ovf", "api/ovf/0", 16, None, Some("overflow")).await;
    let primaries = Overflow::primaries_from(announcer.catalog().clone(), RegistrySettings::default().namespace);
    let after = Duration::from_millis(1500);
    let inst = Instance {
        models: vec!["ovf".into()],
        worker: "api/ovf/0".into(),
        slots: 16,
        executor: Arc::new(HttpEngine::new(&paid.url)),
        healthy: health::always(),
        gate: Some(Arc::new(Overflow::new(after, primaries.clone()))),
        budget: None,
        handoff_to: None,
    };
    let stop = CancellationToken::new();
    tokio::spawn(pull::run(
        async_nats::connect(&url).await.unwrap(),
        inst,
        opts(Duration::from_secs(30)),
        stop.clone(),
    ));
    wait_for_consumer(&url, "ovf").await;
    let gw = gateway(&url, |_| {}).await;
    wait_for_model(&gw, "ovf").await;
    let until = |want: bool| {
        let p = primaries.clone();
        async move {
            for _ in 0..200 {
                if p("ovf") == want {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            panic!("the overflow worker never saw a primary: {want}");
        }
    };
    until(true).await;

    let t = Instant::now();
    let (status, headers, body) = chat(&gw, "ovf", Some(KEY)).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(headers["x-clusfer-worker"], "api/ovf/0");
    assert!(t.elapsed() >= after, "taken after {:?}, before the job was {after:?} old", t.elapsed());

    // With the hardware gone, the paid API takes jobs at once.
    primary.shutdown().await;
    until(false).await;
    let t = Instant::now();
    let (status, headers, _) = chat(&gw, "ovf", Some(KEY)).await;
    assert_eq!((status, &headers["x-clusfer-worker"]), (200, &"api/ovf/0".parse().unwrap()));
    assert!(t.elapsed() < after, "took {:?}", t.elapsed());
    stop.cancel();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn jobs_that_do_not_fit_the_token_budget_go_to_the_overflow_tier() {
    use clusfer_worker::budget::{Budget, estimate};
    use clusfer_worker::overflow::Overflow;
    setup();
    let Some(server) = nats() else { return };
    let url = server.url();
    let ns = RegistrySettings::default().namespace;
    // Owned hardware with a 100-token budget (estimated from body sizes), no reserve.
    let after = Duration::from_millis(1500);
    let budget = Arc::new(Budget::new(100, 0, after, None));
    let own = stub(Mode::Ok, "own").await;
    let own_reg = register(&url, "kvm", "ccr/kvm/0", 4, None).await;
    let stop = CancellationToken::new();
    let own_stop = stop.child_token();
    let own_loop = tokio::spawn(pull::run(
        async_nats::connect(&url).await.unwrap(),
        Instance {
            models: vec!["kvm".into()],
            worker: "ccr/kvm/0".into(),
            slots: 4,
            executor: Arc::new(HttpEngine::new(&own.url)),
            healthy: health::always(),
            gate: None,
            budget: Some(budget.clone()),
            handoff_to: Some(Overflow::instances_from(own_reg.catalog().clone(), ns.clone())),
        },
        opts(Duration::from_secs(30)),
        own_stop.clone(),
    ));
    // A paid API in the overflow tier, whose own gate stays shut: the hardware is healthy.
    let paid = stub(Mode::Ok, "paid").await;
    let paid_reg = register_tier(&url, "kvm", "api/kvm/0", 16, None, Some("overflow")).await;
    let primaries = Overflow::primaries_from(paid_reg.catalog().clone(), ns.clone());
    tokio::spawn(pull::run(
        async_nats::connect(&url).await.unwrap(),
        Instance {
            models: vec!["kvm".into()],
            worker: "api/kvm/0".into(),
            slots: 16,
            executor: Arc::new(HttpEngine::new(&paid.url)),
            healthy: health::always(),
            gate: Some(Arc::new(Overflow::new(Duration::from_secs(600), primaries))),
            budget: None,
            handoff_to: None,
        },
        opts(Duration::from_secs(30)),
        stop.clone(),
    ));
    wait_for_consumer(&url, "kvm").await;
    let gw = gateway(&url, |_| {}).await;
    wait_for_model(&gw, "kvm").await;
    let overflow_seen = Overflow::instances_from(own_reg.catalog().clone(), ns);
    for _ in 0..200 {
        if overflow_seen("kvm") {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let ask = |content: String| {
        let gw = gw.url.clone();
        async move {
            let resp = reqwest::Client::new()
                .post(format!("{gw}/v1/chat/completions"))
                .bearer_auth(KEY)
                .json(&json!({"model": "kvm", "messages": [{"role": "user", "content": content}]}))
                .send()
                .await
                .unwrap();
            let status = resp.status().as_u16();
            let worker = resp.headers()["x-clusfer-worker"].to_str().unwrap().to_string();
            (status, worker)
        }
    };

    // Fits: the hardware runs it.
    assert_eq!(ask("hi".into()).await, (200, "ccr/kvm/0".into()));
    // More than the whole budget: handed off at once, though the paid API's own gate is shut.
    let t = Instant::now();
    assert!(estimate("x".repeat(400).as_bytes()) > 100);
    assert_eq!(ask("x".repeat(400)).await, (200, "api/kvm/0".into()));
    assert!(t.elapsed() < after, "handed off in {:?}", t.elapsed());
    // Fits, but the running jobs leave no room: it waits, then goes to the paid API. (Affinity
    // pins this conversation to the hardware, which served it first: pinned jobs move too.)
    let busy = budget.take(95).await;
    let t = Instant::now();
    assert_eq!(ask("hi".into()).await, (200, "api/kvm/0".into()));
    assert!(t.elapsed() >= after - Duration::from_millis(200), "handed off after {:?}", t.elapsed());
    // Room again before handoff-after: the hardware runs it.
    let (b, freed) = (
        budget.clone(),
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(400)).await;
            drop(busy);
        }),
    );
    // (A new conversation: the last one is now pinned to the paid API, which served it.)
    let t = Instant::now();
    assert_eq!(ask("hey".into()).await, (200, "ccr/kvm/0".into()));
    assert!(t.elapsed() < after, "{:?}", t.elapsed());
    freed.await.unwrap();
    assert_eq!(b.available(), 100, "tokens come back when jobs finish");
    // The hardware's worker stops while a job waits for room: the job goes to the paid API at
    // once, not after handoff-after, and the worker's drain does not wait for it.
    let _busy = budget.take(100).await;
    let t = Instant::now();
    let waiting = tokio::spawn(ask("a new one".into()));
    tokio::time::sleep(Duration::from_millis(300)).await;
    own_stop.cancel();
    assert_eq!(waiting.await.unwrap(), (200, "api/kvm/0".into()));
    assert!(t.elapsed() < after, "handed off in {:?}", t.elapsed());
    tokio::time::timeout(after, own_loop).await.expect("drained at once").unwrap().unwrap();
    stop.cancel();
}

/// Call the deployments API with `key`.
async fn deploy_api(gw: &Gw, method: reqwest::Method, path: &str, key: &str, body: Option<Value>) -> (u16, Value) {
    let mut req = reqwest::Client::new().request(method, format!("{}/v1/clusfer/{path}", gw.url)).bearer_auth(key);
    if let Some(b) = body {
        req = req.json(&b);
    }
    let resp = req.send().await.unwrap();
    let status = resp.status().as_u16();
    (status, resp.json().await.unwrap_or(Value::Null))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deployment_to_a_label_runs_on_the_managed_worker_with_it() {
    use clusfer_gateway::hash_key;
    use clusfer_worker::engine::{Kind, Settings};
    use clusfer_worker::managed::{self, Policy};
    setup();
    let Some(server) = nats() else { return };
    let url = server.url();
    let engine = stub(Mode::Ok, "deployed").await;
    // An inference key, and a deploy key.
    let keys = format!("app = {}\nops = {} deploy\n", hash_key(KEY), hash_key("ops-key"));
    let gw = gateway(&url, |c| c.auth = Auth::from_keys_file(&keys).unwrap()).await;

    // A managed worker labelled cuda96gb, started with no models.
    let client = async_nats::connect(&url).await.unwrap();
    let hw = clusfer_worker::hw::detect(Some(clusfer_worker::hw::Accel::Cpu));
    let node: std::collections::BTreeMap<String, String> = [
        ("worker_name".to_string(), "box-1".to_string()),
        ("labels".to_string(), "cuda96gb".to_string()),
        ("managed".to_string(), "on".to_string()),
    ]
    .into();
    let announcer =
        Announcer::start_with(client.clone(), &RegistrySettings::default(), format!("test-{}", rand_id()), &hw, node)
            .await
            .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let ctx = Arc::new(managed::Context {
        client,
        announcer: announcer.clone(),
        hw: hw.clone(),
        settings: Settings {
            data_dir: dir.path().into(),
            hf_home: dir.path().join("hf"),
            llama_server: None,
            vllm: None,
            whisper_server: None,
            worker_name: "box-1".into(),
        },
        opts: opts(Duration::from_secs(30)),
        namespace: RegistrySettings::default().namespace,
        fit_check: false,
        labels: ["cuda96gb".to_string()].into(),
        // The stub stands in for an engine: allow it as an external server here only.
        policy: Policy {
            engines: vec![Kind::External],
            sources: vec!["Qwen/*".into()],
            extra_keys: vec!["url".into()],
        },
        static_specs: vec![],
        static_plans: vec![],
    });
    let stop = CancellationToken::new();
    let managed_task = tokio::spawn(managed::run(ctx, stop.clone()));

    let spec = format!("tiny=Qwen/Qwen3-0.6B,engine=external,url={},slots=2,endpoints=chat", engine.url);
    let body = json!({"spec": spec, "labels": ["cuda96gb"]});
    let put = |key: &'static str, name: &'static str, body: Value| {
        let gw = &gw;
        async move { deploy_api(gw, reqwest::Method::PUT, &format!("deployments/{name}"), key, Some(body)).await }
    };
    assert_eq!(put(KEY, "tiny", body.clone()).await.0, 403, "an inference key cannot deploy");
    assert_eq!(put("nope", "tiny", body.clone()).await.0, 401);
    let (status, stored) = put("ops-key", "tiny", body).await;
    assert_eq!(status, 200, "{stored}");
    assert_eq!(stored["updated_by"], "ops");
    // A source the worker does not load, and one for other machines.
    put(
        "ops-key",
        "bad",
        json!({"spec": "bad=evil/model,engine=external,url=http://x,slots=1", "labels": ["cuda96gb"]}),
    )
    .await;
    put(
        "ops-key",
        "elsewhere",
        json!({"spec": "other=Qwen/x,engine=external,url=http://x,slots=1", "labels": ["rocm"]}),
    )
    .await;

    wait_for_model(&gw, "tiny").await;
    let (status, headers, body) = chat(&gw, "tiny", Some(KEY)).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(headers["x-clusfer-worker"], "box-1/tiny/0");
    assert_eq!(body["served_by"], "deployed");
    assert_eq!(body["model"], "Qwen/Qwen3-0.6B", "the server is asked for its own name");

    let state = |list: &Value, name: &str| -> Vec<(String, String)> {
        let d = list["data"].as_array().unwrap().iter().find(|d| d["name"] == name).cloned().unwrap_or(Value::Null);
        d["status"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|s| (s["worker"].as_str().unwrap().to_string(), s["state"].as_str().unwrap().to_string()))
                    .collect()
            })
            .unwrap_or_default()
    };
    let mut list = Value::Null;
    for _ in 0..100 {
        list = deploy_api(&gw, reqwest::Method::GET, "deployments", "ops-key", None).await.1;
        if state(&list, "tiny") == [("box-1".to_string(), "serving".to_string())] && !state(&list, "bad").is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(state(&list, "tiny"), [("box-1".to_string(), "serving".to_string())], "{list}");
    assert_eq!(state(&list, "bad"), [("box-1".to_string(), "refused".to_string())], "{list}");
    assert!(state(&list, "elsewhere").is_empty(), "no worker has the label");
    assert_eq!(deploy_api(&gw, reqwest::Method::GET, "deployments", KEY, None).await.0, 403);

    let workers = deploy_api(&gw, reqwest::Method::GET, "workers", "ops-key", None).await.1;
    let me = workers["data"].as_array().unwrap().iter().find(|w| w["name"] == "box-1").cloned().unwrap();
    assert_eq!((me["managed"].clone(), me["labels"].clone()), (json!(true), json!(["cuda96gb"])));

    // The same, through the CLI.
    let cli = |args: &[&str]| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_clusfer"))
            .args(args)
            .args(["--gateway", &gw.url])
            .env("CLUSFER_DEPLOY_TOKEN", "ops-key")
            .output()
            .unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr))
    };
    let (ok, out) = cli(&["deployments"]);
    assert!(ok && out.contains("label:cuda96gb") && out.contains("box-1 serving"), "{out}");
    let (ok, out) = cli(&["workers"]);
    assert!(ok && out.contains("box-1") && out.contains("cuda96gb"), "{out}");
    let (ok, out) = cli(&["deploy", "spare=ggml-org/spare", "--label", "nobody-has-this"]);
    assert!(ok && out.contains("deployed spare"), "{out}");
    let (ok, out) = cli(&["undeploy", "spare"]);
    assert!(ok, "{out}");
    let (ok, out) = cli(&["undeploy", "spare"]);
    assert!(!ok && out.contains("404"), "{out}");

    // Removing it drains the worker's instance and takes the model out of the registry.
    assert_eq!(deploy_api(&gw, reqwest::Method::DELETE, "deployments/tiny", "ops-key", None).await.0, 204);
    let mut gone = false;
    for _ in 0..100 {
        if !gw.gw.model_summaries().contains_key("tiny") {
            gone = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(gone, "the model left the registry");
    assert_eq!(deploy_api(&gw, reqwest::Method::DELETE, "deployments/tiny", "ops-key", None).await.0, 404);
    stop.cancel();
    tokio::time::timeout(Duration::from_secs(20), managed_task).await.unwrap().unwrap();
    announcer.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn metrics_can_move_off_the_api_and_need_a_token() {
    setup();
    let Some(server) = nats() else { return };
    let gw = gateway(&server.url(), |c| {
        c.metrics_on_api = false;
        c.metrics_token = Some("scrape".into());
    })
    .await;
    let on_api = reqwest::get(format!("{}/metrics", gw.url)).await.unwrap();
    assert_eq!(on_api.status(), 404, "metrics are not on the API listener");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/metrics", listener.local_addr().unwrap());
    let router = gw.gw.metrics_router();
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let c = reqwest::Client::new();
    assert_eq!(c.get(&url).send().await.unwrap().status(), 401);
    assert_eq!(c.get(&url).bearer_auth("wrong").send().await.unwrap().status(), 401);
    let ok = c.get(&url).bearer_auth("scrape").send().await.unwrap();
    assert_eq!(ok.status(), 200);
    assert!(ok.text().await.unwrap().contains("# TYPE clusfer_requests_total counter"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rejects_bad_keys_and_unknown_models() {
    setup();
    let Some(server) = nats() else { return };
    let gw = gateway(&server.url(), |_| {}).await;
    assert_eq!(chat(&gw, "tiny", None).await.0, 401);
    assert_eq!(chat(&gw, "tiny", Some("wrong")).await.0, 401);
    let (status, _, body) = chat(&gw, "nobody-serves-this", Some(KEY)).await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    // OpenAI's Error object: `param` and `code` are required, as strings or null.
    assert_eq!(body["error"]["code"], "model_not_found");
    assert!(body["error"]["param"].is_null() && body["error"].get("param").is_some(), "{body}");
    if let Ok(dir) = std::env::var("CLUSFER_SPEC_SAMPLES") {
        std::fs::write(format!("{dir}/error.json"), body.to_string()).unwrap();
    }
}

fn stream_request(gw: &Gw, model: &str) -> reqwest::RequestBuilder {
    reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", gw.url))
        .bearer_auth(KEY)
        .json(&json!({"model": model, "stream": true, "messages": [{"role": "user", "content": "hello"}]}))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_streamed_answer_arrives_as_the_engine_sends_it() {
    setup();
    let Some(server) = nats() else { return };
    let engine = stub(Mode::Ok, "a").await;
    let _w = worker(&server.url(), "tiny", "host-a/tiny/0", &engine, 2, Duration::from_secs(30)).await;
    wait_for_consumer(&server.url(), "tiny").await;
    let gw = gateway(&server.url(), |_| {}).await;
    wait_for_model(&gw, "tiny").await;

    let sent = Instant::now();
    let resp = stream_request(&gw, "tiny").send().await.unwrap();
    assert_eq!(resp.status().as_u16(), 200);
    assert_eq!(resp.headers()["content-type"], "text/event-stream");
    assert_eq!(resp.headers()["x-clusfer-worker"], "host-a/tiny/0");
    let mut chunks = resp.bytes_stream();
    let mut text = String::new();
    let mut first_word_at = None;
    while let Some(chunk) = chunks.next().await {
        text.push_str(std::str::from_utf8(&chunk.unwrap()).unwrap());
        if first_word_at.is_none() && text.contains("\"one\"") {
            first_word_at = Some(sent.elapsed());
        }
    }
    // The engine takes 600 ms over its three words; the first must not wait for the last.
    let first = first_word_at.expect("the first word");
    assert!(first < Duration::from_millis(450), "the first word took {first:?}: buffered, not streamed");
    assert!(sent.elapsed() >= Duration::from_millis(600));
    let events: Vec<&str> = text.split("\n\n").filter(|e| !e.is_empty()).collect();
    assert_eq!(events.len(), 5, "{text}");
    assert!(events[1].contains("\"two\"") && events[2].contains("\"three\""), "{text}");
    assert_eq!(events[4], "data: [DONE]");

    // Usage comes from the stream's usage chunk.
    let metrics = reqwest::get(format!("{}/metrics", gw.url)).await.unwrap().text().await.unwrap();
    assert!(metrics.contains(r#"clusfer_tokens_total{key="default",model="tiny",kind="completion"} 3"#), "{metrics}");
    assert!(metrics.contains(r#"clusfer_requests_total{key="default",model="tiny",status="200"} 1"#), "{metrics}");

    // Non-streaming requests are unchanged.
    let (status, _, body) = chat(&gw, "tiny", Some(KEY)).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["echo"], "hello");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_that_hangs_up_stops_its_job() {
    setup();
    let Some(server) = nats() else { return };
    let engine = stub(Mode::Endless, "a").await;
    // One slot, so a second request waits in the queue behind the first.
    let _w = worker(&server.url(), "tiny", "host-a/tiny/0", &engine, 1, Duration::from_secs(30)).await;
    wait_for_consumer(&server.url(), "tiny").await;
    let gw = gateway(&server.url(), |_| {}).await;
    wait_for_model(&gw, "tiny").await;

    let resp = stream_request(&gw, "tiny").send().await.unwrap();
    let mut chunks = resp.bytes_stream();
    let first = chunks.next().await.unwrap().unwrap();
    assert!(std::str::from_utf8(&first).unwrap().contains("more"));

    // A second request gives up while it is still queued.
    let queued = stream_request(&gw, "tiny").timeout(Duration::from_millis(500)).send().await;
    assert!(queued.is_err(), "the second request should still be queued");

    // The first client hangs up: the worker closes the engine's stream.
    drop(chunks);
    for _ in 0..100 {
        if engine.hung_up.load(Ordering::SeqCst) == 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(engine.hung_up.load(Ordering::SeqCst), 1, "the engine's stream was not closed");
    // The queued request was removed, so the engine never sees it, though its slot is free.
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(engine.hits.load(Ordering::SeqCst), 1, "a request nobody waits for still ran");
    let metrics = reqwest::get(format!("{}/metrics", gw.url)).await.unwrap().text().await.unwrap();
    assert!(metrics.contains(r#"clusfer_requests_total{key="default",model="tiny",status="499"} 2"#), "{metrics}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_gap_in_a_stream_ends_it_with_an_error_event() {
    setup();
    let Some(server) = nats() else { return };
    let engine = stub(Mode::Endless, "a").await;
    let stop = worker(&server.url(), "tiny", "host-a/tiny/0", &engine, 1, Duration::from_secs(30)).await;
    wait_for_consumer(&server.url(), "tiny").await;
    let gw = gateway(&server.url(), |_| {}).await;
    wait_for_model(&gw, "tiny").await;
    let resp = stream_request(&gw, "tiny").send().await.unwrap();
    let mut chunks = resp.bytes_stream();
    chunks.next().await.unwrap().unwrap();
    // A frame goes missing: the gateway sees the gap and ends the stream with an error event.
    let client = async_nats::connect(server.url()).await.unwrap();
    let id = gw.gw.config().gateway_id.clone();
    let mut sub = client.subscribe(format!("replies.{id}.>")).await.unwrap();
    let subject = sub.next().await.unwrap().subject;
    let (h, body) = clusfer_proto::Frame::Data("data: {}\n\n".into()).encode("host-a/tiny/0", 1_000_000);
    client.publish_with_headers(subject, h, body).await.unwrap();
    let mut text = String::new();
    while let Some(Ok(c)) = chunks.next().await {
        text.push_str(std::str::from_utf8(&c).unwrap());
    }
    assert!(text.contains("lost part of the stream"), "{text}");
    if let Ok(dir) = std::env::var("CLUSFER_SPEC_SAMPLES") {
        let event = text.split("\n\n").find(|e| e.contains("lost part")).unwrap();
        std::fs::write(format!("{dir}/stream_error.json"), event.trim_start_matches("data: ")).unwrap();
    }
    stop.cancel();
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
async fn one_key_cannot_have_more_than_its_share_in_flight() {
    setup();
    let Some(server) = nats() else { return };
    let engine = stub(Mode::Sleep(Duration::from_millis(1500)), "a").await;
    let _w = worker(&server.url(), "m", "a/m/0", &engine, 4, Duration::from_secs(30)).await;
    wait_for_consumer(&server.url(), "m").await;
    let gw = gateway(&server.url(), |c| c.key_max_in_flight = 2).await;
    wait_for_model(&gw, "m").await;
    let first: Vec<_> = (0..2)
        .map(|_| {
            let gw = Gw { url: gw.url.clone(), gw: gw.gw.clone() };
            tokio::spawn(async move { chat(&gw, "m", Some(KEY)).await.0 })
        })
        .collect();
    tokio::time::sleep(Duration::from_millis(300)).await;
    let (status, headers, body) = chat(&gw, "m", Some(KEY)).await;
    assert_eq!(status, 429, "{body}");
    assert_eq!(headers["retry-after"], "1");
    assert!(body["error"]["message"].as_str().unwrap().contains("2 requests in flight"), "{body}");
    for t in first {
        assert_eq!(t.await.unwrap(), 200);
    }
    // Finished requests free their places.
    assert_eq!(chat(&gw, "m", Some(KEY)).await.0, 200);
    assert_eq!(engine.hits.load(Ordering::SeqCst), 3, "the refused request never reached the engine");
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

/// Turn `turn` of conversation `convo`: the same system prompt and first message, then
/// the earlier turns, as an agent resends them.
async fn converse(gw: &Gw, model: &str, convo: &str, turn: usize) -> (u16, reqwest::header::HeaderMap, Value) {
    let mut messages = vec![
        json!({"role": "system", "content": "You are a coding agent."}),
        json!({"role": "user", "content": format!("conversation {convo}")}),
    ];
    for t in 1..=turn {
        messages.push(json!({"role": "assistant", "content": format!("answer {t}")}));
        messages.push(json!({"role": "user", "content": format!("follow-up {t}")}));
    }
    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", gw.url))
        .bearer_auth(KEY)
        .json(&json!({"model": model, "messages": messages}))
        .send()
        .await
        .unwrap();
    let status = resp.status().as_u16();
    let headers = resp.headers().clone();
    (status, headers, resp.json().await.unwrap_or(Value::Null))
}

fn header<'a>(h: &'a reqwest::header::HeaderMap, name: &str) -> &'a str {
    h.get(name).map(|v| v.to_str().unwrap()).unwrap_or("")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_conversation_sticks_to_the_instance_that_answered_it() {
    setup();
    let Some(server) = nats() else { return };
    let mut stops = Vec::new();
    let mut engines = Vec::new();
    for name in ["a", "b", "c"] {
        let e = stub(Mode::Ok, name).await;
        stops.push(worker(&server.url(), "m", &format!("{name}/m/0"), &e, 2, Duration::from_secs(30)).await);
        engines.push(e);
    }
    wait_for_consumer(&server.url(), "m").await;
    let gw = gateway(&server.url(), |_| {}).await;
    wait_for_model(&gw, "m").await;
    for _ in 0..100 {
        if gw.gw.model_summaries().get("m").is_some_and(|s| s.healthy == 3) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    for convo in ["one", "two", "three"] {
        let (status, h, body) = converse(&gw, "m", convo, 0).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(header(&h, "x-clusfer-affinity"), "new");
        let first = header(&h, "x-clusfer-worker").to_string();
        for turn in 1..=4 {
            let (status, h, body) = converse(&gw, "m", convo, turn).await;
            assert_eq!(status, 200, "{body}");
            assert_eq!(header(&h, "x-clusfer-affinity"), "pinned", "conversation {convo}, turn {turn}");
            assert_eq!(header(&h, "x-clusfer-worker"), first, "conversation {convo}, turn {turn}");
        }
    }
    let metrics = reqwest::get(format!("{}/metrics", gw.url)).await.unwrap().text().await.unwrap();
    assert!(metrics.contains(r#"clusfer_affinity_total{model="m",placement="pinned"} 12"#), "{metrics}");
    assert!(metrics.contains(r#"clusfer_affinity_total{model="m",placement="new"} 3"#), "{metrics}");

    // Its instance leaves: the conversation goes to the shared queue, and sticks to the new one.
    let (_, h, _) = converse(&gw, "m", "one", 5).await;
    let owner = header(&h, "x-clusfer-worker").to_string();
    let i = ["a/m/0", "b/m/0", "c/m/0"].iter().position(|w| *w == owner).unwrap();
    stops[i].cancel();
    for _ in 0..100 {
        if gw.gw.model_summaries().get("m").is_some_and(|s| s.instances == 2) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let (status, h, _) = converse(&gw, "m", "one", 6).await;
    assert_eq!(status, 200);
    assert_eq!(header(&h, "x-clusfer-affinity"), "new");
    let next = header(&h, "x-clusfer-worker").to_string();
    assert_ne!(next, owner);
    let (_, h, _) = converse(&gw, "m", "one", 7).await;
    assert_eq!((header(&h, "x-clusfer-affinity"), header(&h, "x-clusfer-worker")), ("pinned", next.as_str()));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn system_one_follow_ups_go_to_the_server_that_has_the_clip() {
    setup();
    let Some(server) = nats() else { return };
    let mut stops = Vec::new();
    let mut engines = Vec::new();
    for name in ["a", "b", "c"] {
        let e = stub(Mode::Ok, name).await;
        stops.push(worker(&server.url(), "jev", &format!("{name}/jev/0"), &e, 2, Duration::from_secs(30)).await);
        engines.push(e);
    }
    wait_for_consumer(&server.url(), "jev").await;
    let gw = gateway(&server.url(), |_| {}).await;
    wait_for_model(&gw, "jev").await;
    for _ in 0..100 {
        if gw.gw.model_summaries().get("jev").is_some_and(|s| s.healthy == 3) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let ask = |video: Value| {
        let url = format!("{}/v1/systemone", gw.url);
        async move {
            let resp = reqwest::Client::new()
                .post(url)
                .bearer_auth(KEY)
                .json(&json!({"model": "jev", "video": video,
                    "questions": {"q": {"type": "noul", "instructions": "Is a point being played?"}}}))
                .send()
                .await
                .unwrap();
            let status = resp.status().as_u16();
            let h = resp.headers().clone();
            (status, h, resp.json::<Value>().await.unwrap_or(Value::Null))
        }
    };
    for n in 0..6 {
        let (status, h, body) = ask(json!({"path": format!("/data/clip-{n}.ts")})).await;
        assert_eq!(status, 200, "{body}");
        let first = header(&h, "x-clusfer-worker").to_string();
        let clip = body["clip"].as_str().unwrap().to_string();
        for _ in 0..3 {
            let (status, h, body) = ask(json!({"clip": clip})).await;
            assert_eq!(status, 200, "clip {clip}: {body}");
            assert_eq!(header(&h, "x-clusfer-affinity"), "pinned");
            assert_eq!(header(&h, "x-clusfer-worker"), first);
        }
    }
    // A decision model generates no text: chat is refused at the gateway.
    let (status, _, body) = converse(&gw, "jev", "x", 0).await;
    assert_eq!(status, 400, "{body}");
    drop((stops, engines));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_request_pinned_to_a_busy_instance_moves_on() {
    setup();
    let Some(server) = nats() else { return };
    // The slow instance starts alone, so it answers the conversation first.
    let slow = stub(Mode::Sleep(Duration::from_secs(2)), "slow").await;
    let _s = worker(&server.url(), "m", "slow/m/0", &slow, 1, Duration::from_secs(30)).await;
    wait_for_consumer(&server.url(), "m").await;
    let gw = gateway(&server.url(), |c| c.affinity_wait = Duration::from_millis(500)).await;
    wait_for_model(&gw, "m").await;
    let (_, h, _) = converse(&gw, "m", "busy", 0).await;
    assert_eq!(header(&h, "x-clusfer-worker"), "slow/m/0");

    let fast = stub(Mode::Ok, "fast").await;
    let _f = worker(&server.url(), "m", "fast/m/0", &fast, 1, Duration::from_secs(30)).await;
    for _ in 0..100 {
        if gw.gw.model_summaries().get("m").is_some_and(|s| s.healthy == 2) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    // Two turns at once: both are pinned to the slow instance, which has one slot. One
    // waits there for the affinity wait, then moves to the fast instance.
    let started = Instant::now();
    let (a, b) = tokio::join!(converse(&gw, "m", "busy", 1), converse(&gw, "m", "busy", 1));
    let mut got: Vec<(String, String)> = [a, b]
        .iter()
        .map(|(s, h, body)| {
            assert_eq!(*s, 200, "{body}");
            (header(h, "x-clusfer-affinity").to_string(), header(h, "x-clusfer-worker").to_string())
        })
        .collect();
    got.sort();
    assert_eq!(
        got,
        vec![("moved".into(), "fast/m/0".into()), ("pinned".into(), "slow/m/0".into())],
        "after {:?}",
        started.elapsed()
    );
    assert_eq!(fast.hits.load(Ordering::SeqCst), 1);
    assert_eq!(
        slow.hits.load(Ordering::SeqCst),
        2,
        "the first turn and the pinned one; the moved one did not run there"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_about_a_cached_clip_waits_for_its_busy_instance() {
    setup();
    let Some(server) = nats() else { return };
    let slow = stub(Mode::Sleep(Duration::from_secs(1)), "slow").await;
    let _s = worker(&server.url(), "jev", "slow/jev/0", &slow, 1, Duration::from_secs(30)).await;
    wait_for_consumer(&server.url(), "jev").await;
    let gw = gateway(&server.url(), |c| c.affinity_wait = Duration::from_millis(300)).await;
    wait_for_model(&gw, "jev").await;
    let ask = |video: Value| {
        let url = format!("{}/v1/systemone", gw.url);
        async move {
            let resp = reqwest::Client::new()
                .post(url)
                .bearer_auth(KEY)
                .json(&json!({"model": "jev", "video": video,
                    "questions": {"q": {"type": "noul", "instructions": "Is a point being played?"}}}))
                .send()
                .await
                .unwrap();
            let status = resp.status().as_u16();
            let h = resp.headers().clone();
            (status, h, resp.json::<Value>().await.unwrap_or(Value::Null))
        }
    };
    let (_, _, first) = ask(json!({"path": "/data/a.ts"})).await;
    let clip = first["clip"].as_str().unwrap().to_string();

    let fast = stub(Mode::Ok, "fast").await;
    let _f = worker(&server.url(), "jev", "fast/jev/0", &fast, 1, Duration::from_secs(30)).await;
    for _ in 0..100 {
        if gw.gw.model_summaries().get("jev").is_some_and(|s| s.healthy == 2) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    // Two questions about the clip at once on a one-slot instance: the second waits there
    // past the affinity wait instead of moving to an instance that has never seen the clip.
    let (a, b) = tokio::join!(ask(json!({"clip": clip})), ask(json!({"clip": clip})));
    for (status, h, body) in [a, b] {
        assert_eq!(status, 200, "{body}");
        assert_eq!(header(&h, "x-clusfer-worker"), "slow/jev/0");
        assert_eq!(header(&h, "x-clusfer-affinity"), "pinned");
    }
    assert_eq!(fast.hits.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_backed_up_clip_queue_answers_429() {
    setup();
    let Some(server) = nats() else { return };
    let slow = stub(Mode::Sleep(Duration::from_secs(3)), "slow").await;
    let _s = worker(&server.url(), "jev", "slow/jev/0", &slow, 1, Duration::from_secs(30)).await;
    wait_for_consumer(&server.url(), "jev").await;
    let gw = gateway(&server.url(), |c| c.max_queue_age = Duration::from_millis(500)).await;
    wait_for_model(&gw, "jev").await;
    let url = format!("{}/v1/systemone", gw.url);
    let ask = move |video: Value| {
        let url = url.clone();
        async move {
            reqwest::Client::new()
                .post(url)
                .bearer_auth(KEY)
                .json(&json!({"model": "jev", "video": video, "questions": {"q": {"type": "noul"}}}))
                .send()
                .await
                .unwrap()
        }
    };
    let first: Value = ask(json!({"path": "/data/a.ts"})).await.json().await.unwrap();
    let clip = first["clip"].as_str().unwrap().to_string();
    // One question runs on the one-slot instance and one waits in its own queue; once that one
    // has waited past max_queue_age, more questions about the clip are turned away.
    let running = tokio::spawn(ask(json!({"clip": clip})));
    tokio::time::sleep(Duration::from_millis(200)).await;
    let queued = tokio::spawn(ask(json!({"clip": clip})));
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let refused = ask(json!({"clip": clip})).await;
    assert_eq!(refused.status().as_u16(), 429);
    assert_eq!(refused.headers()["retry-after"], "30");
    assert_eq!(running.await.unwrap().status(), 200);
    assert_eq!(queued.await.unwrap().status(), 200);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bodies_bigger_than_a_nats_message_go_through_the_object_store() {
    setup();
    let Some(server) = nats() else { return };
    let engine = stub(Mode::Ok, "a").await;
    let _w = worker(&server.url(), "m", "a/m/0", &engine, 2, Duration::from_secs(30)).await;
    wait_for_consumer(&server.url(), "m").await;
    let gw = gateway(&server.url(), |_| {}).await;
    wait_for_model(&gw, "m").await;
    // nats-server's default payload limit is 1 MiB; the stub echoes the message back, so
    // the reply is as big as the request.
    let big = "x".repeat(1_500_000);
    let resp = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", gw.url))
        .bearer_auth(KEY)
        .json(&json!({"model": "m", "messages": [{"role": "user", "content": big}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["echo"].as_str().map(str::len), Some(1_500_000));

    // Both objects are gone once the request is over.
    let js = jetstream::new(async_nats::connect(server.url()).await.unwrap());
    let store = js.get_object_store(clusfer_proto::BODIES_BUCKET).await.unwrap();
    let mut left = 1;
    for _ in 0..50 {
        left = store.list().await.unwrap().count().await;
        if left == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(left, 0, "bodies were left in the object store");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_cluster_recovers_when_nats_restarts() {
    setup();
    // The worker's warnings (a fetch left unanswered by the restart) show with --nocapture.
    let _ = tracing_subscriber::fmt().with_env_filter("clusfer_worker=warn").with_test_writer().try_init();
    let Some(mut server) = nats() else { return };
    let engine = stub(Mode::Ok, "a").await;
    let _w = worker(&server.url(), "tiny", "host-a/tiny/0", &engine, 2, Duration::from_secs(30)).await;
    wait_for_consumer(&server.url(), "tiny").await;
    let gw = gateway(&server.url(), |c| c.request_timeout = Duration::from_secs(5)).await;
    wait_for_model(&gw, "tiny").await;
    assert_eq!(chat(&gw, "tiny", Some(KEY)).await.0, 200);

    // While the broker is down, a request fails instead of hanging.
    server.stop();
    let started = Instant::now();
    let (status, _, body) = chat(&gw, "tiny", Some(KEY)).await;
    assert!(status >= 500, "{status} {body}");
    assert!(started.elapsed() < Duration::from_secs(15), "took {:?}", started.elapsed());

    // Same port, same data: gateway and worker reconnect on their own and work resumes.
    server.restart();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (status, _, body) = chat(&gw, "tiny", Some(KEY)).await;
        if status == 200 {
            assert_eq!(body["served_by"], "a");
            break;
        }
        assert!(Instant::now() < deadline, "no answer after the restart: {status} {body}");
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    for _ in 0..3 {
        assert_eq!(chat(&gw, "tiny", Some(KEY)).await.0, 200);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audio_uploads_reach_the_engine_unchanged() {
    setup();
    let Some(server) = nats() else { return };
    let engine = stub(Mode::Ok, "a").await;
    let _w = worker(&server.url(), "stt", "host-a/stt/0", &engine, 1, Duration::from_secs(30)).await;
    wait_for_consumer(&server.url(), "stt").await;
    let gw = gateway(&server.url(), |_| {}).await;
    wait_for_model(&gw, "stt").await;
    let (ct, body) = clusfer_worker::caps::audio_form("stt");
    let client = reqwest::Client::new();
    let post = |path: &str, ct: &str, body: Vec<u8>| {
        client.post(format!("{}{path}", gw.url)).bearer_auth(KEY).header("content-type", ct).body(body).send()
    };

    let r = post("/v1/audio/transcriptions", &ct, body.clone()).await.unwrap();
    assert_eq!(r.status(), 200);
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["text"], format!("{} bytes", body.len()), "{v}");
    assert_eq!(v["content_type"], ct.as_str());
    assert_eq!(v["has_audio"], true);

    // A form without a model, a broken form, and a chat request for a speech model.
    let at = body.windows(12).position(|w| w == b"name=\"model\"").unwrap();
    let mut no_model = body.clone();
    no_model[at + 6..at + 11].copy_from_slice(b"other");
    let r = post("/v1/audio/transcriptions", &ct, no_model).await.unwrap();
    assert_eq!(r.status(), 400);
    assert!(r.text().await.unwrap().contains("no model"));
    let r = post("/v1/audio/transcriptions", "multipart/form-data", body.clone()).await.unwrap();
    assert_eq!(r.status(), 400, "no boundary");
    let (status, _, _) = chat(&gw, "stt", Some(KEY)).await;
    assert!((400..500).contains(&status), "chat on a speech model: {status}");
}
