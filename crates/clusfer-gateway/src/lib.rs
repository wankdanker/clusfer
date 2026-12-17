//! The clusfer gateway: an OpenAI-compatible HTTP API in front of the job queue.
//!
//! Each request is checked (key, model, queue age), published as one job on
//! `jobs.<model>`, and answered with the reply a worker sends to this
//! gateway's reply subject: one message for a whole answer, or frames passed on
//! to the client as they arrive when the engine streams (`"stream": true`).
//! Bodies pass through untouched. A request whose client goes away is cancelled.
//!
//! Which models exist comes from the Lictor registry, where every worker registers each
//! engine instance it runs: `/v1/models` lists the models with at least one healthy instance.

mod affinity;
mod metrics;

use async_nats::jetstream::{self, stream::Stream};
use axum::Router;
use axum::body::Bytes;
use axum::extract::Path;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use clusfer_proto::queue::{QueueInfo, queue_info};
use clusfer_proto::registry::{self, ModelSummary};
use clusfer_proto::{self as proto, Frame, Job, Reply, ReplyMsg, limits};
use futures::StreamExt;
use lictor_core::{Observer, RegistryConfig};
use lictor_types::{DiscoveryQuery, ServiceInstance};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

pub use metrics::Metrics;

/// Who may call the gateway.
#[derive(Debug, Clone)]
pub enum Auth {
    /// No key needed (development only).
    Open,
    /// SHA-256 of each key (hex) → its key id.
    Keys(HashMap<String, String>),
}

impl Auth {
    /// One key, named `default`.
    pub fn single(key: &str) -> Auth {
        Auth::Keys(HashMap::from([(hash_key(key), "default".to_string())]))
    }

    /// A keys file: one `key_id = sha256-hex` per line; `#` starts a comment.
    pub fn from_keys_file(text: &str) -> Result<Auth, String> {
        let mut keys = HashMap::new();
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let (id, hash) = line.split_once('=').ok_or_else(|| format!("line {}: expected key_id = sha256", n + 1))?;
            let (id, hash) = (id.trim(), hash.trim().to_ascii_lowercase());
            if id.is_empty() || hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!("line {}: expected key_id = 64 hex digits", n + 1));
            }
            keys.insert(hash, id.to_string());
        }
        if keys.is_empty() {
            return Err("no keys in the keys file".into());
        }
        Ok(Auth::Keys(keys))
    }

    /// The key id for an `Authorization` header, or `None` if it is not allowed.
    fn check(&self, headers: &HeaderMap) -> Option<String> {
        match self {
            Auth::Open => Some(String::new()),
            Auth::Keys(keys) => {
                let value = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
                let key = value.strip_prefix("Bearer ").or_else(|| value.strip_prefix("bearer "))?.trim();
                keys.get(&hash_key(key)).cloned()
            }
        }
    }
}

/// SHA-256 of a key, as lowercase hex.
pub fn hash_key(key: &str) -> String {
    Sha256::digest(key.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Debug, Clone)]
pub struct Config {
    /// Unique per gateway instance; part of its reply subject.
    pub gateway_id: String,
    pub auth: Auth,
    /// How long a request may wait in the queue and run, in total.
    pub request_timeout: Duration,
    /// New requests get 429 once a model's oldest waiting job is older than this.
    pub max_queue_age: Duration,
    /// Largest request body accepted (it must fit in one NATS message).
    pub max_body: usize,
    /// Replicas for the `JOBS` stream if this gateway creates it.
    pub stream_replicas: usize,
    /// Lictor namespace the workers register in.
    pub registry_namespace: String,
    /// Lictor bucket prefix.
    pub registry_buckets: String,
    /// Send a conversation's requests to the instance that answered it last.
    pub affinity: bool,
    /// How long a pinned request waits for its instance to take it before any instance may.
    pub affinity_wait: Duration,
    /// How long a conversation is remembered after its last request.
    pub affinity_ttl: Duration,
    /// Most conversations remembered.
    pub affinity_max: usize,
    /// Serve `/metrics` on the API listener; off when it has its own (see `metrics_router`).
    pub metrics_on_api: bool,
    /// A bearer token `/metrics` requires; none: open.
    pub metrics_token: Option<String>,
    /// Most requests one API key may have queued or running at once; 0: no limit.
    pub key_max_in_flight: usize,
}

impl Config {
    pub fn new(gateway_id: impl Into<String>, auth: Auth) -> Self {
        Config {
            gateway_id: gateway_id.into(),
            auth,
            request_timeout: Duration::from_secs(300),
            max_queue_age: Duration::from_secs(120),
            max_body: 32 * 1024 * 1024,
            stream_replicas: 1,
            registry_namespace: registry::DEFAULT_NAMESPACE.into(),
            registry_buckets: registry::DEFAULT_BUCKET_PREFIX.into(),
            affinity: true,
            affinity_wait: Duration::from_secs(2),
            affinity_ttl: Duration::from_secs(1800),
            affinity_max: 100_000,
            key_max_in_flight: 0,
            metrics_on_api: true,
            metrics_token: None,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum GatewayError {
    #[error("NATS: {0}")]
    Nats(String),
}

type Pending = Mutex<HashMap<String, mpsc::UnboundedSender<ReplyMsg>>>;

/// A running gateway. Build the HTTP routes with [`Gateway::router`].
pub struct Gateway {
    client: async_nats::Client,
    js: jetstream::Context,
    stream: Stream,
    cfg: Config,
    pending: Arc<Pending>,
    metrics: Metrics,
    /// Per model: when its queue was read, and what it held.
    queue_cache: Mutex<HashMap<String, (Instant, QueueInfo)>>,
    /// The registry catalog, once its buckets exist (the first worker creates them).
    observer: Arc<OnceLock<Observer>>,
    affinity: affinity::Affinity,
    /// Object store for bodies too big for one message.
    bodies: Option<async_nats::jetstream::object_store::ObjectStore>,
    /// Bodies longer than this go through the object store.
    inline_limit: usize,
    /// Requests each API key has queued or running.
    per_key: Mutex<HashMap<String, usize>>,
}

impl Gateway {
    /// Create the stream if needed and start listening for replies.
    pub async fn start(client: async_nats::Client, cfg: Config) -> Result<Arc<Gateway>, GatewayError> {
        let js = jetstream::new(client.clone());
        let stream = proto::queue::ensure_stream(&js, cfg.stream_replicas).await.map_err(GatewayError::Nats)?;
        let bodies = match proto::bodies::bucket(&js, cfg.stream_replicas).await {
            Ok(b) => Some(b),
            Err(e) => {
                tracing::warn!(error = %e, "no object store: bodies too big for one message will be refused");
                None
            }
        };
        let inline_limit = proto::bodies::inline_limit(client.server_info().max_payload);
        let mut replies = client
            .subscribe(proto::reply_wildcard(&cfg.gateway_id))
            .await
            .map_err(|e| GatewayError::Nats(e.to_string()))?;
        let pending: Arc<Pending> = Arc::default();
        let routes = pending.clone();
        tokio::spawn(async move {
            while let Some(msg) = replies.next().await {
                let Some(id) = proto::job_id_from_reply_subject(&msg.subject) else { continue };
                let reply = match ReplyMsg::decode(msg.headers.as_ref(), msg.payload) {
                    Ok(r) => r,
                    Err(e) => {
                        tracing::warn!(job = id, error = %e, "unreadable reply");
                        continue;
                    }
                };
                // A reply for a request that already gave up is dropped here.
                let mut routes = routes.lock().expect("pending");
                let gone = match routes.get(id) {
                    Some(tx) => reply.is_last() | tx.send(reply).is_err(),
                    None => false,
                };
                if gone {
                    routes.remove(id);
                }
            }
        });
        let observer: Arc<OnceLock<Observer>> = Arc::default();
        let store: Arc<dyn lictor_store::Store> = Arc::new(lictor_store_nats::NatsStore::from_client(client.clone()));
        let rcfg = RegistryConfig { bucket_prefix: cfg.registry_buckets.clone(), ..Default::default() };
        let slot = observer.clone();
        let first = Observer::start(store.clone(), rcfg.clone()).await;
        match first {
            Ok(o) => {
                let _ = slot.set(o);
            }
            Err(e) => {
                tracing::info!(error = %e, "registry not readable yet (no worker has started?); retrying in the background");
                tokio::spawn(async move {
                    loop {
                        tokio::time::sleep(Duration::from_secs(3)).await;
                        match Observer::start(store.clone(), rcfg.clone()).await {
                            Ok(o) => {
                                tracing::info!("registry catalog loaded");
                                let _ = slot.set(o);
                                return;
                            }
                            Err(e) => tracing::debug!(error = %e, "registry not readable yet"),
                        }
                    }
                });
            }
        }
        tracing::info!(gateway = %cfg.gateway_id, "gateway ready");
        Ok(Arc::new(Gateway {
            client,
            js,
            stream,
            pending,
            per_key: Mutex::default(),
            metrics: Metrics::default(),
            queue_cache: Mutex::default(),
            observer,
            affinity: affinity::Affinity::new(cfg.affinity_ttl, cfg.affinity_max),
            bodies,
            inline_limit,
            cfg,
        }))
    }

    /// Every registered instance in the gateway's namespace, healthy or not.
    pub fn instances(&self) -> Vec<ServiceInstance> {
        match self.observer.get() {
            Some(o) => o
                .catalog()
                .discover(&DiscoveryQuery::service(registry::SERVICE).namespace(&self.cfg.registry_namespace)),
            None => Vec::new(),
        }
    }

    /// Every model with a registered instance, rolled up.
    pub fn model_summaries(&self) -> std::collections::BTreeMap<String, ModelSummary> {
        registry::summarize(&self.instances())
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// `/metrics` alone, for a listener of its own (internal-only, say).
    pub fn metrics_router(self: &Arc<Self>) -> Router {
        Router::new().route("/metrics", get(metrics_text)).with_state(self.clone())
    }

    /// The HTTP API.
    pub fn router(self: &Arc<Self>) -> Router {
        let limit = self.cfg.max_body;
        let api = if self.cfg.metrics_on_api { self.metrics_router() } else { Router::new() };
        Router::new()
            .route("/v1/models", get(models))
            .route("/v1/models/{*id}", get(model))
            .route("/v1/chat/completions", post(completion))
            .route("/v1/completions", post(completion))
            .route("/v1/embeddings", post(completion))
            .route("/v1/responses", post(completion))
            .route("/v1/rerank", post(completion))
            .route("/v1/systemone", post(completion))
            .route("/v1/audio/transcriptions", post(completion))
            .route("/v1/audio/translations", post(completion))
            .route("/healthz", get(|| async { "ok" }))
            .layer(DefaultBodyLimit::max(limit))
            .with_state(self.clone())
            .merge(api)
    }

    /// A model's queue, cached for a second.
    async fn queue(&self, model: &str) -> QueueInfo {
        if let Some((at, q)) = self.queue_cache.lock().expect("cache").get(model)
            && at.elapsed() < Duration::from_secs(1)
        {
            return *q;
        }
        let q = queue_info(&self.stream, model).await;
        self.queue_cache.lock().expect("cache").insert(model.to_string(), (Instant::now(), q));
        q
    }
}

/// An error in OpenAI's shape.
fn error(status: StatusCode, kind: &str, message: &str) -> Response {
    // OpenAI's codes where one fits; `code` and `param` are strings or null, and both required.
    let code = match status {
        StatusCode::UNAUTHORIZED => Some("invalid_api_key"),
        StatusCode::NOT_FOUND => Some("model_not_found"),
        StatusCode::TOO_MANY_REQUESTS => Some("rate_limit_exceeded"),
        _ => None,
    };
    let body = serde_json::json!({ "error": { "message": message, "type": kind, "param": null, "code": code } });
    (status, axum::Json(body)).into_response()
}

/// A System One answer names the clip its server encoded and caches: later questions that
/// name that clip go to the same server.
fn remember_clip(gw: &Gateway, model: &str, owner: Option<&str>, body: &[u8]) {
    let Some(worker) = owner else { return };
    let Some(clip) =
        serde_json::from_slice::<serde_json::Value>(body).ok().and_then(|v| v["clip"].as_str().map(str::to_string))
    else {
        return;
    };
    gw.affinity.put(affinity::clip_key(model, &clip), worker);
}

/// Where a request went, for the `x-clusfer-affinity` header and the metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Placement {
    /// Affinity is off, or the request has no key (embeddings, an empty chat).
    None,
    /// No instance known for its key yet (or that one is gone): the shared queue.
    New,
    /// Sent to the instance that answered its conversation last.
    Pinned,
    /// That instance did not take it in time, so it moved to the shared queue.
    Moved,
}

impl Placement {
    fn as_str(self) -> &'static str {
        match self {
            Placement::None => "none",
            Placement::New => "new",
            Placement::Pinned => "pinned",
            Placement::Moved => "moved",
        }
    }
}

/// One request from publishing to its last byte. However it ends, its pending entry goes;
/// if no answer came (the client went away, or the gateway gave up) the job is cancelled:
/// removed from the queue if no worker has it yet, stopped on the worker if one has.
struct Request {
    gw: Arc<Gateway>,
    id: String,
    key_id: String,
    model: String,
    started: Instant,
    /// The job's stream sequence, once queued.
    seq: Option<u64>,
    /// The object holding the request body, when it was too big for the message.
    body_object: Option<String>,
    /// The first worker to answer the job; anything from another one is a duplicate.
    owner: Option<String>,
    /// Duplicates already told to stop.
    cancelled: std::collections::HashSet<String>,
    /// The conversation key, for affinity.
    affinity_key: Option<u128>,
    /// Counted against its key's in-flight limit (and so released when it ends).
    counted: bool,
    placement: Placement,
    /// A whole reply or a stream's end arrived.
    answered: bool,
    /// Counted in the metrics.
    recorded: bool,
}

impl Request {
    /// Count the request and log its usage line; a success also teaches affinity.
    fn record(&mut self, status: u16, usage: Option<(u64, u64)>, engine_ms: u64, streamed: bool) {
        self.recorded = true;
        let worker = self.owner.clone().unwrap_or_default();
        self.gw.metrics.record(&self.key_id, &self.model, status, usage, self.started.elapsed());
        self.gw.metrics.placement(&self.model, self.placement.as_str());
        if (200..300).contains(&status)
            && let Some(key) = self.affinity_key
            && !worker.is_empty()
        {
            self.gw.affinity.put(key, &worker);
        }
        tracing::info!(
            target: "clusfer::usage",
            job = %self.id, key = %self.key_id, model = %self.model, status, worker, streamed,
            affinity = self.placement.as_str(),
            engine_ms, total_ms = self.started.elapsed().as_millis() as u64,
            prompt_tokens = usage.map(|u| u.0).unwrap_or(0), completion_tokens = usage.map(|u| u.1).unwrap_or(0),
            "request"
        );
    }

    /// `true` if `msg` is from the job's worker; a second worker running the same job is told
    /// to stop. The owner is the first worker to answer (a whole reply or a stream's start):
    /// a worker that took the job and handed it back for a retry never owned it.
    fn is_owners(&mut self, msg: &ReplyMsg) -> bool {
        let w = msg.worker();
        match &self.owner {
            None => {
                if !matches!(msg, ReplyMsg::Accepted { .. }) {
                    self.owner = Some(w.to_string());
                }
                true
            }
            Some(o) if o == w || w.is_empty() => true,
            Some(o) => {
                if self.cancelled.insert(w.to_string()) {
                    tracing::info!(job = %self.id, owner = %o, duplicate = w, "a second worker took the job; stopping it");
                    let (client, subject, worker) =
                        (self.gw.client.clone(), proto::cancel_subject(&self.id), w.to_string());
                    tokio::spawn(async move {
                        let _ = client.publish(subject, Bytes::from(worker)).await;
                    });
                }
                false
            }
        }
    }

    /// A pinned job nobody has taken goes to the shared queue. Deleting it from the stream
    /// first means a worker cannot be handed it at the same time; if the delete fails, a
    /// worker already has it.
    async fn move_to_shared(&mut self, job: &Job) -> bool {
        let Some(seq) = self.seq else { return false };
        if !matches!(self.gw.stream.delete_message(seq).await, Ok(true)) {
            return false;
        }
        let mut h = job.headers();
        h.insert(proto::header::NATS_MSG_ID, format!("{}-moved", job.id).as_str());
        let published =
            match self.gw.js.publish_with_headers(proto::job_subject(&self.model), h, job.body.clone()).await {
                Ok(ack) => ack.await.map_err(|e| e.to_string()),
                Err(e) => Err(e.to_string()),
            };
        match published {
            Ok(ack) => {
                self.seq = Some(ack.sequence);
                self.placement = Placement::Moved;
                tracing::debug!(job = %self.id, "its instance did not take it in time; moved to the shared queue");
                true
            }
            Err(e) => {
                tracing::warn!(job = %self.id, error = %e, "could not move the job to the shared queue");
                self.seq = None;
                false
            }
        }
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        self.gw.metrics.leave(&self.model);
        if self.counted {
            let mut per_key = self.gw.per_key.lock().expect("per_key");
            if let Some(n) = per_key.get_mut(&self.key_id) {
                *n = n.saturating_sub(1);
                if *n == 0 {
                    per_key.remove(&self.key_id);
                }
            }
        }
        self.gw.pending.lock().expect("pending").remove(&self.id);
        if let (Some(name), Some(store)) = (self.body_object.take(), self.gw.bodies.clone()) {
            tokio::spawn(async move { proto::bodies::delete(&store, &name).await });
        }
        if !self.recorded {
            // nginx's "client closed request".
            self.record(499, None, 0, false);
        }
        if self.answered {
            return;
        }
        let (gw, id, seq) = (self.gw.clone(), self.id.clone(), self.seq);
        tokio::spawn(async move {
            if let Some(seq) = seq {
                let _ = gw.stream.delete_message(seq).await;
            }
            let _ = gw.client.publish(proto::cancel_subject(&id), Bytes::new()).await;
            tracing::info!(job = %id, "cancelled: nobody is waiting for it");
        });
    }
}

fn reply_response(req: &Request, reply: Reply) -> Response {
    let status = StatusCode::from_u16(reply.status).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut resp = (status, reply.body).into_response();
    let h = resp.headers_mut();
    if let Ok(v) = HeaderValue::from_str(&reply.content_type) {
        h.insert(header::CONTENT_TYPE, v);
    }
    h.insert("x-clusfer-engine-ms", HeaderValue::from(reply.engine_ms));
    common_headers(h, req);
    resp
}

fn common_headers(h: &mut HeaderMap, req: &Request) {
    if let Some(Ok(v)) = req.owner.as_deref().map(HeaderValue::from_str) {
        h.insert("x-clusfer-worker", v);
    }
    h.insert("x-clusfer-job-id", HeaderValue::from_str(&req.id).expect("ulid is ascii"));
    h.insert("x-clusfer-affinity", HeaderValue::from_static(req.placement.as_str()));
}

/// An error event for a stream that broke off, in the shape OpenAI sends mid-stream.
fn error_event(message: &str) -> Bytes {
    let body =
        serde_json::json!({ "error": { "message": message, "type": "server_error", "param": null, "code": null } });
    Bytes::from(format!("data: {body}\n\n"))
}

/// What the response body stream needs between frames.
struct Streaming {
    rx: mpsc::UnboundedReceiver<ReplyMsg>,
    req: Request,
    next_seq: u64,
    status: u16,
    usage: metrics::SseUsage,
    done: bool,
}

impl Streaming {
    /// The next bytes for the client, or `None` once the stream is over.
    async fn next(&mut self) -> Option<Bytes> {
        if self.done {
            return None;
        }
        loop {
            let msg = match tokio::time::timeout(limits::STREAM_IDLE, self.rx.recv()).await {
                Ok(Some(m)) => m,
                Ok(None) => return self.fail("the reply stream closed"),
                Err(_) => return self.fail("the worker went silent mid-stream"),
            };
            if !self.req.is_owners(&msg) {
                continue;
            }
            let (seq, frame) = match msg {
                ReplyMsg::Frame { seq, frame, .. } => (seq, frame),
                ReplyMsg::Accepted { .. } => continue,
                ReplyMsg::Whole(_) => return self.fail("a whole reply arrived mid-stream"),
            };
            if seq != self.next_seq {
                return self.fail(&format!("lost part of the stream (frame {seq}, expected {})", self.next_seq));
            }
            self.next_seq += 1;
            match frame {
                Frame::Data(b) => {
                    self.usage.feed(&b);
                    return Some(b);
                }
                Frame::Ping => continue,
                Frame::Start { .. } => return self.fail("the stream started twice"),
                Frame::End { error, engine_ms } => {
                    self.done = true;
                    self.req.answered = true;
                    let status = if error.is_some() { 502 } else { self.status };
                    self.req.record(status, self.usage.get(), engine_ms, true);
                    return error.map(|e| error_event(&format!("the stream broke off: {e}")));
                }
            }
        }
    }

    fn fail(&mut self, message: &str) -> Option<Bytes> {
        tracing::warn!(job = %self.req.id, worker = ?self.req.owner, message, "stream failed");
        self.done = true;
        self.req.record(502, self.usage.get(), 0, true);
        Some(error_event(message))
    }
}

fn stream_response(status: u16, content_type: &str, state: Streaming) -> Response {
    let mut resp = Response::new(axum::body::Body::empty());
    common_headers(resp.headers_mut(), &state.req);
    let body = futures::stream::unfold(state, |mut s| async move {
        s.next().await.map(|b| (Ok::<_, std::convert::Infallible>(b), s))
    });
    *resp.body_mut() = axum::body::Body::from_stream(body);
    *resp.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::OK);
    let h = resp.headers_mut();
    if let Ok(v) = HeaderValue::from_str(content_type) {
        h.insert(header::CONTENT_TYPE, v);
    }
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    // Ask nginx-style proxies in front not to buffer the stream.
    h.insert("x-accel-buffering", HeaderValue::from_static("no"));
    resp
}

/// The `model` field of a multipart form.
async fn form_model(content_type: &str, body: &Bytes) -> Result<String, String> {
    let boundary = multer::parse_boundary(content_type).map_err(|e| format!("bad multipart body: {e}"))?;
    let chunk = body.clone();
    let mut form =
        multer::Multipart::new(futures::stream::once(async move { Ok::<_, std::io::Error>(chunk) }), boundary);
    while let Some(field) = form.next_field().await.map_err(|e| format!("bad multipart body: {e}"))? {
        if field.name() == Some("model") {
            return field.text().await.map(|t| t.trim().to_string()).map_err(|e| format!("bad multipart body: {e}"));
        }
    }
    Err("the form names no model".into())
}

async fn completion(State(gw): State<Arc<Gateway>>, uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
    let started = Instant::now();
    let Some(key_id) = gw.cfg.auth.check(&headers) else {
        return error(StatusCode::UNAUTHORIZED, "invalid_request_error", "missing or unknown API key");
    };
    // A JSON body, of which only the few fields routing needs are read (see `affinity::Head`),
    // or a multipart form (audio uploads) whose `model` field is all the gateway reads; either
    // way the body goes to the engine as it came.
    let content_type = headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("");
    let (model, head) = if content_type.starts_with("multipart/form-data") {
        match form_model(content_type, &body).await {
            Ok(model) => (Some(model), affinity::Head::default()),
            Err(e) => return error(StatusCode::BAD_REQUEST, "invalid_request_error", &e),
        }
    } else {
        match serde_json::from_slice::<affinity::Head>(&body) {
            Ok(h) => (h.model(), h),
            Err(e) => {
                return error(StatusCode::BAD_REQUEST, "invalid_request_error", &format!("body is not JSON: {e}"));
            }
        }
    };
    let Some(model) = model else {
        return error(StatusCode::BAD_REQUEST, "invalid_request_error", "the body names no model");
    };
    if proto::validate_model(&model).is_err() {
        return error(StatusCode::NOT_FOUND, "invalid_request_error", &format!("unknown model '{model}'"));
    }
    // Known while any worker has it registered, healthy or not: a model whose engines are
    // loading or restarting queues its requests rather than failing them.
    let instances = gw.instances();
    let summaries = registry::summarize(&instances);
    let Some(summary) = summaries.get(&model) else {
        return error(StatusCode::NOT_FOUND, "invalid_request_error", &format!("no worker serves model '{model}'"));
    };
    // Once the model's healthy instances have been probed, refuse what none of them answers
    // rather than queueing it.
    if let (Some(endpoints), Some(name)) = (&summary.endpoints, registry::endpoint_of(uri.path()))
        && !endpoints.contains(name)
    {
        let offered = endpoints.iter().cloned().collect::<Vec<_>>().join(", ");
        return error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            &format!("model '{model}' does not support {} (it offers: {offered})", uri.path()),
        );
    }
    let queue = gw.queue(&model).await;
    if queue.oldest_age.is_some_and(|age| age > gw.cfg.max_queue_age) {
        gw.metrics.record(&key_id, &model, 429, None, started.elapsed());
        let mut r = error(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", "the queue for this model is full");
        r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("30"));
        return r;
    }

    // Affinity: the instance that answered this conversation last, if it is still healthy.
    let affinity_key = if gw.cfg.affinity { affinity::key(&model, uri.path(), &headers, &head) } else { None };
    // A System One request that names a clip can only be answered where that clip is cached
    // (VideoJev's Cached inference), so it waits for its instance instead of moving on.
    let needs_its_instance = uri.path() == "/v1/systemone" && head.clip().is_some();
    let pinned = affinity_key.and_then(|k| gw.affinity.get(k)).filter(|w| {
        instances.iter().any(|i| {
            registry::model_of(i) == Some(model.as_str())
                && i.metadata.get(registry::meta::WORKER) == Some(w)
                && registry::is_healthy(i.status)
        })
    });
    let placement = match (&affinity_key, &pinned) {
        (None, _) => Placement::None,
        (Some(_), None) => Placement::New,
        (Some(_), Some(_)) => Placement::Pinned,
    };
    // Such a request skips the shared queue, so its instance's own queue is the one to check.
    if needs_its_instance
        && let Some(w) = &pinned
        && proto::queue::pinned_queue_info(&gw.stream, &model, w)
            .await
            .oldest_age
            .is_some_and(|age| age > gw.cfg.max_queue_age)
    {
        gw.metrics.record(&key_id, &model, 429, None, started.elapsed());
        let mut r =
            error(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", "the queue for this clip's instance is full");
        r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("30"));
        return r;
    }

    let id = ulid::Ulid::new().to_string();
    let job = Job {
        id: id.clone(),
        model: model.clone(),
        path: uri.path().to_string(),
        reply_to: proto::reply_subject(&gw.cfg.gateway_id, &id),
        deadline_ms: proto::now_ms() + gw.cfg.request_timeout.as_millis() as u64,
        content_type: headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("application/json")
            .to_string(),
        key_id: key_id.clone(),
        body,
        body_ref: None,
    };
    let mut job = job;
    let (tx, mut rx) = mpsc::unbounded_channel();
    gw.pending.lock().expect("pending").insert(id.clone(), tx);
    let mut req = Request {
        gw: gw.clone(),
        id: id.clone(),
        key_id,
        model: model.clone(),
        started,
        seq: None,
        body_object: None,
        owner: None,
        cancelled: Default::default(),
        affinity_key,
        placement,
        answered: false,
        recorded: false,
        counted: false,
    };
    gw.metrics.enter(&req.model);
    // Count it against its key: one key's batch job must not fill a model's queue for everyone.
    {
        let mut per_key = gw.per_key.lock().expect("per_key");
        let n = per_key.entry(req.key_id.clone()).or_default();
        if gw.cfg.key_max_in_flight > 0 && *n >= gw.cfg.key_max_in_flight {
            drop(per_key);
            // Nothing was queued: nothing to cancel, and the 429 is its record.
            (req.recorded, req.answered) = (true, true);
            gw.metrics.record(&req.key_id, &req.model, 429, None, req.started.elapsed());
            let mut r = error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                &format!("this API key already has {} requests in flight", gw.cfg.key_max_in_flight),
            );
            r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
            return r;
        }
        *n += 1;
        req.counted = true;
    }

    // A body too big for one message goes through the object store.
    if job.body.len() > gw.inline_limit {
        let name = proto::bodies::request_object(&id);
        let stored = match &gw.bodies {
            Some(store) => proto::bodies::put(store, &name, &job.body).await,
            None => Err("no object store".into()),
        };
        if let Err(e) = stored {
            tracing::warn!(job = %id, error = %e, "could not store a large body");
            req.record(503, None, 0, false);
            return error(StatusCode::SERVICE_UNAVAILABLE, "server_error", "could not queue the request");
        }
        req.body_object = Some(name.clone());
        job.body = Bytes::new();
        job.body_ref = Some(name);
    }
    let subject = match &pinned {
        Some(w) => proto::pin_subject(&model, &proto::pin_token(w)),
        None => proto::job_subject(&model),
    };
    let published = match gw.js.publish_with_headers(subject, job.headers(), job.body.clone()).await {
        Ok(ack) => ack.await.map_err(|e| e.to_string()),
        Err(e) => Err(e.to_string()),
    };
    match published {
        Ok(ack) => req.seq = Some(ack.sequence),
        Err(e) => {
            tracing::warn!(job = %id, error = %e, "could not queue the job");
            req.record(503, None, 0, false);
            return error(StatusCode::SERVICE_UNAVAILABLE, "server_error", "could not queue the request");
        }
    }

    // Wait a little past the deadline: a worker that dropped the job for lateness says so.
    let deadline = tokio::time::Instant::now() + gw.cfg.request_timeout + Duration::from_secs(2);
    let mut move_at =
        (pinned.is_some() && !needs_its_instance).then(|| tokio::time::Instant::now() + gw.cfg.affinity_wait);
    let first = loop {
        let wake = move_at.map_or(deadline, |m| m.min(deadline));
        match tokio::time::timeout_at(wake, rx.recv()).await {
            Ok(Some(msg)) => {
                if !req.is_owners(&msg) {
                    continue;
                }
                if matches!(msg, ReplyMsg::Accepted { .. }) {
                    move_at = None;
                    continue;
                }
                break Some(msg);
            }
            Ok(None) => break None,
            Err(_) if move_at.is_some_and(|m| m <= tokio::time::Instant::now()) => {
                move_at = None;
                req.move_to_shared(&job).await;
            }
            Err(_) => break None,
        }
    };
    let Some(first) = first else {
        req.record(504, None, 0, false);
        return error(StatusCode::GATEWAY_TIMEOUT, "timeout", "no reply before the deadline");
    };
    match first {
        ReplyMsg::Whole(mut reply) => {
            req.answered = true;
            if let Some(name) = reply.body_ref.take() {
                let fetched = match &gw.bodies {
                    Some(store) => {
                        let b = proto::bodies::get(store, &name).await;
                        proto::bodies::delete(store, &name).await;
                        b
                    }
                    None => Err("no object store".into()),
                };
                match fetched {
                    Ok(b) => reply.body = b,
                    Err(e) => {
                        tracing::warn!(job = %id, error = %e, "could not read a large reply");
                        req.record(502, None, reply.engine_ms, false);
                        return error(StatusCode::BAD_GATEWAY, "server_error", "could not read the reply");
                    }
                }
            }
            if gw.cfg.affinity && (200..300).contains(&reply.status) && uri.path() == "/v1/systemone" {
                remember_clip(&gw, &model, req.owner.as_deref(), &reply.body);
            }
            req.record(reply.status, metrics::usage(&reply.body), reply.engine_ms, false);
            reply_response(&req, reply)
        }
        ReplyMsg::Frame { seq: 0, frame: Frame::Start { status, content_type }, .. } => {
            let state = Streaming { rx, req, next_seq: 1, status, usage: metrics::SseUsage::default(), done: false };
            stream_response(status, &content_type, state)
        }
        ReplyMsg::Frame { seq, .. } => {
            req.record(502, None, 0, true);
            error(StatusCode::BAD_GATEWAY, "server_error", &format!("the reply began with frame {seq}, not its start"))
        }
        ReplyMsg::Accepted { .. } => unreachable!("handled above"),
    }
}

/// A model as `/v1/models` shows it: OpenAI's fields, the context length under the names
/// vLLM and OpenRouter use, and what the cluster has of it.
fn model_object(m: &ModelSummary) -> serde_json::Value {
    let mut o = serde_json::json!({
        "id": m.model,
        "object": "model",
        "created": 0,
        "owned_by": "clusfer",
        "capabilities": {
            "endpoints": m.endpoints,
            "features": m.features,
        },
        "clusfer": {
            "instances": m.instances,
            "healthy": m.healthy,
            "slots": m.slots,
            "sources": m.sources,
            "engines": m.engines,
            "accels": m.accels,
            "regions": m.regions,
        }
    });
    // vLLM's name for the model a LoRA adapter is served on.
    if let Some(base) = m.bases.first() {
        o["parent"] = base.clone().into();
    }
    if let Some(ctx) = m.context_length {
        o["max_model_len"] = ctx.into();
        o["context_length"] = ctx.into();
    }
    o
}

async fn models(State(gw): State<Arc<Gateway>>, headers: HeaderMap) -> Response {
    if gw.cfg.auth.check(&headers).is_none() {
        return error(StatusCode::UNAUTHORIZED, "invalid_request_error", "missing or unknown API key");
    }
    let data: Vec<_> = gw.model_summaries().values().filter(|m| m.healthy > 0).map(model_object).collect();
    axum::Json(serde_json::json!({ "object": "list", "data": data })).into_response()
}

async fn model(State(gw): State<Arc<Gateway>>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    if gw.cfg.auth.check(&headers).is_none() {
        return error(StatusCode::UNAUTHORIZED, "invalid_request_error", "missing or unknown API key");
    }
    match gw.model_summaries().get(&id).filter(|m| m.healthy > 0) {
        Some(m) => axum::Json(model_object(m)).into_response(),
        None => {
            error(StatusCode::NOT_FOUND, "invalid_request_error", &format!("no healthy worker serves model '{id}'"))
        }
    }
}

async fn metrics_text(State(gw): State<Arc<Gateway>>, headers: HeaderMap) -> Response {
    if let Some(token) = &gw.cfg.metrics_token {
        let given =
            headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer "));
        if given.map(|g| hash_key(g) != hash_key(token)).unwrap_or(true) {
            return (StatusCode::UNAUTHORIZED, "metrics need the metrics token\n").into_response();
        }
    }
    let mut models = Vec::new();
    for (name, s) in gw.model_summaries() {
        let q = gw.queue(&name).await;
        models.push(metrics::ModelState {
            model: name,
            instances: s.instances,
            healthy: s.healthy,
            slots: s.slots,
            waiting: q.waiting,
            running: q.running,
            oldest_seconds: q.oldest_age.unwrap_or_default().as_secs_f64(),
        });
    }
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], gw.metrics.render_with(&models)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_file() {
        let h = hash_key("secret");
        let auth = Auth::from_keys_file(&format!("# comment\nvidx-prod = {h}\n\n")).unwrap();
        let mut headers = HeaderMap::new();
        assert_eq!(auth.check(&headers), None);
        headers.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer secret"));
        assert_eq!(auth.check(&headers).as_deref(), Some("vidx-prod"));
        headers.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer nope"));
        assert_eq!(auth.check(&headers), None);
        assert!(Auth::from_keys_file("x = short").is_err());
        assert!(Auth::from_keys_file("# nothing").is_err());
    }

    #[test]
    fn open_auth_needs_no_key() {
        assert_eq!(Auth::Open.check(&HeaderMap::new()).as_deref(), Some(""));
    }
}
