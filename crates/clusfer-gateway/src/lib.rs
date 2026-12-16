//! The clusfer gateway: an OpenAI-compatible HTTP API in front of the job queue.
//!
//! Each request is checked (key, model, queue age), published as one job on
//! `jobs.<model>`, and answered with the reply a worker sends to this
//! gateway's reply subject. Bodies pass through untouched.
//!
//! Which models exist comes from the Lictor registry, where every worker registers each
//! engine instance it runs: `/v1/models` lists the models with at least one healthy instance.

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
use clusfer_proto::{self as proto, Job, Reply};
use futures::StreamExt;
use lictor_core::{Observer, RegistryConfig};
use lictor_types::{DiscoveryQuery, ServiceInstance};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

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
}

impl Config {
    pub fn new(gateway_id: impl Into<String>, auth: Auth) -> Self {
        Config {
            gateway_id: gateway_id.into(),
            auth,
            request_timeout: Duration::from_secs(300),
            max_queue_age: Duration::from_secs(120),
            max_body: 4 * 1024 * 1024,
            stream_replicas: 1,
            registry_namespace: registry::DEFAULT_NAMESPACE.into(),
            registry_buckets: registry::DEFAULT_BUCKET_PREFIX.into(),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum GatewayError {
    #[error("NATS: {0}")]
    Nats(String),
}

type Pending = Mutex<HashMap<String, oneshot::Sender<Reply>>>;

/// A running gateway. Build the HTTP routes with [`Gateway::router`].
pub struct Gateway {
    js: jetstream::Context,
    stream: Stream,
    cfg: Config,
    pending: Arc<Pending>,
    metrics: Metrics,
    /// Per model: when its queue was read, and what it held.
    queue_cache: Mutex<HashMap<String, (Instant, QueueInfo)>>,
    /// The registry catalog, once its buckets exist (the first worker creates them).
    observer: Arc<OnceLock<Observer>>,
}

impl Gateway {
    /// Create the stream if needed and start listening for replies.
    pub async fn start(client: async_nats::Client, cfg: Config) -> Result<Arc<Gateway>, GatewayError> {
        let js = jetstream::new(client.clone());
        let stream = js
            .get_or_create_stream(proto::stream_config(cfg.stream_replicas))
            .await
            .map_err(|e| GatewayError::Nats(e.to_string()))?;
        let mut replies = client
            .subscribe(proto::reply_wildcard(&cfg.gateway_id))
            .await
            .map_err(|e| GatewayError::Nats(e.to_string()))?;
        let pending: Arc<Pending> = Arc::default();
        let routes = pending.clone();
        tokio::spawn(async move {
            while let Some(msg) = replies.next().await {
                let Some(id) = proto::job_id_from_reply_subject(&msg.subject) else { continue };
                let reply = match Reply::decode(msg.headers.as_ref(), msg.payload) {
                    Ok(r) => r,
                    Err(e) => {
                        tracing::warn!(job = id, error = %e, "unreadable reply");
                        continue;
                    }
                };
                // A reply for a request that already gave up is dropped here.
                if let Some(tx) = routes.lock().expect("pending").remove(id) {
                    let _ = tx.send(reply);
                }
            }
        });
        let observer: Arc<OnceLock<Observer>> = Arc::default();
        let store: Arc<dyn lictor_store::Store> = Arc::new(lictor_store_nats::NatsStore::from_client(client));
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
            js,
            stream,
            cfg,
            pending,
            metrics: Metrics::default(),
            queue_cache: Mutex::default(),
            observer,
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

    /// The HTTP API.
    pub fn router(self: &Arc<Self>) -> Router {
        let limit = self.cfg.max_body;
        Router::new()
            .route("/v1/models", get(models))
            .route("/v1/models/{*id}", get(model))
            .route("/v1/chat/completions", post(completion))
            .route("/v1/completions", post(completion))
            .route("/v1/embeddings", post(completion))
            .route("/v1/responses", post(completion))
            .route("/v1/rerank", post(completion))
            .route("/metrics", get(metrics_text))
            .route("/healthz", get(|| async { "ok" }))
            .layer(DefaultBodyLimit::max(limit))
            .with_state(self.clone())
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
    let body = serde_json::json!({ "error": { "message": message, "type": kind, "code": status.as_u16() } });
    (status, axum::Json(body)).into_response()
}

#[derive(serde::Deserialize)]
struct RequestHead {
    model: Option<String>,
    #[serde(default)]
    stream: bool,
}

/// Removes a request's pending entry however the handler ends (including a dropped connection).
struct PendingGuard {
    pending: Arc<Pending>,
    id: String,
}

impl Drop for PendingGuard {
    fn drop(&mut self) {
        self.pending.lock().expect("pending").remove(&self.id);
    }
}

async fn completion(State(gw): State<Arc<Gateway>>, uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
    let started = Instant::now();
    let Some(key_id) = gw.cfg.auth.check(&headers) else {
        return error(StatusCode::UNAUTHORIZED, "invalid_request_error", "missing or unknown API key");
    };
    let head: RequestHead = match serde_json::from_slice(&body) {
        Ok(h) => h,
        Err(e) => return error(StatusCode::BAD_REQUEST, "invalid_request_error", &format!("body is not JSON: {e}")),
    };
    let Some(model) = head.model else {
        return error(StatusCode::BAD_REQUEST, "invalid_request_error", "the body names no model");
    };
    if head.stream {
        return error(StatusCode::BAD_REQUEST, "invalid_request_error", "\"stream\": true is not supported yet");
    }
    if proto::validate_model(&model).is_err() {
        return error(StatusCode::NOT_FOUND, "invalid_request_error", &format!("unknown model '{model}'"));
    }
    // Known while any worker has it registered, healthy or not: a model whose engines are
    // loading or restarting queues its requests rather than failing them.
    let summaries = gw.model_summaries();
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
    if queue.oldest_age > gw.cfg.max_queue_age {
        gw.metrics.record(&key_id, &model, 429, None, started.elapsed());
        let mut r = error(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", "the queue for this model is full");
        r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("30"));
        return r;
    }

    let id = ulid::Ulid::new().to_string();
    let job = Job {
        id: id.clone(),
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
    };
    let (tx, rx) = oneshot::channel();
    gw.pending.lock().expect("pending").insert(id.clone(), tx);
    let _guard = PendingGuard { pending: gw.pending.clone(), id: id.clone() };

    let published = match gw.js.publish_with_headers(proto::job_subject(&model), job.headers(), job.body.clone()).await
    {
        Ok(ack) => ack.await.map(|_| ()).map_err(|e| e.to_string()),
        Err(e) => Err(e.to_string()),
    };
    if let Err(e) = published {
        tracing::warn!(job = %id, error = %e, "could not queue the job");
        gw.metrics.record(&key_id, &model, 503, None, started.elapsed());
        return error(StatusCode::SERVICE_UNAVAILABLE, "server_error", "could not queue the request");
    }

    // Wait a little past the deadline: a worker that dropped the job for lateness says so.
    let reply = match tokio::time::timeout(gw.cfg.request_timeout + Duration::from_secs(2), rx).await {
        Ok(Ok(r)) => r,
        _ => {
            gw.metrics.record(&key_id, &model, 504, None, started.elapsed());
            return error(StatusCode::GATEWAY_TIMEOUT, "timeout", "no reply before the deadline");
        }
    };

    let usage = metrics::usage(&reply.body);
    gw.metrics.record(&key_id, &model, reply.status, usage, started.elapsed());
    tracing::info!(
        target: "clusfer::usage",
        job = %id, key = %key_id, model = %model, status = reply.status, worker = %reply.worker,
        engine_ms = reply.engine_ms, total_ms = started.elapsed().as_millis() as u64,
        prompt_tokens = usage.map(|u| u.0).unwrap_or(0), completion_tokens = usage.map(|u| u.1).unwrap_or(0),
        "request"
    );
    let status = StatusCode::from_u16(reply.status).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut resp = (status, reply.body).into_response();
    let h = resp.headers_mut();
    if let Ok(v) = HeaderValue::from_str(&reply.content_type) {
        h.insert(header::CONTENT_TYPE, v);
    }
    if let Ok(v) = HeaderValue::from_str(&reply.worker) {
        h.insert("x-clusfer-worker", v);
    }
    h.insert("x-clusfer-engine-ms", HeaderValue::from(reply.engine_ms));
    h.insert("x-clusfer-job-id", HeaderValue::from_str(&id).expect("ulid is ascii"));
    resp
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
            "engines": m.engines,
            "accels": m.accels,
            "regions": m.regions,
        }
    });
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

async fn metrics_text(State(gw): State<Arc<Gateway>>) -> Response {
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], gw.metrics.render()).into_response()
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
