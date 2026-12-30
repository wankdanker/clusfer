//! The clusfer wire protocol.
//!
//! A request becomes one JetStream message on `jobs.<model>` (any instance of the
//! model), or on `jobs.<model>.<pin>` (one instance, for session affinity). The
//! stream republishes each job's headers on `notify.<subject>`, which wakes idle
//! workers. The worker that takes a job says so ([`ReplyMsg::Accepted`]), then
//! answers on the job's reply subject with core-NATS messages: one [`Reply`] for
//! a whole answer, or a sequence of [`Frame`]s (start, data..., end) when the
//! engine streams (server-sent events). A gateway whose client went away
//! publishes on `cancel.<job id>` so the worker stops the engine.
//! The HTTP body passes through untouched in both directions; everything else
//! rides in headers. Every subject, header and stream setting is defined here
//! and nowhere else.

use async_nats::HeaderMap;
use async_nats::jetstream::{consumer, stream};
use bytes::Bytes;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub mod bodies;
pub mod deploy;
pub mod prom;
pub mod queue;
pub mod registry;

/// The work-queue stream that holds every queued job.
pub const STREAM: &str = "JOBS";
/// Subject prefix of jobs: `jobs.<model token>`.
pub const JOBS_PREFIX: &str = "jobs";
/// Subject prefix of replies: `replies.<gateway id>.<job id>`.
pub const REPLIES_PREFIX: &str = "replies";
/// Prefix the stream republishes each job's headers under: `notify.jobs.<model>[.<pin>]`.
pub const NOTIFY_PREFIX: &str = "notify";
/// Subject prefix of cancellations: `cancel.<job id>`.
pub const CANCEL_PREFIX: &str = "cancel";
/// Object store for bodies too large to go inline (see [`bodies`]).
pub const BODIES_BUCKET: &str = "bodies";

/// Job and reply header names.
pub mod header {
    /// Unique per request (a ULID); also sent as `Nats-Msg-Id` for de-duplication.
    pub const JOB_ID: &str = "Clusfer-Job-Id";
    /// The subject the worker sends the reply to.
    pub const REPLY_TO: &str = "Clusfer-Reply-To";
    /// The engine path to call, e.g. `/v1/chat/completions`.
    pub const PATH: &str = "Clusfer-Path";
    /// Unix milliseconds after which the job is not worth running.
    pub const DEADLINE: &str = "Clusfer-Deadline";
    /// The consumer's key id, for logs.
    pub const KEY_ID: &str = "Clusfer-Key-Id";
    /// The engine's HTTP status, on replies.
    pub const STATUS: &str = "Clusfer-Status";
    /// The worker instance that ran the job, on replies.
    pub const WORKER: &str = "Clusfer-Worker";
    /// Milliseconds spent in the engine, on replies.
    pub const ENGINE_MS: &str = "Clusfer-Engine-Ms";
    /// Passed through in both directions.
    pub const CONTENT_TYPE: &str = "Content-Type";
    /// On jobs and whole replies: the body is in the `bodies` object store under this name.
    pub const BODY_REF: &str = "Clusfer-Body-Ref";
    /// The public model name the request asked for (picks a LoRA adapter on engines that
    /// serve several names).
    pub const MODEL: &str = "Clusfer-Model";
    /// On streamed replies: `start`, `data`, `ping` or `end`; `accepted` when a worker takes
    /// a job. Absent on a whole [`Reply`](super::Reply).
    pub const FRAME: &str = "Clusfer-Frame";
    /// On streamed replies: 0 for `start`, then one more per frame, so a gap is noticed.
    pub const SEQ: &str = "Clusfer-Seq";
    /// JetStream's de-duplication header.
    pub const NATS_MSG_ID: &str = "Nats-Msg-Id";
}

/// Delivery and retry settings shared by the gateway and the workers.
pub mod limits {
    use std::time::Duration;
    /// A job whose worker went silent this long is delivered again.
    pub const ACK_WAIT: Duration = Duration::from_secs(60);
    /// How often a worker tells JetStream it is still working on a job (at most).
    pub const PROGRESS_EVERY: Duration = Duration::from_secs(15);

    /// The progress interval for an ack wait: a quarter of it, at most [`PROGRESS_EVERY`].
    pub fn progress_every(ack_wait: Duration) -> Duration {
        (ack_wait / 4).min(PROGRESS_EVERY).max(Duration::from_millis(100))
    }
    /// Deliveries before a job fails for good.
    pub const MAX_DELIVER: i64 = 3;
    /// Delay before a job that failed with a 5xx is offered again.
    pub const RETRY_DELAY: Duration = Duration::from_secs(5);
    /// A gateway that publishes twice within this window queues once.
    pub const DUPLICATE_WINDOW: Duration = Duration::from_secs(120);
    /// Jobs nobody picked up in this long are dropped by the stream.
    pub const MAX_AGE: Duration = Duration::from_secs(600);
    /// A worker streaming a reply sends a `ping` frame after this long without one.
    pub const PING_EVERY: Duration = Duration::from_secs(10);
    /// A gateway gives up on a stream after this long without a frame (the worker died).
    pub const STREAM_IDLE: Duration = Duration::from_secs(45);
    /// A worker gives up on an engine that sends nothing for this long mid-stream.
    pub const ENGINE_IDLE: Duration = Duration::from_secs(300);
    /// Pinned consumers nobody has pulled from in this long are removed by the server.
    pub const PIN_INACTIVE: Duration = Duration::from_secs(3600);
    /// An idle worker checks its queues this often even without a notification (a job
    /// offered again after a retry delay sends none).
    pub const IDLE_SWEEP: Duration = Duration::from_secs(2);
    /// Largest data frame; a bigger engine chunk is split (NATS's default payload limit is 1 MiB).
    pub const MAX_FRAME: usize = 256 * 1024;
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ProtoError {
    #[error(
        "invalid model name '{0}': use 1-128 letters, digits, '-', '_', '.' or '/' (not at either end, not two '/' in a row, no part that is '.' or '..')"
    )]
    InvalidModel(String),
    #[error("missing header {0}")]
    MissingHeader(&'static str),
    #[error("invalid header {0}: {1}")]
    InvalidHeader(&'static str, String),
}

/// Check a public model name. Names become subject tokens and consumer names (through
/// [`model_token`]). A `/` is allowed between parts, so an OpenRouter or Hugging Face name such
/// as `qwen/qwen3-8b` can be served as it is.
pub fn validate_model(model: &str) -> Result<(), ProtoError> {
    let ok = !model.is_empty()
        && model.len() <= 128
        && model.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/'))
        && !model.starts_with('/')
        && !model.ends_with('/')
        && !model.contains("//")
        && !model.split('/').any(|part| part == "." || part == "..");
    if ok { Ok(()) } else { Err(ProtoError::InvalidModel(model.to_string())) }
}

/// A model name as one subject token, also usable in a consumer name: `.` (a token separator
/// in NATS) becomes `~` and `/` (refused in consumer names) becomes `+`. Neither replacement
/// can appear in a name, so distinct names keep distinct tokens.
pub fn model_token(model: &str) -> String {
    model.replace('.', "~").replace('/', "+")
}

/// The subject jobs for `model` are published on.
pub fn job_subject(model: &str) -> String {
    format!("{JOBS_PREFIX}.{}", model_token(model))
}

/// The pin of an engine instance: a subject token derived from its unique worker name.
pub fn pin_token(worker: &str) -> String {
    format!("{:016x}", registry::fnv1a(worker.as_bytes()))
}

/// The subject jobs for one instance of `model` are published on.
pub fn pin_subject(model: &str, pin: &str) -> String {
    format!("{}.{pin}", job_subject(model))
}

/// The subject of jobs for `model` handed to its overflow instances by an instance that could
/// not fit them in its token budget in time. A pin is 16 hex digits, so it cannot be `handoff`.
pub fn handoff_subject(model: &str) -> String {
    format!("{}.handoff", job_subject(model))
}

/// The pull consumer the overflow instances of `model` share for its handoff queue.
pub fn handoff_consumer_config(model: &str, ack_wait: Duration) -> consumer::pull::Config {
    consumer::pull::Config {
        durable_name: Some(format!("o-{}", model_token(model))),
        filter_subject: handoff_subject(model),
        ..consumer_config(model, ack_wait)
    }
}

/// The pull consumer of one instance's own queue for `model`.
pub fn pin_consumer_name(model: &str, pin: &str) -> String {
    format!("p-{}-{pin}", model_token(model))
}

/// The subject the stream republishes a job's headers on.
pub fn notify_subject(job_subject: &str) -> String {
    format!("{NOTIFY_PREFIX}.{job_subject}")
}

/// The durable pull consumer every worker serving `model` shares.
pub fn consumer_name(model: &str) -> String {
    format!("w-{}", model_token(model))
}

/// The subject a gateway listens on for all its replies.
pub fn reply_wildcard(gateway_id: &str) -> String {
    format!("{REPLIES_PREFIX}.{gateway_id}.>")
}

/// The reply subject of one job.
pub fn reply_subject(gateway_id: &str, job_id: &str) -> String {
    format!("{REPLIES_PREFIX}.{gateway_id}.{job_id}")
}

/// The subject a gateway publishes on to stop a job whose client went away.
pub fn cancel_subject(job_id: &str) -> String {
    format!("{CANCEL_PREFIX}.{job_id}")
}

/// The job id at the end of a reply subject.
pub fn job_id_from_reply_subject(subject: &str) -> Option<&str> {
    subject.rsplit('.').next().filter(|s| !s.is_empty())
}

/// The `JOBS` stream: a replicated work queue, a job deleted once acknowledged.
pub fn stream_config(replicas: usize) -> stream::Config {
    stream::Config {
        name: STREAM.to_string(),
        subjects: vec![format!("{JOBS_PREFIX}.>")],
        retention: stream::RetentionPolicy::WorkQueue,
        storage: stream::StorageType::File,
        num_replicas: replicas.max(1),
        duplicate_window: limits::DUPLICATE_WINDOW,
        max_age: limits::MAX_AGE,
        republish: Some(republish()),
        ..Default::default()
    }
}

/// Each job's headers, republished on `notify.<subject>` to wake idle workers.
pub fn republish() -> stream::Republish {
    stream::Republish {
        source: format!("{JOBS_PREFIX}.>"),
        destination: format!("{NOTIFY_PREFIX}.{JOBS_PREFIX}.>"),
        headers_only: true,
    }
}

/// The shared pull consumer for one model. `ack_wait` is normally [`limits::ACK_WAIT`]; the
/// first worker to create the consumer sets it for everyone.
pub fn consumer_config(model: &str, ack_wait: Duration) -> consumer::pull::Config {
    consumer::pull::Config {
        durable_name: Some(consumer_name(model)),
        filter_subject: job_subject(model),
        ack_policy: consumer::AckPolicy::Explicit,
        ack_wait,
        max_deliver: limits::MAX_DELIVER,
        // Each worker limits itself to its own slots; this only caps the fleet.
        max_ack_pending: 100_000,
        ..Default::default()
    }
}

/// One instance's own queue for `model`. Removed by the server once unused for
/// [`limits::PIN_INACTIVE`].
pub fn pin_consumer_config(model: &str, pin: &str, ack_wait: Duration) -> consumer::pull::Config {
    consumer::pull::Config {
        durable_name: Some(pin_consumer_name(model, pin)),
        filter_subject: pin_subject(model, pin),
        inactive_threshold: limits::PIN_INACTIVE,
        ..consumer_config(model, ack_wait)
    }
}

/// Milliseconds since the Unix epoch.
pub fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// One queued request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Job {
    pub id: String,
    /// The public model name asked for (empty from gateways older than 0.2).
    pub model: String,
    pub path: String,
    pub reply_to: String,
    pub deadline_ms: u64,
    pub content_type: String,
    pub key_id: String,
    pub body: Bytes,
    /// Set when the body is in the object store (and `body` is empty).
    pub body_ref: Option<String>,
}

impl Job {
    /// Headers for publishing this job (the body goes as the payload).
    pub fn headers(&self) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(header::NATS_MSG_ID, self.id.as_str());
        h.insert(header::JOB_ID, self.id.as_str());
        h.insert(header::REPLY_TO, self.reply_to.as_str());
        h.insert(header::PATH, self.path.as_str());
        if !self.model.is_empty() {
            h.insert(header::MODEL, self.model.as_str());
        }
        h.insert(header::DEADLINE, self.deadline_ms.to_string().as_str());
        h.insert(header::CONTENT_TYPE, self.content_type.as_str());
        if !self.key_id.is_empty() {
            h.insert(header::KEY_ID, self.key_id.as_str());
        }
        if let Some(r) = &self.body_ref {
            h.insert(header::BODY_REF, r.as_str());
        }
        h
    }

    /// Read a job back from a message's headers and payload.
    pub fn decode(headers: Option<&HeaderMap>, body: Bytes) -> Result<Job, ProtoError> {
        let empty = HeaderMap::new();
        let h = headers.unwrap_or(&empty);
        let deadline = required(h, header::DEADLINE)?;
        let path = required(h, header::PATH)?;
        if !path.starts_with('/') {
            return Err(ProtoError::InvalidHeader(header::PATH, path));
        }
        Ok(Job {
            id: required(h, header::JOB_ID)?,
            model: optional(h, header::MODEL).unwrap_or_default(),
            reply_to: required(h, header::REPLY_TO)?,
            deadline_ms: deadline.parse().map_err(|_| ProtoError::InvalidHeader(header::DEADLINE, deadline))?,
            path,
            content_type: optional(h, header::CONTENT_TYPE).unwrap_or_else(|| "application/json".into()),
            key_id: optional(h, header::KEY_ID).unwrap_or_default(),
            body,
            body_ref: optional(h, header::BODY_REF),
        })
    }

    /// Time left before the deadline, or `None` once it has passed.
    pub fn remaining(&self) -> Option<Duration> {
        let now = now_ms();
        (self.deadline_ms > now).then(|| Duration::from_millis(self.deadline_ms - now))
    }
}

/// The answer to one job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reply {
    pub status: u16,
    pub content_type: String,
    pub worker: String,
    pub engine_ms: u64,
    pub body: Bytes,
    /// Set when the body is in the object store (and `body` is empty).
    pub body_ref: Option<String>,
}

impl Reply {
    /// A JSON error reply in the OpenAI error shape, made by clusfer rather than the engine
    /// (`param` and `code` are required there, as strings or null).
    pub fn error(status: u16, worker: &str, kind: &str, message: &str) -> Reply {
        let body =
            format!(r#"{{"error":{{"message":{},"type":"{kind}","param":null,"code":null}}}}"#, json_string(message));
        Reply {
            status,
            content_type: "application/json".into(),
            worker: worker.into(),
            engine_ms: 0,
            body: Bytes::from(body),
            body_ref: None,
        }
    }

    pub fn headers(&self) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(header::STATUS, self.status.to_string().as_str());
        h.insert(header::CONTENT_TYPE, self.content_type.as_str());
        h.insert(header::WORKER, self.worker.as_str());
        h.insert(header::ENGINE_MS, self.engine_ms.to_string().as_str());
        if let Some(r) = &self.body_ref {
            h.insert(header::BODY_REF, r.as_str());
        }
        h
    }

    pub fn decode(headers: Option<&HeaderMap>, body: Bytes) -> Result<Reply, ProtoError> {
        let empty = HeaderMap::new();
        let h = headers.unwrap_or(&empty);
        let status = required(h, header::STATUS)?;
        Ok(Reply {
            status: status.parse().map_err(|_| ProtoError::InvalidHeader(header::STATUS, status))?,
            content_type: optional(h, header::CONTENT_TYPE).unwrap_or_else(|| "application/json".into()),
            worker: optional(h, header::WORKER).unwrap_or_default(),
            engine_ms: optional(h, header::ENGINE_MS).and_then(|s| s.parse().ok()).unwrap_or(0),
            body,
            body_ref: optional(h, header::BODY_REF),
        })
    }
}

/// One message of a streamed reply. Frames of a job are published in order from one
/// connection, which core NATS keeps in order; [`header::SEQ`] catches any that are lost.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Frame {
    /// The engine accepted the request and is streaming: what the HTTP response starts with.
    Start { status: u16, content_type: String },
    /// Bytes of the body, passed through as the engine sent them.
    Data(Bytes),
    /// Nothing to send for a while; the worker is still there.
    Ping,
    /// The stream is over. `error` is set when it broke off (the engine failed or went idle).
    End { error: Option<String>, engine_ms: u64 },
}

impl Frame {
    /// Headers and payload for publishing this frame as number `seq` from `worker`.
    pub fn encode(&self, worker: &str, seq: u64) -> (HeaderMap, Bytes) {
        let mut h = HeaderMap::new();
        h.insert(header::SEQ, seq.to_string().as_str());
        h.insert(header::WORKER, worker);
        let (kind, body) = match self {
            Frame::Start { status, content_type } => {
                h.insert(header::STATUS, status.to_string().as_str());
                h.insert(header::CONTENT_TYPE, content_type.as_str());
                ("start", Bytes::new())
            }
            Frame::Data(b) => ("data", b.clone()),
            Frame::Ping => ("ping", Bytes::new()),
            Frame::End { error, engine_ms } => {
                h.insert(header::ENGINE_MS, engine_ms.to_string().as_str());
                ("end", error.clone().map(Bytes::from).unwrap_or_default())
            }
        };
        h.insert(header::FRAME, kind);
        (h, body)
    }
}

/// Whatever arrives on a reply subject.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplyMsg {
    /// A worker took the job (sent before it runs). Ends the wait on a pinned job.
    Accepted {
        worker: String,
    },
    Whole(Reply),
    Frame {
        worker: String,
        seq: u64,
        frame: Frame,
    },
}

/// Headers of the message a worker sends when it takes a job.
pub fn accepted_headers(worker: &str) -> HeaderMap {
    let mut h = HeaderMap::new();
    h.insert(header::FRAME, "accepted");
    h.insert(header::WORKER, worker);
    h
}

impl ReplyMsg {
    pub fn decode(headers: Option<&HeaderMap>, body: Bytes) -> Result<ReplyMsg, ProtoError> {
        let empty = HeaderMap::new();
        let h = headers.unwrap_or(&empty);
        let Some(kind) = optional(h, header::FRAME) else {
            return Reply::decode(headers, body).map(ReplyMsg::Whole);
        };
        let worker = optional(h, header::WORKER).unwrap_or_default();
        if kind == "accepted" {
            return Ok(ReplyMsg::Accepted { worker });
        }
        let seq = required(h, header::SEQ)?;
        let seq = seq.parse().map_err(|_| ProtoError::InvalidHeader(header::SEQ, seq))?;
        let frame = match kind.as_str() {
            "start" => {
                let status = required(h, header::STATUS)?;
                Frame::Start {
                    status: status.parse().map_err(|_| ProtoError::InvalidHeader(header::STATUS, status))?,
                    content_type: optional(h, header::CONTENT_TYPE).unwrap_or_else(|| "text/event-stream".into()),
                }
            }
            "data" => Frame::Data(body),
            "ping" => Frame::Ping,
            "end" => Frame::End {
                error: (!body.is_empty()).then(|| String::from_utf8_lossy(&body).into_owned()),
                engine_ms: optional(h, header::ENGINE_MS).and_then(|s| s.parse().ok()).unwrap_or(0),
            },
            _ => return Err(ProtoError::InvalidHeader(header::FRAME, kind)),
        };
        Ok(ReplyMsg::Frame { worker, seq, frame })
    }

    /// `true` for the last message a job sends.
    pub fn is_last(&self) -> bool {
        matches!(self, ReplyMsg::Whole(_) | ReplyMsg::Frame { frame: Frame::End { .. }, .. })
    }

    /// The worker that sent it.
    pub fn worker(&self) -> &str {
        match self {
            ReplyMsg::Accepted { worker } | ReplyMsg::Frame { worker, .. } => worker,
            ReplyMsg::Whole(r) => &r.worker,
        }
    }
}

fn optional(h: &HeaderMap, name: &str) -> Option<String> {
    h.get(name).map(|v| v.as_str().to_string()).filter(|s| !s.is_empty())
}

fn required(h: &HeaderMap, name: &'static str) -> Result<String, ProtoError> {
    optional(h, name).ok_or(ProtoError::MissingHeader(name))
}

/// A JSON string literal (quotes and escapes) without pulling in serde here.
pub fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_names() {
        assert!(validate_model("qwen4-35b-a3b").is_ok());
        assert!(validate_model("qwen3.5_small").is_ok());
        assert!(validate_model("").is_err());
        assert!(validate_model("a b").is_err());
        assert!(validate_model("a*").is_err());
        assert!(validate_model("a>").is_err());
        assert!(validate_model(&"x".repeat(129)).is_err());
        assert_eq!(job_subject("qwen3.5"), "jobs.qwen3~5");
        assert_eq!(consumer_name("qwen3.5"), "w-qwen3~5");
        assert!(validate_model("qwen/qwen3-8b").is_ok());
        assert!(validate_model("meta-llama/llama-3.1-8b-instruct").is_ok());
        for bad in ["/qwen", "qwen/", "qwen//x", "/", "..", ".", "a/../b", "./x", "x/.."] {
            assert!(validate_model(bad).is_err(), "{bad}");
        }
        assert_eq!(job_subject("qwen/qwen3.5-9b"), "jobs.qwen+qwen3~5-9b");
        assert_eq!(consumer_name("qwen/qwen3.5-9b"), "w-qwen+qwen3~5-9b");
        assert_eq!(pin_consumer_name("a/b", "00ff"), "p-a+b-00ff");
    }

    #[test]
    fn job_round_trip() {
        let job = Job {
            id: "01JF0000000000000000000000".into(),
            model: "qwen3.5".into(),
            path: "/v1/chat/completions".into(),
            reply_to: reply_subject("gw-a", "01JF0000000000000000000000"),
            deadline_ms: 1_800_000_000_000,
            content_type: "application/json".into(),
            key_id: "vidx".into(),
            body: Bytes::from_static(b"{}"),
            body_ref: Some("req-01JF".into()),
        };
        let back = Job::decode(Some(&job.headers()), job.body.clone()).unwrap();
        assert_eq!(back, job);
        assert_eq!(job_id_from_reply_subject(&job.reply_to), Some(job.id.as_str()));
    }

    #[test]
    fn job_rejects_bad_headers() {
        assert_eq!(Job::decode(None, Bytes::new()), Err(ProtoError::MissingHeader(header::DEADLINE)));
        let mut h = Job {
            id: "x".into(),
            model: String::new(),
            path: "v1/x".into(),
            reply_to: "r".into(),
            deadline_ms: 1,
            content_type: String::new(),
            key_id: String::new(),
            body: Bytes::new(),
            body_ref: None,
        }
        .headers();
        assert!(matches!(Job::decode(Some(&h), Bytes::new()), Err(ProtoError::InvalidHeader(header::PATH, _))));
        h.insert(header::PATH, "/v1/x");
        h.insert(header::DEADLINE, "soon");
        assert!(matches!(Job::decode(Some(&h), Bytes::new()), Err(ProtoError::InvalidHeader(header::DEADLINE, _))));
    }

    #[test]
    fn reply_round_trip_and_errors() {
        let r = Reply::error(502, "w1", "upstream_error", "engine said \"no\"\n");
        let back = Reply::decode(Some(&r.headers()), r.body.clone()).unwrap();
        assert_eq!(back, r);
        let v = std::str::from_utf8(&r.body).unwrap();
        assert_eq!(
            v,
            r#"{"error":{"message":"engine said \"no\"\n","type":"upstream_error","param":null,"code":null}}"#
        );
    }

    #[test]
    fn frames_round_trip() {
        let frames = [
            Frame::Start { status: 200, content_type: "text/event-stream".into() },
            Frame::Data(Bytes::from_static(b"data: {}\n\n")),
            Frame::Ping,
            Frame::End { error: None, engine_ms: 12 },
            Frame::End { error: Some("engine went quiet".into()), engine_ms: 3 },
        ];
        for (seq, f) in frames.into_iter().enumerate() {
            let (h, body) = f.encode("w/m/0", seq as u64);
            let back = ReplyMsg::decode(Some(&h), body).unwrap();
            assert_eq!(back.is_last(), matches!(f, Frame::End { .. }));
            assert_eq!(back.worker(), "w/m/0");
            assert_eq!(back, ReplyMsg::Frame { worker: "w/m/0".into(), seq: seq as u64, frame: f });
        }
        let acc = ReplyMsg::decode(Some(&accepted_headers("w/m/1")), Bytes::new()).unwrap();
        assert_eq!(acc, ReplyMsg::Accepted { worker: "w/m/1".into() });
        assert!(!acc.is_last());
        let r = Reply::error(400, "w", "bad", "no");
        let back = ReplyMsg::decode(Some(&r.headers()), r.body.clone()).unwrap();
        assert!(back.is_last());
        assert_eq!(back, ReplyMsg::Whole(r));
        assert_eq!(cancel_subject("01J"), "cancel.01J");
    }

    #[test]
    fn pins() {
        let pin = pin_token("host-a/qwen3.5/0");
        assert_eq!(pin.len(), 16);
        assert_eq!(pin, pin_token("host-a/qwen3.5/0"));
        assert_ne!(pin, pin_token("host-a/qwen3.5/1"));
        assert_eq!(pin_subject("qwen3.5", &pin), format!("jobs.qwen3~5.{pin}"));
        assert_eq!(pin_consumer_name("qwen3.5", &pin), format!("p-qwen3~5-{pin}"));
        assert_eq!(notify_subject(&pin_subject("m", "p")), "notify.jobs.m.p");
        let c = pin_consumer_config("m", "p", limits::ACK_WAIT);
        assert_eq!(c.filter_subject, "jobs.m.p");
        assert_eq!(c.inactive_threshold, limits::PIN_INACTIVE);
        assert_eq!(c.max_deliver, limits::MAX_DELIVER);
    }

    #[test]
    fn remaining_time() {
        let mut job = Job::decode(
            Some(&{
                let mut h = HeaderMap::new();
                h.insert(header::JOB_ID, "j");
                h.insert(header::REPLY_TO, "r");
                h.insert(header::PATH, "/p");
                h.insert(header::DEADLINE, "1");
                h
            }),
            Bytes::new(),
        )
        .unwrap();
        assert!(job.remaining().is_none());
        job.deadline_ms = now_ms() + 60_000;
        assert!(job.remaining().unwrap() > Duration::from_secs(50));
    }
}
