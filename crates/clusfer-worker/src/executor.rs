//! What runs a job. The pull loop knows nothing about engines: it hands each
//! job to an [`Executor`] and maps the outcome to a reply, an ack or a retry.

use clusfer_proto::{Job, Reply};
use futures::future::BoxFuture;
use std::time::{Duration, Instant};

/// Why a job could not produce a reply.
#[derive(Debug, thiserror::Error)]
pub enum ExecError {
    /// Worth running again, perhaps elsewhere: the engine is unreachable or broke mid-call.
    #[error("{0}")]
    Retryable(String),
    /// The deadline passed while the job was running.
    #[error("deadline passed")]
    Deadline,
}

/// Runs one job and produces its reply. A reply with a 5xx status is retried
/// by the pull loop like an [`ExecError::Retryable`].
pub trait Executor: Send + Sync + 'static {
    fn run<'a>(&'a self, job: &'a Job, worker: &'a str) -> BoxFuture<'a, Result<Reply, ExecError>>;
}

/// Forwards a job's body to an OpenAI-compatible server on localhost.
pub struct HttpEngine {
    base: String,
    client: reqwest::Client,
}

impl HttpEngine {
    /// `base` is the engine's root URL, such as `http://127.0.0.1:8000`.
    pub fn new(base: impl Into<String>) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .pool_idle_timeout(Duration::from_secs(30))
            .build()
            .expect("HTTP client");
        HttpEngine { base: base.into().trim_end_matches('/').to_string(), client }
    }

    pub fn base(&self) -> &str {
        &self.base
    }
}

impl Executor for HttpEngine {
    fn run<'a>(&'a self, job: &'a Job, worker: &'a str) -> BoxFuture<'a, Result<Reply, ExecError>> {
        Box::pin(async move {
            let timeout = job.remaining().ok_or(ExecError::Deadline)?;
            let started = Instant::now();
            let req = self
                .client
                .post(format!("{}{}", self.base, job.path))
                .header("content-type", &job.content_type)
                .body(job.body.clone())
                .timeout(timeout);
            let resp = req.send().await.map_err(classify)?;
            let status = resp.status().as_u16();
            let content_type = resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/json")
                .to_string();
            let body = resp.bytes().await.map_err(classify)?;
            Ok(Reply {
                status,
                content_type,
                worker: worker.to_string(),
                engine_ms: started.elapsed().as_millis() as u64,
                body,
            })
        })
    }
}

/// The request timeout is the job's remaining time, so a timeout after connecting is the deadline;
/// a failed connect (including a connect timeout) is the engine being unreachable.
fn classify(e: reqwest::Error) -> ExecError {
    if e.is_timeout() && !e.is_connect() {
        ExecError::Deadline
    } else {
        ExecError::Retryable(format!("engine request failed: {e}"))
    }
}
