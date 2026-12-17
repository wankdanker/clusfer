//! What runs a job. The pull loop knows nothing about engines: it hands each
//! job to an [`Executor`] and maps the outcome to a reply, an ack or a retry.

use bytes::Bytes;
use clusfer_proto::{Job, Reply};
use futures::StreamExt;
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use std::collections::HashMap;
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

/// What an engine answered: a whole body, or a stream it is still sending.
pub struct Response {
    pub status: u16,
    pub content_type: String,
    pub body: Body,
    /// When the request was sent, for timing.
    pub started: Instant,
}

pub enum Body {
    Whole(Bytes),
    /// Chunks as the engine sends them (server-sent events). Dropping it closes the
    /// connection, which makes the engine stop generating.
    Stream(BoxStream<'static, Result<Bytes, ExecError>>),
}

impl Response {
    /// The whole answer as a reply (a stream is read to its end).
    pub async fn into_reply(self, worker: &str) -> Result<Reply, ExecError> {
        let body = match self.body {
            Body::Whole(b) => b,
            Body::Stream(mut s) => {
                let mut all = Vec::new();
                while let Some(chunk) = s.next().await {
                    all.extend_from_slice(&chunk?);
                }
                Bytes::from(all)
            }
        };
        Ok(Reply {
            status: self.status,
            content_type: self.content_type,
            worker: worker.to_string(),
            engine_ms: self.started.elapsed().as_millis() as u64,
            body,
            body_ref: None,
        })
    }
}

/// Runs one job. A response with a 5xx status is retried by the pull loop like an
/// [`ExecError::Retryable`].
pub trait Executor: Send + Sync + 'static {
    fn run<'a>(&'a self, job: &'a Job) -> BoxFuture<'a, Result<Response, ExecError>>;
}

const TRANSLATIONS: &str = "/v1/audio/translations";

/// Forwards a job's body to an OpenAI-compatible server on localhost.
pub struct HttpEngine {
    base: String,
    client: reqwest::Client,
    /// Fields added to the body of a request for these model names (llama.cpp's per-request
    /// LoRA selection).
    adapters: HashMap<String, serde_json::Value>,
    /// whisper.cpp serves one path: translations go there with `translate=true` in the form.
    translate_at: Option<String>,
}

impl HttpEngine {
    /// `base` is the engine's root URL, such as `http://127.0.0.1:8000`.
    pub fn new(base: impl Into<String>) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .pool_idle_timeout(Duration::from_secs(30))
            .build()
            .expect("HTTP client");
        HttpEngine {
            base: base.into().trim_end_matches('/').to_string(),
            client,
            adapters: HashMap::new(),
            translate_at: None,
        }
    }

    /// Add `fields` (a JSON object) to the body of every request for the model name it is keyed by.
    pub fn with_adapters(mut self, adapters: HashMap<String, serde_json::Value>) -> Self {
        self.adapters = adapters;
        self
    }

    /// Send `/v1/audio/translations` jobs to `path` with a `translate=true` form field
    /// (for servers, like whisper.cpp's, that translate on a flag instead of a path).
    pub fn with_translate_at(mut self, path: impl Into<String>) -> Self {
        self.translate_at = Some(path.into());
        self
    }

    /// Where to send a job, and its body.
    fn request(&self, job: &Job) -> (String, Bytes) {
        if let Some(path) = &self.translate_at
            && job.path == TRANSLATIONS
            && let Ok(boundary) = multer::parse_boundary(&job.content_type)
        {
            let mut body =
                format!("--{boundary}\r\nContent-Disposition: form-data; name=\"translate\"\r\n\r\ntrue\r\n")
                    .into_bytes();
            body.extend_from_slice(&job.body);
            return (path.clone(), Bytes::from(body));
        }
        (job.path.clone(), self.body(job))
    }

    /// The body to send: the job's, with its model's adapter fields added.
    fn body(&self, job: &Job) -> Bytes {
        if self.adapters.is_empty() {
            return job.body.clone();
        }
        let Ok(mut value) = serde_json::from_slice::<serde_json::Value>(&job.body) else {
            return job.body.clone();
        };
        let model = match job.model.as_str() {
            "" => value["model"].as_str().unwrap_or("").to_string(),
            m => m.to_string(),
        };
        match (self.adapters.get(&model), value.as_object_mut()) {
            (Some(serde_json::Value::Object(fields)), Some(body)) => {
                for (k, v) in fields {
                    body.insert(k.clone(), v.clone());
                }
                Bytes::from(serde_json::to_vec(&value).unwrap_or_else(|_| job.body.to_vec()))
            }
            _ => job.body.clone(),
        }
    }

    pub fn base(&self) -> &str {
        &self.base
    }
}

impl Executor for HttpEngine {
    fn run<'a>(&'a self, job: &'a Job) -> BoxFuture<'a, Result<Response, ExecError>> {
        Box::pin(async move {
            let timeout = job.remaining().ok_or(ExecError::Deadline)?;
            let started = Instant::now();
            let (path, body) = self.request(job);
            let req =
                self.client.post(format!("{}{path}", self.base)).header("content-type", &job.content_type).body(body);
            // The deadline covers waiting for the engine to answer. A whole body must also
            // arrive by then; a stream, once started, runs as long as the engine keeps sending.
            let resp = match tokio::time::timeout(timeout, req.send()).await {
                Err(_) => return Err(ExecError::Deadline),
                Ok(r) => r.map_err(classify)?,
            };
            let status = resp.status().as_u16();
            let content_type = resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/json")
                .to_string();
            let streaming = resp.status().is_success() && content_type.starts_with("text/event-stream");
            let body = if streaming {
                Body::Stream(resp.bytes_stream().map(|r| r.map_err(classify)).boxed())
            } else {
                let left = job.remaining().ok_or(ExecError::Deadline)?;
                match tokio::time::timeout(left, resp.bytes()).await {
                    Err(_) => return Err(ExecError::Deadline),
                    Ok(b) => Body::Whole(b.map_err(classify)?),
                }
            };
            Ok(Response { status, content_type, body, started })
        })
    }
}

/// A failure talking to the engine is worth retrying elsewhere.
fn classify(e: reqwest::Error) -> ExecError {
    ExecError::Retryable(format!("engine request failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(model: &str, body: &str) -> Job {
        Job {
            id: "j".into(),
            model: model.into(),
            path: "/v1/chat/completions".into(),
            reply_to: "r".into(),
            deadline_ms: 0,
            content_type: "application/json".into(),
            key_id: String::new(),
            body: Bytes::from(body.to_string()),
            body_ref: None,
        }
    }

    #[test]
    fn adapter_fields_go_on_their_models_requests() {
        let e = HttpEngine::new("http://x").with_adapters(HashMap::from([(
            "sql".to_string(),
            serde_json::json!({"lora": [{"id": 0, "scale": 1.0}]}),
        )]));
        let body = |j: &Job| serde_json::from_slice::<serde_json::Value>(&e.body(j)).unwrap();
        let b = body(&job("sql", r#"{"model":"sql","messages":[]}"#));
        assert_eq!(b["lora"][0]["id"], 0);
        assert_eq!(b["model"], "sql");
        // Without the header (an older gateway), the body's model decides.
        assert_eq!(body(&job("", r#"{"model":"sql"}"#))["lora"][0]["scale"], 1.0);
        let other = job("other", r#"{"model":"other"}"#);
        assert_eq!(e.body(&other), other.body, "a name without fields passes untouched");
    }

    #[test]
    fn translations_become_a_form_flag_where_the_server_wants_one() {
        let form = "--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nstt\r\n--b--\r\n";
        let mut j = job("stt", form);
        j.content_type = "multipart/form-data; boundary=b".into();
        j.path = TRANSLATIONS.into();
        let plain = HttpEngine::new("http://x");
        assert_eq!(plain.request(&j), (TRANSLATIONS.to_string(), j.body.clone()));
        let e = HttpEngine::new("http://x").with_translate_at("/v1/audio/transcriptions");
        let (path, body) = e.request(&j);
        assert_eq!(path, "/v1/audio/transcriptions");
        let body = String::from_utf8(body.to_vec()).unwrap();
        assert!(
            body.starts_with("--b\r\nContent-Disposition: form-data; name=\"translate\"\r\n\r\ntrue\r\n--b\r\n"),
            "{body}"
        );
        j.path = "/v1/audio/transcriptions".into();
        assert_eq!(e.request(&j).1, j.body, "transcriptions pass untouched");
    }
}
