//! A token budget for an instance whose engine shares one KV cache among its slots
//! (llama.cpp with `--kv-unified`, `kv=shared`). When that cache fills up mid-generation,
//! llama.cpp fails every request in the batch, not only the newest. So an instance with
//! `tokens=N` starts a job only when its prompt, plus room for its answer, fits in what the
//! running jobs leave of N.
//!
//! A job that does not fit waits, its slot held, until it does. A job still waiting
//! `handoff-after` after it was queued, or that could never fit, goes to the model's handoff
//! queue, which only its overflow instances (`tier=overflow`)
//! read and take from at once. With no overflow instance, it waits for room until its
//! deadline (one that could never fit is refused with a 400).

use bytes::Bytes;
use clusfer_proto::Job;
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Room for the answer when a request does not say `max_tokens`.
pub const DEFAULT_RESERVE: u64 = 8192;
/// How long a job from the shared queue may wait (since it was queued) before it is handed
/// to an overflow instance.
pub const DEFAULT_HANDOFF_AFTER: Duration = Duration::from_secs(15);
/// Longest a count may take before the worker estimates instead.
const COUNT_TIMEOUT: Duration = Duration::from_secs(20);

/// One instance's token budget.
pub struct Budget {
    total: u64,
    reserve: u64,
    handoff_after: Duration,
    free: Arc<Semaphore>,
    /// The engine's base URL, for its tokenizer; `None` to estimate from the body's size.
    base: Option<String>,
    client: reqwest::Client,
}

impl std::fmt::Debug for Budget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Budget").field("total", &self.total).field("reserve", &self.reserve).finish()
    }
}

/// Tokens taken from a budget, given back when dropped.
pub struct Held(#[allow(dead_code)] OwnedSemaphorePermit);

impl Budget {
    /// `base`: a llama.cpp-compatible server whose `/apply-template` and `/tokenize` count
    /// prompts exactly.
    pub fn new(total: u64, reserve: u64, handoff_after: Duration, base: Option<String>) -> Budget {
        let permits = total.min(Semaphore::MAX_PERMITS as u64) as usize;
        Budget {
            total,
            reserve,
            handoff_after,
            free: Arc::new(Semaphore::new(permits)),
            base,
            client: reqwest::Client::builder().timeout(COUNT_TIMEOUT).build().expect("HTTP client"),
        }
    }

    pub fn total(&self) -> u64 {
        self.total
    }

    pub fn handoff_after(&self) -> Duration {
        self.handoff_after
    }

    /// Tokens free right now.
    pub fn available(&self) -> u64 {
        self.free.available_permits() as u64
    }

    /// Wait for `cost` tokens (at most the total). Waiters are served in order, so a big job
    /// is not passed over forever by smaller ones behind it.
    pub async fn take(&self, cost: u64) -> Held {
        let n = cost.min(self.total).min(u32::MAX as u64) as u32;
        Held(self.free.clone().acquire_many_owned(n).await.expect("budget semaphore open"))
    }

    /// What a job needs: its prompt's tokens, plus its `max_tokens` (or the reserve) for the
    /// answer on chat and completions.
    pub async fn cost(&self, job: &Job) -> u64 {
        let body: Value = serde_json::from_slice(&job.body).unwrap_or(Value::Null);
        let answer = match job.path.as_str() {
            "/v1/chat/completions" | "/v1/completions" | "/v1/responses" => {
                ["max_completion_tokens", "max_tokens", "max_output_tokens"]
                    .iter()
                    .find_map(|k| body.get(*k).and_then(Value::as_u64))
                    .unwrap_or(self.reserve)
            }
            _ => 0,
        };
        let prompt = match self.count(job, &body).await {
            Ok(n) => n,
            Err(e) => {
                let n = estimate(&job.body);
                tracing::warn!(job = %job.id, error = %e, estimate = n, "could not count the prompt; estimating from its size");
                n
            }
        };
        prompt + answer
    }

    async fn count(&self, job: &Job, body: &Value) -> Result<u64, String> {
        let Some(base) = &self.base else { return Ok(estimate(&job.body)) };
        let text = match job.path.as_str() {
            "/v1/chat/completions" => {
                // The prompt as the model sees it: the chat template applied to the messages.
                let v: Value = self.post(&format!("{base}/apply-template"), job.body.clone()).await?;
                v["prompt"].as_str().ok_or("no prompt from /apply-template")?.to_string()
            }
            "/v1/completions" => match &body["prompt"] {
                Value::String(s) => s.clone(),
                Value::Array(a) if a.iter().all(Value::is_number) => return Ok(a.len() as u64),
                Value::Array(a) => a.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("\n"),
                _ => return Ok(estimate(&job.body)),
            },
            _ => return Ok(estimate(&job.body)),
        };
        let req = serde_json::json!({"content": text, "add_special": true});
        let v: Value = self.post(&format!("{base}/tokenize"), Bytes::from(req.to_string())).await?;
        v["tokens"].as_array().map(|t| t.len() as u64).ok_or_else(|| "no tokens from /tokenize".into())
    }

    async fn post(&self, url: &str, body: Bytes) -> Result<Value, String> {
        let resp = self
            .client
            .post(url)
            .header("content-type", "application/json")
            .body(body)
            .send()
            .await
            .map_err(|e| format!("{url}: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("{url}: {}", resp.status()));
        }
        resp.json().await.map_err(|e| format!("{url}: {e}"))
    }
}

/// A guess at a body's tokens: about three bytes each, on the high side for English text so
/// that a guess errs toward waiting rather than overfilling the cache.
pub fn estimate(body: &[u8]) -> u64 {
    (body.len() as u64).div_ceil(3)
}

/// The budget a spec asks for: `tokens=`, else, with `kv=shared`, the shared context.
/// `context` is what the engine was started with (llama.cpp's `--ctx-size`), if known.
pub fn from_spec(
    spec: &crate::spec::ModelSpec,
    context: Option<u64>,
    base: Option<String>,
) -> Result<Option<Budget>, String> {
    let name = &spec.name;
    let shared = match spec.get("kv") {
        None | Some("split") => false,
        Some("shared") => true,
        Some(v) => return Err(format!("model '{name}': kv= is shared or split, not '{v}'")),
    };
    let total = match (spec.count("tokens")?, shared) {
        (Some(t), _) => t as u64,
        (None, true) => context.ok_or_else(|| format!("model '{name}': kv=shared needs tokens="))?,
        (None, false) => {
            for k in ["reserve", "handoff-after"] {
                if spec.get(k).is_some() {
                    return Err(format!("model '{name}': {k}= needs tokens= or kv=shared"));
                }
            }
            return Ok(None);
        }
    };
    let reserve = spec.count("reserve")?.map(|n| n as u64).unwrap_or(DEFAULT_RESERVE);
    let handoff_after = match spec.get("handoff-after") {
        Some(v) => crate::overflow::parse_duration(v).map_err(|e| format!("model '{name}': handoff-after: {e}"))?,
        None => DEFAULT_HANDOFF_AFTER,
    };
    Ok(Some(Budget::new(total, reserve, handoff_after, base)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::post;

    fn job(path: &str, body: &str) -> Job {
        Job {
            id: "j".into(),
            model: "m".into(),
            path: path.into(),
            reply_to: "r".into(),
            deadline_ms: clusfer_proto::now_ms() + 10_000,
            content_type: "application/json".into(),
            key_id: String::new(),
            body: Bytes::from(body.to_string()),
            body_ref: None,
        }
    }

    /// A tokenizer that counts words, and a template that adds two.
    async fn llama() -> String {
        let app = axum::Router::new()
            .route(
                "/apply-template",
                post(|b: Bytes| async move {
                    let v: Value = serde_json::from_slice(&b).unwrap();
                    let text: Vec<&str> =
                        v["messages"].as_array().unwrap().iter().filter_map(|m| m["content"].as_str()).collect();
                    axum::Json(serde_json::json!({"prompt": format!("<s> {} </s>", text.join(" "))}))
                }),
            )
            .route(
                "/tokenize",
                post(|b: Bytes| async move {
                    let v: Value = serde_json::from_slice(&b).unwrap();
                    let n = v["content"].as_str().unwrap().split_whitespace().count();
                    axum::Json(serde_json::json!({"tokens": vec![1; n]}))
                }),
            );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        url
    }

    #[tokio::test]
    async fn prompts_are_counted_with_the_engines_tokenizer() {
        crate::install_crypto();
        let b = Budget::new(1000, 100, DEFAULT_HANDOFF_AFTER, Some(llama().await));
        let chat = job("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"one two three"}]}"#);
        assert_eq!(b.cost(&chat).await, 5 + 100, "template, prompt and the reserve");
        let chat = job("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"a b"}],"max_tokens":7}"#);
        assert_eq!(b.cost(&chat).await, 4 + 7);
        assert_eq!(b.cost(&job("/v1/completions", r#"{"prompt":[1,2,3],"max_completion_tokens":2}"#)).await, 5);
        assert_eq!(b.cost(&job("/v1/embeddings", r#"{"input":"abcdef"}"#)).await, estimate(br#"{"input":"abcdef"}"#));
        let down = Budget::new(1000, 0, DEFAULT_HANDOFF_AFTER, Some("http://127.0.0.1:9".into()));
        let body = r#"{"messages":[{"role":"user","content":"x"}]}"#;
        assert_eq!(down.cost(&job("/v1/chat/completions", body)).await, estimate(body.as_bytes()), "estimated");
    }

    #[tokio::test]
    async fn tokens_are_held_until_dropped_and_waiters_go_in_order() {
        crate::install_crypto();
        let b = Arc::new(Budget::new(100, 0, DEFAULT_HANDOFF_AFTER, None));
        let first = b.take(70).await;
        assert_eq!(b.available(), 30);
        let (b2, b3) = (b.clone(), b.clone());
        let big = tokio::spawn(async move { b2.take(60).await });
        tokio::task::yield_now().await;
        let small = tokio::spawn(async move { b3.take(10).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!big.is_finished() && !small.is_finished(), "the small one waits behind the big one");
        drop(first);
        let big = big.await.unwrap();
        let small = small.await.unwrap();
        assert_eq!(b.available(), 30);
        drop((big, small));
        let _all = b.take(5000).await; // more than the total takes the whole budget
        assert_eq!(b.available(), 0);
    }

    #[test]
    fn specs_ask_for_a_budget() {
        crate::install_crypto();
        let p = |s: &str| crate::spec::parse(s).unwrap();
        assert!(from_spec(&p("m=x"), Some(4096), None).unwrap().is_none());
        let b = from_spec(&p("m=x,kv=shared"), Some(262_144), None).unwrap().unwrap();
        assert_eq!((b.total, b.reserve, b.handoff_after), (262_144, DEFAULT_RESERVE, DEFAULT_HANDOFF_AFTER));
        let b = from_spec(&p("m=x,tokens=1000,reserve=50,handoff-after=5s"), None, None).unwrap().unwrap();
        assert_eq!((b.total, b.reserve, b.handoff_after), (1000, 50, Duration::from_secs(5)));
        assert!(from_spec(&p("m=x,kv=both"), None, None).unwrap_err().contains("kv="));
        assert!(from_spec(&p("m=x,kv=shared"), None, None).unwrap_err().contains("tokens="));
        assert!(from_spec(&p("m=x,reserve=5"), None, None).unwrap_err().contains("needs tokens"));
    }
}
