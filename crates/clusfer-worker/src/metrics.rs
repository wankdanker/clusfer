//! The worker's own Prometheus metrics, served at `/metrics` when `CLUSFER_METRICS_LISTEN`
//! is set: jobs by result and how long they ran, jobs in flight against slots, engine health
//! and restarts. Each engine's own metrics (llama.cpp's and vLLM's `/metrics`) are passed
//! through at `/engines/<instance>/metrics`.
//!
//! One registry per process: the pull loops and engine supervisors record into it.

use crate::pull::Outcome;
use clusfer_proto::prom::{Histogram, esc};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

#[derive(Default)]
struct State {
    /// Jobs by (instance, model, result).
    jobs: BTreeMap<(String, String, &'static str), u64>,
    /// Job durations by (instance, model).
    seconds: BTreeMap<(String, String), Histogram>,
    in_flight: BTreeMap<String, i64>,
    slots: BTreeMap<String, usize>,
    healthy: BTreeMap<String, bool>,
    /// Engine restarts by instance (`gpu-1/tiny/0`).
    restarts: BTreeMap<String, u64>,
    /// Each instance's engine root URL, for the pass-through.
    engines: BTreeMap<String, String>,
}

#[derive(Default)]
pub struct Metrics {
    state: Mutex<State>,
}

/// The process's registry.
pub fn global() -> &'static Metrics {
    static M: OnceLock<Metrics> = OnceLock::new();
    M.get_or_init(Metrics::default)
}

/// The `result` label of an outcome.
pub fn result(outcome: Outcome) -> &'static str {
    match outcome {
        Outcome::Replied(s) if s < 300 => "2xx",
        Outcome::Replied(s) if s < 500 => "4xx",
        Outcome::Replied(_) => "5xx",
        Outcome::Failed => "failed",
        Outcome::Retried => "retried",
        Outcome::Dropped => "dropped",
        Outcome::Cancelled => "cancelled",
        Outcome::HandedOff => "handed_off",
    }
}

impl Metrics {
    fn with<T>(&self, f: impl FnOnce(&mut State) -> T) -> T {
        f(&mut self.state.lock().expect("metrics"))
    }

    pub fn instance(&self, instance: &str, slots: usize) {
        self.with(|s| {
            s.slots.insert(instance.to_string(), slots);
            s.in_flight.entry(instance.to_string()).or_default();
        });
    }

    /// Forget an instance that was stopped (its counters stay, as counters should).
    pub fn forget(&self, instance: &str) {
        self.with(|s| {
            s.in_flight.remove(instance);
            s.slots.remove(instance);
            s.healthy.remove(instance);
            s.engines.remove(instance);
        });
    }

    pub fn engine(&self, instance: &str, base_url: &str) {
        self.with(|s| s.engines.insert(instance.to_string(), base_url.trim_end_matches('/').to_string()));
    }

    pub fn engine_url(&self, instance: &str) -> Option<String> {
        self.with(|s| s.engines.get(instance).cloned())
    }

    pub fn healthy(&self, instance: &str, healthy: bool) {
        self.with(|s| s.healthy.insert(instance.to_string(), healthy));
    }

    pub fn restarted(&self, label: &str) {
        self.with(|s| *s.restarts.entry(label.to_string()).or_default() += 1);
    }

    pub fn started(&self, instance: &str) {
        self.with(|s| *s.in_flight.entry(instance.to_string()).or_default() += 1);
    }

    pub fn finished(&self, instance: &str, model: &str, outcome: Outcome, elapsed: Duration) {
        self.with(|s| {
            *s.in_flight.entry(instance.to_string()).or_default() -= 1;
            *s.jobs.entry((instance.to_string(), model.to_string(), result(outcome))).or_default() += 1;
            s.seconds.entry((instance.to_string(), model.to_string())).or_default().observe(elapsed.as_secs_f64());
        })
    }

    pub fn render(&self) -> String {
        self.with(|s| {
            let mut out = String::new();
            out.push_str("# HELP clusfer_worker_jobs_total Jobs run, by result (2xx, 4xx, 5xx, failed, retried, dropped, cancelled, handed_off).\n");
            out.push_str("# TYPE clusfer_worker_jobs_total counter\n");
            for ((i, m, r), n) in &s.jobs {
                let _ = writeln!(
                    out,
                    "clusfer_worker_jobs_total{{instance=\"{}\",model=\"{}\",result=\"{r}\"}} {n}",
                    esc(i),
                    esc(m)
                );
            }
            out.push_str("# HELP clusfer_worker_job_seconds Time from taking a job to its outcome.\n");
            out.push_str("# TYPE clusfer_worker_job_seconds histogram\n");
            for ((i, m), h) in &s.seconds {
                h.render(&mut out, "clusfer_worker_job_seconds", &format!("instance=\"{}\",model=\"{}\"", esc(i), esc(m)));
            }
            out.push_str("# HELP clusfer_worker_jobs_in_flight Jobs running on an instance now.\n");
            out.push_str("# TYPE clusfer_worker_jobs_in_flight gauge\n");
            for (i, n) in &s.in_flight {
                let _ = writeln!(out, "clusfer_worker_jobs_in_flight{{instance=\"{}\"}} {n}", esc(i));
            }
            out.push_str("# HELP clusfer_worker_slots Jobs an instance runs at once.\n");
            out.push_str("# TYPE clusfer_worker_slots gauge\n");
            for (i, n) in &s.slots {
                let _ = writeln!(out, "clusfer_worker_slots{{instance=\"{}\"}} {n}", esc(i));
            }
            out.push_str("# HELP clusfer_worker_engine_healthy 1 while the instance's engine passes its health check.\n");
            out.push_str("# TYPE clusfer_worker_engine_healthy gauge\n");
            for (i, h) in &s.healthy {
                let _ = writeln!(out, "clusfer_worker_engine_healthy{{instance=\"{}\"}} {}", esc(i), u8::from(*h));
            }
            out.push_str("# HELP clusfer_worker_engine_restarts_total Engine processes restarted after exiting.\n");
            out.push_str("# TYPE clusfer_worker_engine_restarts_total counter\n");
            for (l, n) in &s.restarts {
                let _ = writeln!(out, "clusfer_worker_engine_restarts_total{{instance=\"{}\"}} {n}", esc(l));
            }
            out
        })
    }
}

/// Bind the metrics listener, so a taken port fails the worker's start.
pub async fn bind(addr: &str) -> Result<tokio::net::TcpListener, String> {
    tokio::net::TcpListener::bind(addr).await.map_err(|e| format!("metrics listener on {addr}: {e}"))
}

/// Serve `/metrics` and the engines' pass-through until `stop`.
/// With a `token`, both need `Authorization: Bearer <token>`.
pub async fn serve(
    listener: tokio::net::TcpListener,
    token: Option<String>,
    stop: tokio_util::sync::CancellationToken,
) -> Result<(), String> {
    use axum::extract::Path;
    use axum::http::{StatusCode, header};
    use axum::response::IntoResponse;
    use axum::routing::get;

    const TEXT: &str = "text/plain; version=0.0.4; charset=utf-8";
    async fn own() -> impl IntoResponse {
        ([(header::CONTENT_TYPE, TEXT)], global().render())
    }
    // `/engines/host/tiny/0/metrics`: the engine's own /metrics.
    async fn engine(Path(rest): Path<String>) -> axum::response::Response {
        let Some(instance) = rest.strip_suffix("/metrics") else {
            return StatusCode::NOT_FOUND.into_response();
        };
        let Some(base) = global().engine_url(instance) else {
            return (StatusCode::NOT_FOUND, format!("no instance {instance}\n")).into_response();
        };
        let resp =
            match reqwest::Client::new().get(format!("{base}/metrics")).timeout(Duration::from_secs(10)).send().await {
                Ok(r) => r,
                Err(e) => return (StatusCode::BAD_GATEWAY, format!("{e}\n")).into_response(),
            };
        let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        let ctype = resp.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or(TEXT).to_string();
        let body = resp.bytes().await.unwrap_or_default();
        (status, [(header::CONTENT_TYPE, ctype)], body).into_response()
    }
    let app = axum::Router::new().route("/metrics", get(own)).route("/engines/{*rest}", get(engine)).layer(
        axum::middleware::from_fn(move |req: axum::extract::Request, next: axum::middleware::Next| {
            let token = token.clone();
            async move {
                if let Some(t) = token {
                    let given = req.headers().get(header::AUTHORIZATION).and_then(|v| v.to_str().ok());
                    if !given.is_some_and(|g| same(g.strip_prefix("Bearer ").unwrap_or(""), &t)) {
                        return (StatusCode::UNAUTHORIZED, "metrics need the metrics token\n").into_response();
                    }
                }
                next.run(req).await
            }
        }),
    );
    tracing::info!(addr = %listener.local_addr().map(|a| a.to_string()).unwrap_or_default(), "serving metrics");
    axum::serve(listener, app)
        .with_graceful_shutdown(async move { stop.cancelled().await })
        .await
        .map_err(|e| e.to_string())
}

/// Compare two secrets without stopping at the first difference.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render() {
        let m = Metrics::default();
        m.instance("w/tiny/0", 4);
        m.healthy("w/tiny/0", true);
        m.started("w/tiny/0");
        m.started("w/tiny/0");
        m.finished("w/tiny/0", "tiny", Outcome::Replied(200), Duration::from_millis(300));
        m.restarted("w/tiny/0");
        let t = m.render();
        for line in [
            r#"clusfer_worker_jobs_total{instance="w/tiny/0",model="tiny",result="2xx"} 1"#,
            r#"clusfer_worker_job_seconds_bucket{instance="w/tiny/0",model="tiny",le="0.5"} 1"#,
            r#"clusfer_worker_jobs_in_flight{instance="w/tiny/0"} 1"#,
            r#"clusfer_worker_slots{instance="w/tiny/0"} 4"#,
            r#"clusfer_worker_engine_healthy{instance="w/tiny/0"} 1"#,
            r#"clusfer_worker_engine_restarts_total{instance="w/tiny/0"} 1"#,
        ] {
            assert!(t.contains(line), "missing {line}\n{t}");
        }
    }
}
