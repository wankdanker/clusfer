//! Per key and model counters, served as Prometheus text at `/metrics`.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::Mutex;
use std::time::Duration;

use clusfer_proto::prom::{Histogram, esc};

#[derive(Default, Clone, Copy)]
struct Counts {
    requests: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    seconds: f64,
}

#[derive(Default)]
pub struct Metrics {
    by: Mutex<BTreeMap<(String, String, u16), Counts>>,
    /// Requests per model and affinity placement (none, new, pinned, moved).
    placements: Mutex<BTreeMap<(String, &'static str), u64>>,
    /// Request durations per model.
    seconds: Mutex<BTreeMap<String, Histogram>>,
    /// Requests per model being answered now.
    in_flight: Mutex<BTreeMap<String, i64>>,
}

/// A gauge: name, help, and its value for a model.
type Gauge = (&'static str, &'static str, fn(&ModelState) -> String);

/// A model's registry and queue state, for the gauges.
pub struct ModelState {
    pub model: String,
    pub instances: usize,
    pub healthy: usize,
    pub slots: usize,
    pub waiting: u64,
    pub running: u64,
    pub oldest_seconds: f64,
}

impl Metrics {
    pub fn record(&self, key: &str, model: &str, status: u16, usage: Option<(u64, u64)>, elapsed: Duration) {
        self.seconds.lock().expect("metrics").entry(model.to_string()).or_default().observe(elapsed.as_secs_f64());
        let mut by = self.by.lock().expect("metrics");
        let c = by.entry((key.to_string(), model.to_string(), status)).or_default();
        c.requests += 1;
        c.seconds += elapsed.as_secs_f64();
        if let Some((p, q)) = usage {
            c.prompt_tokens += p;
            c.completion_tokens += q;
        }
    }

    pub fn enter(&self, model: &str) {
        *self.in_flight.lock().expect("metrics").entry(model.to_string()).or_default() += 1;
    }

    pub fn leave(&self, model: &str) {
        *self.in_flight.lock().expect("metrics").entry(model.to_string()).or_default() -= 1;
    }

    /// The counters, then the gauges of `models` (registry and queue state).
    pub fn render_with(&self, models: &[ModelState]) -> String {
        let mut out = self.render();
        out.push_str("# HELP clusfer_request_duration_seconds Time from receiving a request to its answer (for a stream, its end).\n");
        out.push_str("# TYPE clusfer_request_duration_seconds histogram\n");
        for (m, h) in self.seconds.lock().expect("metrics").iter() {
            h.render(&mut out, "clusfer_request_duration_seconds", &format!("model=\"{}\"", esc(m)));
        }
        out.push_str("# HELP clusfer_requests_in_flight Requests this gateway is answering now.\n");
        out.push_str("# TYPE clusfer_requests_in_flight gauge\n");
        for (m, n) in self.in_flight.lock().expect("metrics").iter() {
            let _ = writeln!(out, "clusfer_requests_in_flight{{model=\"{}\"}} {n}", esc(m));
        }
        let gauges: [Gauge; 6] = [
            ("clusfer_model_instances", "Registered instances of the model.", |s| s.instances.to_string()),
            ("clusfer_model_healthy_instances", "Instances passing their health check.", |s| s.healthy.to_string()),
            ("clusfer_model_slots", "Slots of the healthy instances.", |s| s.slots.to_string()),
            ("clusfer_queue_waiting", "Jobs not yet taken by a worker.", |s| s.waiting.to_string()),
            ("clusfer_queue_running", "Jobs taken and not yet answered.", |s| s.running.to_string()),
            ("clusfer_queue_oldest_seconds", "Age of the oldest waiting job.", |s| format!("{:.3}", s.oldest_seconds)),
        ];
        for (name, help, value) in gauges {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} gauge");
            for s in models {
                let _ = writeln!(out, "{name}{{model=\"{}\"}} {}", esc(&s.model), value(s));
            }
        }
        out
    }

    pub fn placement(&self, model: &str, placement: &'static str) {
        *self.placements.lock().expect("metrics").entry((model.to_string(), placement)).or_default() += 1;
    }

    pub fn render(&self) -> String {
        let by = self.by.lock().expect("metrics");
        let mut out = String::new();
        out.push_str("# TYPE clusfer_affinity_total counter\n");
        for ((m, p), n) in self.placements.lock().expect("metrics").iter() {
            let _ = writeln!(out, "clusfer_affinity_total{{model=\"{}\",placement=\"{p}\"}} {n}", esc(m));
        }
        let lbl = |k: &str, m: &str, s: u16| format!("key=\"{}\",model=\"{}\",status=\"{s}\"", esc(k), esc(m));
        out.push_str("# TYPE clusfer_requests_total counter\n");
        for ((k, m, s), c) in by.iter() {
            let _ = writeln!(out, "clusfer_requests_total{{{}}} {}", lbl(k, m, *s), c.requests);
        }
        out.push_str("# TYPE clusfer_request_seconds_total counter\n");
        for ((k, m, s), c) in by.iter() {
            let _ = writeln!(out, "clusfer_request_seconds_total{{{}}} {:.3}", lbl(k, m, *s), c.seconds);
        }
        out.push_str("# TYPE clusfer_tokens_total counter\n");
        let mut tokens: BTreeMap<(&str, &str), (u64, u64)> = BTreeMap::new();
        for ((k, m, _), c) in by.iter() {
            let t = tokens.entry((k, m)).or_default();
            t.0 += c.prompt_tokens;
            t.1 += c.completion_tokens;
        }
        for ((k, m), (p, q)) in tokens {
            let _ =
                writeln!(out, "clusfer_tokens_total{{key=\"{}\",model=\"{}\",kind=\"prompt\"}} {p}", esc(k), esc(m));
            let _ = writeln!(
                out,
                "clusfer_tokens_total{{key=\"{}\",model=\"{}\",kind=\"completion\"}} {q}",
                esc(k),
                esc(m)
            );
        }
        out
    }
}

/// `usage.prompt_tokens` and `usage.completion_tokens` from an OpenAI reply body.
pub fn usage(body: &[u8]) -> Option<(u64, u64)> {
    #[derive(serde::Deserialize)]
    struct U {
        #[serde(default)]
        prompt_tokens: u64,
        #[serde(default)]
        completion_tokens: u64,
    }
    #[derive(serde::Deserialize)]
    struct B {
        usage: Option<U>,
    }
    let b: B = serde_json::from_slice(body).ok()?;
    b.usage.map(|u| (u.prompt_tokens, u.completion_tokens))
}

/// Finds the usage in a streamed (server-sent events) answer: the last `data:` event that
/// carries one (OpenAI sends it with `stream_options.include_usage`; llama.cpp always does).
#[derive(Default)]
pub struct SseUsage {
    line: Vec<u8>,
    usage: Option<(u64, u64)>,
}

impl SseUsage {
    pub fn feed(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if b == b'\n' {
                let line = std::mem::take(&mut self.line);
                if let Some(data) = line.strip_prefix(b"data:")
                    && data.windows(7).any(|w| w == b"\"usage\"")
                    && let Some(u) = usage(data.trim_ascii())
                {
                    self.usage = Some(u);
                }
            } else if self.line.len() < 1 << 20 {
                self.line.push(b);
            }
        }
    }

    pub fn get(&self) -> Option<(u64, u64)> {
        self.usage
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_and_render() {
        assert_eq!(usage(br#"{"usage":{"prompt_tokens":5,"completion_tokens":7,"total_tokens":12}}"#), Some((5, 7)));
        assert_eq!(usage(b"{}"), None);
        assert_eq!(usage(b"not json"), None);
        let m = Metrics::default();
        m.record("vidx", "q", 200, Some((5, 7)), Duration::from_millis(250));
        m.record("vidx", "q", 429, None, Duration::ZERO);
        let text = m.render();
        assert!(text.contains(r#"clusfer_requests_total{key="vidx",model="q",status="200"} 1"#), "{text}");
        assert!(text.contains(r#"clusfer_tokens_total{key="vidx",model="q",kind="completion"} 7"#), "{text}");
    }

    #[test]
    fn usage_from_a_stream() {
        let mut u = SseUsage::default();
        u.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"choices\":[],\"usa");
        assert_eq!(u.get(), None);
        u.feed(b"ge\":{\"prompt_tokens\":3,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n");
        assert_eq!(u.get(), Some((3, 2)));
    }
}
