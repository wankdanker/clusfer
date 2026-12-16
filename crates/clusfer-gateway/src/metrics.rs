//! Per key and model counters, served as Prometheus text at `/metrics`.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::Mutex;
use std::time::Duration;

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
}

impl Metrics {
    pub fn record(&self, key: &str, model: &str, status: u16, usage: Option<(u64, u64)>, elapsed: Duration) {
        let mut by = self.by.lock().expect("metrics");
        let c = by.entry((key.to_string(), model.to_string(), status)).or_default();
        c.requests += 1;
        c.seconds += elapsed.as_secs_f64();
        if let Some((p, q)) = usage {
            c.prompt_tokens += p;
            c.completion_tokens += q;
        }
    }

    pub fn render(&self) -> String {
        let by = self.by.lock().expect("metrics");
        let mut out = String::new();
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

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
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
}
