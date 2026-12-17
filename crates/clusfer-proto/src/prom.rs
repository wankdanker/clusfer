//! Prometheus text format helpers shared by the gateway's and the worker's `/metrics`.

use std::fmt::Write;

/// Upper bounds, in seconds, of the request and job duration buckets.
pub const SECONDS: &[f64] = &[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0];

/// A label value, escaped.
pub fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

/// A histogram over [`SECONDS`].
#[derive(Debug, Clone, Default)]
pub struct Histogram {
    counts: Vec<u64>,
    sum: f64,
    count: u64,
}

impl Histogram {
    pub fn observe(&mut self, seconds: f64) {
        if self.counts.is_empty() {
            self.counts = vec![0; SECONDS.len()];
        }
        for (i, le) in SECONDS.iter().enumerate() {
            if seconds <= *le {
                self.counts[i] += 1;
            }
        }
        self.sum += seconds;
        self.count += 1;
    }

    /// The `_bucket`, `_sum` and `_count` lines of `name` with `labels` (`a="x",b="y"`).
    pub fn render(&self, out: &mut String, name: &str, labels: &str) {
        let sep = if labels.is_empty() { "" } else { "," };
        for (i, le) in SECONDS.iter().enumerate() {
            let n = self.counts.get(i).copied().unwrap_or(0);
            let _ = writeln!(out, "{name}_bucket{{{labels}{sep}le=\"{le}\"}} {n}");
        }
        let _ = writeln!(out, "{name}_bucket{{{labels}{sep}le=\"+Inf\"}} {}", self.count);
        let _ = writeln!(out, "{name}_sum{{{labels}}} {:.3}", self.sum);
        let _ = writeln!(out, "{name}_count{{{labels}}} {}", self.count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_are_cumulative() {
        let mut h = Histogram::default();
        h.observe(0.07);
        h.observe(3.0);
        let mut out = String::new();
        h.render(&mut out, "x_seconds", "model=\"m\"");
        assert!(out.contains("x_seconds_bucket{model=\"m\",le=\"0.05\"} 0\n"), "{out}");
        assert!(out.contains("x_seconds_bucket{model=\"m\",le=\"0.1\"} 1\n"), "{out}");
        assert!(out.contains("x_seconds_bucket{model=\"m\",le=\"5\"} 2\n"), "{out}");
        assert!(out.contains("x_seconds_bucket{model=\"m\",le=\"+Inf\"} 2\n"), "{out}");
        assert!(out.contains("x_seconds_count{model=\"m\"} 2\n"), "{out}");
    }
}
