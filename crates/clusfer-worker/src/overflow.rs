//! The overflow tier: an instance with `tier=overflow` takes a model's jobs only when the
//! model's other instances cannot keep up. That is when none of them is healthy, or when the
//! oldest job in the queue has waited longer than `overflow-after`. It is meant for a paid
//! remote API behind owned hardware: the hardware does the work while it keeps up, and the
//! API takes what would otherwise wait too long.
//!
//! The gate covers the model's shared queue only. Jobs pinned to an overflow instance
//! (a session it already served) still go to it.

use async_nats::jetstream::stream::Stream;
use clusfer_proto::queue;
use futures::future::BoxFuture;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The tier name in specs and the registry.
pub const TIER: &str = "overflow";
/// `overflow-after` when not given.
pub const DEFAULT_AFTER: Duration = Duration::from_secs(10);

/// Decides whether an instance may take jobs from a model's shared queue right now.
pub trait Gate: Send + Sync + 'static {
    fn open<'a>(&'a self, stream: &'a Stream, model: &'a str) -> BoxFuture<'a, bool>;
}

/// Whether a model has a healthy instance that is not in the overflow tier.
pub type Primaries = Arc<dyn Fn(&str) -> bool + Send + Sync>;

/// The overflow tier's gate.
pub struct Overflow {
    after: Duration,
    primaries: Primaries,
    /// Per model: since when jobs have been waiting (when the queue cannot say how old its
    /// oldest is), and whether the gate was open last time, to log changes.
    state: Mutex<HashMap<String, (Option<Instant>, bool)>>,
}

impl Overflow {
    pub fn new(after: Duration, primaries: Primaries) -> Self {
        Overflow { after, primaries, state: Mutex::default() }
    }

    /// Primaries from the registry: instances of the model that pass their checks and are
    /// not overflow instances themselves.
    pub fn primaries_from(catalog: Arc<lictor_core::Catalog>, namespace: String) -> Primaries {
        use clusfer_proto::registry::{self, meta};
        Arc::new(move |model: &str| {
            catalog
                .discover(&lictor_types::DiscoveryQuery::service(registry::SERVICE).namespace(&namespace))
                .iter()
                .any(|i| {
                    registry::model_of(i) == Some(model)
                        && registry::is_healthy(i.status)
                        && i.metadata.get(meta::TIER).map(String::as_str) != Some(TIER)
                })
        })
    }

    /// Whether a model has a healthy overflow instance, from the registry: where a budgeted
    /// instance can hand jobs it cannot fit.
    pub fn instances_from(catalog: Arc<lictor_core::Catalog>, namespace: String) -> Primaries {
        use clusfer_proto::registry::{self, meta};
        Arc::new(move |model: &str| {
            catalog
                .discover(&lictor_types::DiscoveryQuery::service(registry::SERVICE).namespace(&namespace))
                .iter()
                .any(|i| {
                    registry::model_of(i) == Some(model)
                        && registry::is_healthy(i.status)
                        && i.metadata.get(meta::TIER).map(String::as_str) == Some(TIER)
                })
        })
    }

    /// The decision, from what the registry and the queue say.
    fn decide(&self, model: &str, has_primary: bool, info: Option<queue::QueueInfo>) -> (bool, String) {
        let mut state = self.state.lock().expect("overflow state");
        let entry = state.entry(model.to_string()).or_insert((None, false));
        let (open, why) = if !has_primary {
            entry.0 = None;
            (true, "no other healthy instance".to_string())
        } else {
            match info {
                None => (false, String::new()),
                Some(q) if q.waiting == 0 => {
                    entry.0 = None;
                    (false, "the queue is empty".to_string())
                }
                Some(q) => {
                    let age = q.oldest_age.unwrap_or_else(|| entry.0.get_or_insert_with(Instant::now).elapsed());
                    let open = age >= self.after;
                    let why = format!("{} waiting, the oldest for {} ms", q.waiting, age.as_millis());
                    (open, why)
                }
            }
        };
        if open != entry.1 {
            entry.1 = open;
            if open {
                tracing::info!(model, reason = %why, "overflow: taking jobs");
            } else {
                tracing::info!(model, reason = %why, "overflow: leaving jobs to the other instances");
            }
        }
        (open, why)
    }
}

impl Gate for Overflow {
    fn open<'a>(&'a self, stream: &'a Stream, model: &'a str) -> BoxFuture<'a, bool> {
        Box::pin(async move {
            let has_primary = (self.primaries)(model);
            let info = if has_primary { Some(queue::queue_info(stream, model).await) } else { None };
            self.decide(model, has_primary, info).0
        })
    }
}

/// Parse a duration such as `10s`, `500ms`, `2m` or a plain number of seconds.
pub fn parse_duration(v: &str) -> Result<Duration, String> {
    let v = v.trim();
    let (num, unit) = v.split_at(v.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(v.len()));
    let n: f64 = num.parse().map_err(|_| format!("'{v}' is not a duration (e.g. 10s, 500ms, 2m)"))?;
    let secs = match unit {
        "" | "s" => n,
        "ms" => n / 1000.0,
        "m" => n * 60.0,
        "h" => n * 3600.0,
        _ => return Err(format!("'{v}' is not a duration (e.g. 10s, 500ms, 2m)")),
    };
    if !secs.is_finite() || secs < 0.0 {
        return Err(format!("'{v}' is not a duration"));
    }
    Ok(Duration::from_secs_f64(secs))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(waiting: u64, age: Option<u64>) -> Option<queue::QueueInfo> {
        Some(queue::QueueInfo { exists: true, waiting, running: 0, oldest_age: age.map(Duration::from_millis) })
    }

    #[test]
    fn opens_without_primaries_or_when_jobs_wait_too_long() {
        let g = Overflow::new(Duration::from_secs(10), Arc::new(|_: &str| true));
        assert!(g.decide("m", false, None).0, "no primary: take everything");
        assert!(!g.decide("m", true, q(0, Some(0))).0);
        assert!(!g.decide("m", true, q(3, Some(9_000))).0, "fresh enough for the primaries");
        assert!(g.decide("m", true, q(3, Some(10_000))).0);
        assert!(!g.decide("m", true, q(1, Some(200))).0, "caught up");
    }

    #[test]
    fn without_a_queue_age_it_times_the_wait_itself() {
        let g = Overflow::new(Duration::from_millis(100), Arc::new(|_: &str| true));
        assert!(!g.decide("m", true, q(2, None)).0);
        std::thread::sleep(Duration::from_millis(150));
        assert!(g.decide("m", true, q(2, None)).0, "jobs have waited since the first look");
        assert!(!g.decide("m", true, q(0, None)).0);
        assert!(!g.decide("m", true, q(2, None)).0, "the clock starts again");
    }

    #[test]
    fn durations() {
        assert_eq!(parse_duration("10s").unwrap(), Duration::from_secs(10));
        assert_eq!(parse_duration("10").unwrap(), Duration::from_secs(10));
        assert_eq!(parse_duration("500ms").unwrap(), Duration::from_millis(500));
        assert_eq!(parse_duration("2m").unwrap(), Duration::from_secs(120));
        assert_eq!(parse_duration("0").unwrap(), Duration::ZERO);
        assert!(parse_duration("ten").is_err());
        assert!(parse_duration("5d").is_err());
    }
}
