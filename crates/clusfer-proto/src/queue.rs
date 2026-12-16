//! A model's queue, as JetStream sees it.

use crate::{consumer_name, header, job_subject, now_ms};
use async_nats::jetstream::stream::Stream;
use std::time::Duration;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct QueueInfo {
    /// Some worker has created the model's consumer.
    pub exists: bool,
    /// Jobs not yet handed to a worker.
    pub waiting: u64,
    /// Jobs handed to a worker and not yet acknowledged.
    pub running: u64,
    /// How long the oldest waiting job has waited (from its ULID job id).
    #[serde(with = "millis")]
    pub oldest_age: Duration,
}

mod millis {
    pub fn serialize<S: serde::Serializer>(d: &std::time::Duration, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u64(d.as_millis() as u64)
    }
}

/// Read `model`'s queue from its consumer, and the age of its next undelivered job.
pub async fn queue_info(stream: &Stream, model: &str) -> QueueInfo {
    let Ok(info) = stream.consumer_info(consumer_name(model)).await else {
        return QueueInfo::default();
    };
    let mut q = QueueInfo {
        exists: true,
        waiting: info.num_pending,
        running: info.num_ack_pending as u64,
        oldest_age: Duration::ZERO,
    };
    if q.waiting > 0 {
        let next = stream
            .raw_message_builder()
            .sequence(info.delivered.stream_sequence + 1)
            .next_by_subject(job_subject(model))
            .send()
            .await;
        q.oldest_age = next
            .ok()
            .and_then(|m| m.headers.get(header::JOB_ID).map(|v| v.as_str().to_string()))
            .and_then(|id| ulid::Ulid::from_string(&id).ok())
            .map(|u| Duration::from_millis(now_ms().saturating_sub(u.timestamp_ms())))
            .unwrap_or(Duration::ZERO);
    }
    q
}
