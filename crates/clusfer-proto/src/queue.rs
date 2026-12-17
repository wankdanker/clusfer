//! A model's queue, as JetStream sees it.

use crate::{
    consumer_name, header, job_subject, now_ms, pin_consumer_name, pin_subject, pin_token, republish, stream_config,
};
use async_nats::jetstream::{self, stream::Stream};
use std::time::Duration;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct QueueInfo {
    /// Some worker has created the model's consumer.
    pub exists: bool,
    /// Jobs not yet handed to a worker.
    pub waiting: u64,
    /// Jobs handed to a worker and not yet acknowledged.
    pub running: u64,
    /// How long the oldest waiting job has waited (from its ULID job id); `None` when it
    /// could not be read (the NATS user may not get messages from `JOBS`).
    #[serde(with = "millis")]
    pub oldest_age: Option<Duration>,
}

mod millis {
    pub fn serialize<S: serde::Serializer>(d: &Option<std::time::Duration>, s: S) -> Result<S::Ok, S::Error> {
        match d {
            Some(d) => s.serialize_u64(d.as_millis() as u64),
            None => s.serialize_none(),
        }
    }
}

/// Read `model`'s shared queue from its consumer, and the age of its next undelivered job.
///
/// The age is that of the oldest job no worker has taken. A job waiting to be delivered again
/// (after a failure, or a worker that died with it) is not counted: it waits a few seconds, or
/// the ack wait for a dead worker, and says little about how backed up the model is.
pub async fn queue_info(stream: &Stream, model: &str) -> QueueInfo {
    consumer_queue(stream, &consumer_name(model), &job_subject(model)).await
}

/// The same for one instance's own queue (`worker` is its full name, `host/model/n`): where
/// a System One request about a clip waits for the instance that has it cached.
pub async fn pinned_queue_info(stream: &Stream, model: &str, worker: &str) -> QueueInfo {
    let pin = pin_token(worker);
    consumer_queue(stream, &pin_consumer_name(model, &pin), &pin_subject(model, &pin)).await
}

async fn consumer_queue(stream: &Stream, consumer: &str, subject: &str) -> QueueInfo {
    let Ok(info) = stream.consumer_info(consumer).await else {
        return QueueInfo::default();
    };
    let mut q = QueueInfo {
        exists: true,
        waiting: info.num_pending,
        running: info.num_ack_pending as u64,
        oldest_age: Some(Duration::ZERO),
    };
    if q.waiting > 0 {
        let next = stream
            .raw_message_builder()
            .sequence(info.delivered.stream_sequence + 1)
            .next_by_subject(subject.to_string())
            .send()
            .await;
        q.oldest_age = match next {
            Ok(m) => m
                .headers
                .get(header::JOB_ID)
                .and_then(|id| ulid::Ulid::from_string(id.as_str()).ok())
                .map(|u| Duration::from_millis(now_ms().saturating_sub(u.timestamp_ms()))),
            Err(e) => {
                // Once per process: a missing permission would otherwise log on every request.
                static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    tracing::warn!(error = %e, "cannot read the oldest waiting job, so queue age is unknown \
                        (the gateway's NATS user needs $JS.API.STREAM.MSG.GET.JOBS)");
                }
                None
            }
        };
    }
    q
}

/// The `JOBS` stream, created if missing. A stream made by clusfer 0.1 gets the job
/// notifications turned on; nothing else in an existing stream's settings is changed.
pub async fn ensure_stream(js: &jetstream::Context, replicas: usize) -> Result<Stream, String> {
    let mut stream = js.get_or_create_stream(stream_config(replicas)).await.map_err(|e| e.to_string())?;
    let mut config = stream.cached_info().config.clone();
    if config.republish.as_ref() != Some(&republish()) {
        config.republish = Some(republish());
        js.update_stream(config).await.map_err(|e| format!("turning on job notifications: {e}"))?;
        stream = js.get_stream(crate::STREAM).await.map_err(|e| e.to_string())?;
    }
    Ok(stream)
}
