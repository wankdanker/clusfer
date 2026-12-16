//! The pull loop: one per engine instance. It takes jobs from its model's
//! shared consumer only while the engine is healthy and it has free slots,
//! runs each on its own task, and turns the outcome into a reply plus an ack,
//! or a delayed redelivery.

use crate::executor::{ExecError, Executor};
use async_nats::jetstream::{self, AckKind, consumer::PullConsumer};
use clusfer_proto::{self as proto, Job, Reply, limits};
use futures::StreamExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// How long an instance stops pulling after a job fails on it: longer than the retry delay,
/// so another worker gets the first chance at the redelivery.
pub const FAILURE_PAUSE: Duration = Duration::from_millis(limits::RETRY_DELAY.as_millis() as u64 + 2000);
use tokio::sync::{Semaphore, watch};
use tokio_util::sync::CancellationToken;

/// One engine instance's place in the queue.
pub struct Instance {
    /// Public model name: the queue it pulls from.
    pub model: String,
    /// Unique instance name, sent back on replies (`host/model/0`).
    pub worker: String,
    /// Jobs in flight at once.
    pub slots: usize,
    pub executor: Arc<dyn Executor>,
    /// `true` while the engine passes its health check.
    pub healthy: watch::Receiver<bool>,
}

/// Settings shared by every instance on a worker.
#[derive(Debug, Clone)]
pub struct PullOptions {
    /// Replicas for the `JOBS` stream, if this worker is the first to create it.
    pub stream_replicas: usize,
    /// How long a fetch waits for jobs before asking again.
    pub fetch_wait: Duration,
    /// How long shutdown waits for jobs in hand.
    pub drain_timeout: Duration,
    /// Ack wait of the model's consumer, if this worker creates it.
    pub ack_wait: Duration,
}

impl Default for PullOptions {
    fn default() -> Self {
        PullOptions {
            stream_replicas: 1,
            fetch_wait: Duration::from_secs(5),
            drain_timeout: Duration::from_secs(300),
            ack_wait: limits::ACK_WAIT,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum PullError {
    #[error("JetStream: {0}")]
    JetStream(String),
}

fn js_err(e: impl std::fmt::Display) -> PullError {
    PullError::JetStream(e.to_string())
}

/// Bind (creating if needed) the stream and the model's shared consumer.
pub async fn consumer(
    js: &jetstream::Context,
    model: &str,
    replicas: usize,
    ack_wait: Duration,
) -> Result<PullConsumer, PullError> {
    let stream = js.get_or_create_stream(proto::stream_config(replicas)).await.map_err(js_err)?;
    stream
        .get_or_create_consumer(&proto::consumer_name(model), proto::consumer_config(model, ack_wait))
        .await
        .map_err(js_err)
}

/// Run `instance` until `shutdown` fires, then finish the jobs in hand.
pub async fn run(
    client: async_nats::Client,
    mut instance: Instance,
    opts: PullOptions,
    shutdown: CancellationToken,
) -> Result<(), PullError> {
    let js = jetstream::new(client.clone());
    let mut consumer = consumer(&js, &instance.model, opts.stream_replicas, opts.ack_wait).await?;
    // The consumer's own ack wait wins if another worker created it first.
    let ack_wait = consumer.info().await.map(|i| i.config.ack_wait).unwrap_or(opts.ack_wait);
    let progress_every = limits::progress_every(ack_wait);
    let slots = instance.slots.max(1);
    let sem = Arc::new(Semaphore::new(slots));
    // After a failure this instance stops taking jobs for a while, so the redelivery goes to
    // another worker if there is one (a failing engine would likely just fail it again).
    let paused_until = Arc::new(AtomicU64::new(0));
    tracing::info!(model = %instance.model, worker = %instance.worker, slots, "pulling jobs");

    'outer: while !shutdown.is_cancelled() {
        if !*instance.healthy.borrow_and_update() {
            tracing::info!(worker = %instance.worker, "engine not healthy; not pulling");
            tokio::select! {
                _ = shutdown.cancelled() => break,
                r = instance.healthy.changed() => if r.is_err() { break },
            }
            continue;
        }
        let pause = paused_until.load(Ordering::Relaxed).saturating_sub(proto::now_ms());
        if pause > 0 {
            tokio::select! {
                _ = shutdown.cancelled() => break,
                _ = tokio::time::sleep(Duration::from_millis(pause)) => {}
            }
            continue;
        }
        // Wait for one free slot, then ask for as many as are free.
        let first = tokio::select! {
            _ = shutdown.cancelled() => break,
            p = sem.clone().acquire_owned() => p.expect("semaphore open"),
        };
        let free = 1 + sem.available_permits();
        drop(first);

        let mut batch = match consumer.fetch().max_messages(free).expires(opts.fetch_wait).messages().await {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!(worker = %instance.worker, error = %e, "fetch failed; retrying");
                tokio::select! {
                    _ = shutdown.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_secs(1)) => {}
                }
                continue;
            }
        };
        loop {
            let next = tokio::select! {
                _ = shutdown.cancelled() => None,
                n = batch.next() => n,
            };
            let Some(msg) = next else {
                if shutdown.is_cancelled() {
                    // Hand back anything already delivered to us in this batch.
                    while let Ok(Some(Ok(m))) = tokio::time::timeout(Duration::from_millis(50), batch.next()).await {
                        let _ = m.ack_with(AckKind::Nak(None)).await;
                    }
                    break 'outer;
                }
                break;
            };
            let msg = match msg {
                Ok(m) => m,
                Err(e) => {
                    tracing::warn!(worker = %instance.worker, error = %e, "bad message from fetch");
                    continue;
                }
            };
            let permit = sem.clone().acquire_owned().await.expect("semaphore open");
            let client = client.clone();
            let executor = instance.executor.clone();
            let worker = instance.worker.clone();
            let paused_until = paused_until.clone();
            tokio::spawn(async move {
                let outcome = handle(&client, msg, executor.as_ref(), &worker, progress_every).await;
                if matches!(outcome, Outcome::Retried | Outcome::Failed) {
                    let until = proto::now_ms() + FAILURE_PAUSE.as_millis() as u64;
                    paused_until.fetch_max(until, Ordering::Relaxed);
                }
                drop(permit);
            });
        }
    }

    tracing::info!(worker = %instance.worker, "stopping: finishing jobs in hand");
    let drained = tokio::time::timeout(opts.drain_timeout, sem.acquire_many(slots as u32)).await;
    if drained.is_err() {
        tracing::warn!(worker = %instance.worker, "drain timed out; unfinished jobs will be redelivered");
    }
    let _ = client.flush().await;
    Ok(())
}

/// What became of one delivery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// Replied and acknowledged.
    Replied(u16),
    /// Failed on its last delivery; a 502 was sent.
    Failed,
    /// Handed back for another try.
    Retried,
    /// Unreadable; terminated without a reply.
    Dropped,
}

/// Run one delivered job to its outcome.
pub async fn handle(
    client: &async_nats::Client,
    msg: jetstream::Message,
    executor: &dyn Executor,
    worker: &str,
    progress_every: Duration,
) -> Outcome {
    let delivered = msg.info().map(|i| i.delivered).unwrap_or(1);
    let job = match Job::decode(msg.headers.as_ref(), msg.payload.clone()) {
        Ok(j) => j,
        Err(e) => {
            tracing::warn!(error = %e, subject = %msg.subject, "unreadable job; dropping");
            let _ = msg.ack_with(AckKind::Term).await;
            return Outcome::Dropped;
        }
    };
    if job.remaining().is_none() {
        tracing::info!(job = %job.id, "deadline passed before it ran; not running it");
        return finish(client, &msg, &job, Reply::error(504, worker, "timeout", "deadline passed in the queue")).await;
    }

    // Keep JetStream from redelivering a long job while it is still running.
    let progress = {
        let msg = msg.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(progress_every);
            tick.tick().await;
            loop {
                tick.tick().await;
                if msg.ack_with(AckKind::Progress).await.is_err() {
                    break;
                }
            }
        })
    };
    let result = executor.run(&job, worker).await;
    progress.abort();

    let last_try = delivered >= limits::MAX_DELIVER;
    match result {
        Ok(reply) if reply.status < 500 => finish(client, &msg, &job, reply).await,
        Err(ExecError::Deadline) => {
            finish(client, &msg, &job, Reply::error(504, worker, "timeout", "deadline passed while running")).await
        }
        failed => {
            let detail = match failed {
                Ok(r) => format!("engine answered {}: {}", r.status, String::from_utf8_lossy(&r.body)),
                Err(e) => e.to_string(),
            };
            if last_try {
                tracing::warn!(job = %job.id, delivered, %detail, "failed on its last delivery");
                let message = format!("failed after {delivered} attempts; last: {detail}");
                match finish(client, &msg, &job, Reply::error(502, worker, "upstream_error", &message)).await {
                    Outcome::Replied(_) => Outcome::Failed,
                    other => other,
                }
            } else {
                tracing::info!(job = %job.id, delivered, %detail, "failed; offering it again");
                let _ = msg.ack_with(AckKind::Nak(Some(limits::RETRY_DELAY))).await;
                Outcome::Retried
            }
        }
    }
}

/// Send the reply, then acknowledge: a job leaves the queue only once answered.
async fn finish(client: &async_nats::Client, msg: &jetstream::Message, job: &Job, reply: Reply) -> Outcome {
    let status = reply.status;
    if let Err(e) = client.publish_with_headers(job.reply_to.clone(), reply.headers(), reply.body).await {
        tracing::warn!(job = %job.id, error = %e, "could not send reply; leaving the job for redelivery");
        return Outcome::Retried;
    }
    if let Err(e) = msg.ack().await {
        tracing::warn!(job = %job.id, error = %e, "ack failed; the job may run again");
    }
    Outcome::Replied(status)
}
