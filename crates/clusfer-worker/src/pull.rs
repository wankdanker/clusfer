//! The pull loop: one per engine instance. Each instance serves one or more public
//! model names (a base model and its LoRA adapters), and for each it pulls from two
//! queues: its own (requests pinned to it for session affinity) and the model's shared
//! one. It takes jobs only while the engine is healthy and it has free slots, pinned
//! ones first, runs each on its own task, and turns the outcome into a reply plus an
//! ack, or a delayed redelivery. An idle instance sleeps until the stream announces a
//! job on one of its subjects.

use crate::executor::{Body, ExecError, Executor};
use crate::overflow::Gate;
use async_nats::jetstream::{self, AckKind, consumer::PullConsumer, stream::Stream};
use clusfer_proto::{self as proto, Frame, Job, Reply, limits};
use futures::{FutureExt, StreamExt};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// How long an instance stops pulling after a job fails on it: longer than the retry delay,
/// so another worker gets the first chance at the redelivery.
pub const FAILURE_PAUSE: Duration = Duration::from_millis(limits::RETRY_DELAY.as_millis() as u64 + 2000);
use tokio::sync::{Semaphore, watch};
use tokio_util::sync::CancellationToken;

/// One engine instance's place in the queues.
pub struct Instance {
    /// Public model names it serves: the base model, then any LoRA adapters.
    pub models: Vec<String>,
    /// Unique instance name, sent back on replies (`host/model/0`); its pin is derived from it.
    pub worker: String,
    /// Jobs in flight at once, across all its model names.
    pub slots: usize,
    pub executor: Arc<dyn Executor>,
    /// `true` while the engine passes its health check.
    pub healthy: watch::Receiver<bool>,
    /// When set, jobs are taken from a shared queue only while it is open
    /// ([`crate::overflow`]). Pinned queues are not gated. An instance with a gate is in the
    /// overflow tier, so it also takes, ungated, the jobs other instances hand off.
    pub gate: Option<Arc<dyn Gate>>,
    /// A token budget ([`crate::budget`]): jobs start only when they fit in what is left.
    pub budget: Option<Arc<crate::budget::Budget>>,
    /// Whether a model has an overflow instance to hand jobs to, for a budgeted instance.
    pub handoff_to: Option<crate::overflow::Primaries>,
}

/// What a budgeted instance needs to admit a job.
pub struct Admission {
    pub budget: Arc<crate::budget::Budget>,
    pub handoff_to: Option<crate::overflow::Primaries>,
    /// The worker is stopping: a job still waiting for room leaves at once rather than hold
    /// up the drain.
    pub stop: CancellationToken,
}

/// Settings shared by every instance on a worker.
#[derive(Debug, Clone)]
pub struct PullOptions {
    /// Replicas for the `JOBS` stream, if this worker is the first to create it.
    pub stream_replicas: usize,
    /// How often an idle instance checks its queues without a notification.
    pub idle_sweep: Duration,
    /// How long shutdown waits for jobs in hand.
    pub drain_timeout: Duration,
    /// Ack wait of the model's consumer, if this worker creates it.
    pub ack_wait: Duration,
}

impl Default for PullOptions {
    fn default() -> Self {
        PullOptions {
            stream_replicas: 1,
            idle_sweep: limits::IDLE_SWEEP,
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
    let stream = proto::queue::ensure_stream(js, replicas).await.map_err(PullError::JetStream)?;
    stream
        .get_or_create_consumer(&proto::consumer_name(model), proto::consumer_config(model, ack_wait))
        .await
        .map_err(js_err)
}

/// How a worker answers: its connection, and the object store for big bodies.
pub struct Link {
    pub client: async_nats::Client,
    pub bodies: Option<async_nats::jetstream::object_store::ObjectStore>,
    /// Bodies longer than this go through the object store.
    pub inline_limit: usize,
}

/// One queue an instance pulls from.
struct Queue {
    config: jetstream::consumer::pull::Config,
    consumer: PullConsumer,
}

impl Queue {
    async fn bind(stream: &Stream, config: jetstream::consumer::pull::Config) -> Result<Queue, PullError> {
        let name = config.durable_name.clone().unwrap_or_default();
        let consumer = stream.get_or_create_consumer(&name, config.clone()).await.map_err(js_err)?;
        Ok(Queue { config, consumer })
    }

    fn name(&self) -> &str {
        self.config.durable_name.as_deref().unwrap_or("")
    }

    /// Take up to `max` waiting jobs without waiting for more.
    ///
    /// The pull request is `no_wait`, which the server answers at once, but a request or
    /// answer lost while the connection drops (a broker restart) is never answered and
    /// async-nats would wait forever: the whole fetch is bounded by [`FETCH_TIMEOUT`].
    async fn take(&mut self, stream: &Stream, max: usize, into: &mut Vec<jetstream::Message>) {
        let fetch = async {
            match self.consumer.fetch().max_messages(max).messages().await {
                Ok(mut batch) => {
                    while let Some(m) = batch.next().await {
                        match m {
                            Ok(m) => into.push(m),
                            Err(e) => {
                                tracing::debug!(queue = self.name(), error = %e, "fetch ended");
                                break;
                            }
                        }
                    }
                    Ok(())
                }
                Err(e) => Err(e),
            }
        };
        match tokio::time::timeout(FETCH_TIMEOUT, fetch).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                // A pinned consumer left unused for an hour (the engine was down) is removed
                // by the server: make it again.
                tracing::warn!(queue = self.name(), error = %e, "fetch failed; binding the queue again");
                if let Ok(q) = Queue::bind(stream, self.config.clone()).await {
                    *self = q;
                }
            }
            Err(_) => {
                // Jobs already taken are kept; the rest of the request is abandoned.
                tracing::warn!(queue = self.name(), "no answer to a fetch (connection lost?); asking again");
            }
        }
    }
}

/// Longest a fetch may go unanswered before it is asked again.
const FETCH_TIMEOUT: Duration = Duration::from_secs(5);

/// Run `instance` until `shutdown` fires, then finish the jobs in hand.
pub async fn run(
    client: async_nats::Client,
    mut instance: Instance,
    opts: PullOptions,
    shutdown: CancellationToken,
) -> Result<(), PullError> {
    let js = jetstream::new(client.clone());
    let stream = proto::queue::ensure_stream(&js, opts.stream_replicas).await.map_err(PullError::JetStream)?;
    let pin = proto::pin_token(&instance.worker);
    let (mut pinned, mut shared, mut subjects) = (Vec::new(), Vec::new(), Vec::new());
    for model in &instance.models {
        shared.push(Queue::bind(&stream, proto::consumer_config(model, opts.ack_wait)).await?);
        pinned.push(Queue::bind(&stream, proto::pin_consumer_config(model, &pin, opts.ack_wait)).await?);
        subjects.push(proto::notify_subject(&proto::job_subject(model)));
        subjects.push(proto::notify_subject(&proto::pin_subject(model, &pin)));
        // Jobs handed off by budgeted instances, which have waited already: ungated, like
        // pinned ones.
        if instance.gate.is_some() {
            pinned.push(Queue::bind(&stream, proto::handoff_consumer_config(model, opts.ack_wait)).await?);
            subjects.push(proto::notify_subject(&proto::handoff_subject(model)));
        }
    }
    let admission = instance
        .budget
        .clone()
        .map(|budget| Arc::new(Admission { budget, handoff_to: instance.handoff_to.clone(), stop: shutdown.clone() }));
    // The consumer's own ack wait wins if another worker created it first.
    let ack_wait = match shared.first_mut() {
        Some(q) => q.consumer.info().await.map(|i| i.config.ack_wait).unwrap_or(opts.ack_wait),
        None => opts.ack_wait,
    };
    let progress_every = limits::progress_every(ack_wait);
    let mut subs = Vec::new();
    for s in subjects {
        subs.push(client.subscribe(s).await.map_err(js_err)?);
    }
    let mut notifications = futures::stream::select_all(subs);
    let link = Arc::new(Link {
        bodies: match proto::bodies::bucket(&js, opts.stream_replicas).await {
            Ok(b) => Some(b),
            Err(e) => {
                tracing::warn!(error = %e, "no object store: bodies too big for one message will fail");
                None
            }
        },
        inline_limit: proto::bodies::inline_limit(client.server_info().max_payload),
        client: client.clone(),
    });

    let slots = instance.slots.max(1);
    let sem = Arc::new(Semaphore::new(slots));
    // After a failure this instance stops taking jobs for a while, so the redelivery goes to
    // another worker if there is one (a failing engine would likely just fail it again).
    let paused_until = Arc::new(AtomicU64::new(0));
    let mut rotate = 0usize;
    tracing::info!(models = ?instance.models, worker = %instance.worker, pin = %pin, slots, "pulling jobs");
    crate::metrics::global().instance(&instance.worker, slots);
    let health_gauge = {
        let (mut healthy, worker, stop) = (instance.healthy.clone(), instance.worker.clone(), shutdown.clone());
        AbortOnDrop(tokio::spawn(async move {
            loop {
                crate::metrics::global().healthy(&worker, *healthy.borrow_and_update());
                tokio::select! {
                    r = healthy.changed() => if r.is_err() { break },
                    _ = stop.cancelled() => break,
                }
            }
        }))
    };

    while !shutdown.is_cancelled() {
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
        // Wait for one free slot, then take as many jobs as are free.
        let first = tokio::select! {
            _ = shutdown.cancelled() => break,
            p = sem.clone().acquire_owned() => p.expect("semaphore open"),
        };
        let free = 1 + sem.available_permits();
        drop(first);

        // Notifications so far are for jobs this sweep sees.
        while let Some(Some(_)) = notifications.next().now_or_never() {}
        let mut jobs = Vec::new();
        for q in pinned.iter_mut() {
            if jobs.len() < free {
                q.take(&stream, free - jobs.len(), &mut jobs).await;
            }
        }
        // Shared queues in turn, so one busy model name does not starve another.
        rotate = rotate.wrapping_add(1);
        let n = shared.len();
        let mut held = false;
        for i in 0..n {
            if jobs.len() >= free {
                break;
            }
            let k = (rotate + i) % n;
            if let Some(gate) = &instance.gate
                && !gate.open(&stream, &instance.models[k]).await
            {
                held = true;
                continue;
            }
            shared[k].take(&stream, free - jobs.len(), &mut jobs).await;
        }

        if jobs.is_empty() && held {
            // A closed gate opens with time (jobs age), not with a new job: look again at the
            // next sweep instead of at every notification.
            tokio::select! {
                _ = shutdown.cancelled() => break,
                _ = tokio::time::sleep(opts.idle_sweep) => {}
            }
            continue;
        }
        if jobs.is_empty() {
            tokio::select! {
                _ = shutdown.cancelled() => break,
                n = notifications.next() => if n.is_none() { tokio::time::sleep(opts.idle_sweep).await },
                _ = tokio::time::sleep(opts.idle_sweep) => {}
            }
            continue;
        }
        for msg in jobs {
            if shutdown.is_cancelled() {
                // Hand back what was taken but not started.
                let _ = msg.ack_with(AckKind::Nak(None)).await;
                continue;
            }
            let permit = sem.clone().acquire_owned().await.expect("semaphore open");
            let link = link.clone();
            let executor = instance.executor.clone();
            let worker = instance.worker.clone();
            let paused_until = paused_until.clone();
            let admission = admission.clone();
            tokio::spawn(async move {
                let outcome =
                    handle(&link, msg, executor.as_ref(), &worker, progress_every, admission.as_deref()).await;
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
    drop(health_gauge);
    let _ = client.flush().await;
    Ok(())
}

/// What became of one delivery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// Replied (whole or streamed) and acknowledged.
    Replied(u16),
    /// Failed on its last delivery; a 502 was sent.
    Failed,
    /// Handed back for another try.
    Retried,
    /// Unreadable; terminated without a reply.
    Dropped,
    /// The gateway's client went away; stopped and acknowledged without a reply.
    Cancelled,
    /// Did not fit the token budget in time; handed to the model's overflow instances.
    HandedOff,
}

/// Aborts a task when dropped.
struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Resolves when the job's cancel message arrives for this worker: an empty one is for
/// every worker, one naming a worker only for that one (never, if subscribing failed).
async fn cancelled(sub: &mut Option<async_nats::Subscriber>, worker: &str) {
    if let Some(s) = sub {
        while let Some(m) = s.next().await {
            if m.payload.is_empty() || m.payload.as_ref() == worker.as_bytes() {
                return;
            }
        }
    }
    std::future::pending::<()>().await
}

/// Run one delivered job to its outcome, counted in the worker's metrics.
pub async fn handle(
    link: &Link,
    msg: jetstream::Message,
    executor: &dyn Executor,
    worker: &str,
    progress_every: Duration,
    admission: Option<&Admission>,
) -> Outcome {
    let model = msg
        .headers
        .as_ref()
        .and_then(|h| h.get(proto::header::MODEL))
        .map(|v| v.as_str().to_string())
        .unwrap_or_default();
    let started = std::time::Instant::now();
    crate::metrics::global().started(worker);
    let outcome = run_job(link, msg, executor, worker, progress_every, admission).await;
    crate::metrics::global().finished(worker, &model, outcome, started.elapsed());
    outcome
}

async fn run_job(
    link: &Link,
    msg: jetstream::Message,
    executor: &dyn Executor,
    worker: &str,
    progress_every: Duration,
    admission: Option<&Admission>,
) -> Outcome {
    let delivered = msg.info().map(|i| i.delivered).unwrap_or(1);
    let mut job = match Job::decode(msg.headers.as_ref(), msg.payload.clone()) {
        Ok(j) => j,
        Err(e) => {
            tracing::warn!(error = %e, subject = %msg.subject, "unreadable job; dropping");
            let _ = msg.ack_with(AckKind::Term).await;
            return Outcome::Dropped;
        }
    };
    // Tell the gateway it is taken: a pinned job then stays here rather than moving on.
    let _ = link
        .client
        .publish_with_headers(job.reply_to.clone(), proto::accepted_headers(worker), Default::default())
        .await;
    if let Some(name) = job.body_ref.clone() {
        let fetched = match &link.bodies {
            Some(store) => proto::bodies::get(store, &name).await,
            None => Err("no object store".to_string()),
        };
        match fetched {
            Ok(b) => job.body = b,
            Err(e) => {
                let last_try = delivered >= limits::MAX_DELIVER;
                return retry_or_fail(link, &msg, &job, worker, delivered, last_try, e).await;
            }
        }
    }
    if job.remaining().is_none() {
        tracing::info!(job = %job.id, "deadline passed before it ran; not running it");
        return finish(link, &msg, &job, Reply::error(504, worker, "timeout", "deadline passed in the queue")).await;
    }
    // Listen for the gateway giving up on this job before starting it.
    let mut cancel = link.client.subscribe(proto::cancel_subject(&job.id)).await.ok();

    // Keep JetStream from redelivering a long job (or a long stream) while it is still running.
    let _progress = AbortOnDrop({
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
    });
    // Tokens held while it runs, given back when this function returns.
    let _held = match admission {
        Some(a) => match admit(link, &msg, &job, a, worker, &mut cancel).await {
            Ok(held) => Some(held),
            Err(outcome) => return outcome,
        },
        None => None,
    };
    let result = tokio::select! {
        r = executor.run(&job) => r,
        _ = cancelled(&mut cancel, worker) => return cancel_job(&msg, &job).await,
    };

    let last_try = delivered >= limits::MAX_DELIVER;
    match result {
        Ok(resp) if resp.status < 500 => match resp.body {
            Body::Whole(_) => match resp.into_reply(worker).await {
                Ok(reply) => finish(link, &msg, &job, reply).await,
                Err(e) => retry_or_fail(link, &msg, &job, worker, delivered, last_try, e.to_string()).await,
            },
            Body::Stream(chunks) => {
                stream_out(link, &msg, &job, worker, resp.status, resp.content_type, resp.started, chunks, cancel).await
            }
        },
        Err(ExecError::Final(status, message)) => {
            finish(link, &msg, &job, Reply::error(status, worker, "server_error", &message)).await
        }
        Err(ExecError::Deadline) => {
            finish(link, &msg, &job, Reply::error(504, worker, "timeout", "deadline passed while running")).await
        }
        Ok(resp) => {
            let status = resp.status;
            let detail = match resp.into_reply(worker).await {
                Ok(r) => format!("engine answered {status}: {}", String::from_utf8_lossy(&r.body)),
                Err(e) => format!("engine answered {status}, then: {e}"),
            };
            retry_or_fail(link, &msg, &job, worker, delivered, last_try, detail).await
        }
        Err(e) => retry_or_fail(link, &msg, &job, worker, delivered, last_try, e.to_string()).await,
    }
}

async fn retry_or_fail(
    link: &Link,
    msg: &jetstream::Message,
    job: &Job,
    worker: &str,
    delivered: i64,
    last_try: bool,
    detail: String,
) -> Outcome {
    if last_try {
        tracing::warn!(job = %job.id, delivered, %detail, "failed on its last delivery");
        let message = format!("failed after {delivered} attempts; last: {detail}");
        match finish(link, msg, job, Reply::error(502, worker, "upstream_error", &message)).await {
            Outcome::Replied(_) => Outcome::Failed,
            other => other,
        }
    } else {
        tracing::info!(job = %job.id, delivered, %detail, "failed; offering it again");
        let _ = msg.ack_with(AckKind::Nak(Some(limits::RETRY_DELAY))).await;
        Outcome::Retried
    }
}

async fn cancel_job(msg: &jetstream::Message, job: &Job) -> Outcome {
    tracing::info!(job = %job.id, "cancelled by the gateway (its client went away)");
    let _ = msg.ack().await;
    Outcome::Cancelled
}

/// Forward a streamed answer as frames: start, the engine's chunks (pings while it is
/// quiet), end. Once the start frame is out the job is not retried: the client already
/// has part of the answer, so a failure ends the stream with an error instead.
#[allow(clippy::too_many_arguments)]
async fn stream_out(
    link: &Link,
    msg: &jetstream::Message,
    job: &Job,
    worker: &str,
    status: u16,
    content_type: String,
    started: std::time::Instant,
    mut chunks: futures::stream::BoxStream<'static, Result<bytes::Bytes, ExecError>>,
    mut cancel: Option<async_nats::Subscriber>,
) -> Outcome {
    let mut seq = 0u64;
    let send = |frame: Frame, seq: &mut u64| {
        let (h, body) = frame.encode(worker, *seq);
        *seq += 1;
        link.client.publish_with_headers(job.reply_to.clone(), h, body)
    };
    if let Err(e) = send(Frame::Start { status, content_type }, &mut seq).await {
        tracing::warn!(job = %job.id, error = %e, "could not start the reply; leaving the job for redelivery");
        return Outcome::Retried;
    }
    let mut ping = tokio::time::interval_at(tokio::time::Instant::now() + limits::PING_EVERY, limits::PING_EVERY);
    // A frame that cannot be published ends the stream at once: carrying on would leave a gap
    // the gateway can only report as a broken stream, after reading on for nothing.
    let lost = |e: async_nats::PublishError| Some(format!("could not publish a frame: {e}"));
    let error = 'stream: loop {
        tokio::select! {
            next = tokio::time::timeout(limits::ENGINE_IDLE, chunks.next()) => match next {
                Ok(Some(Ok(bytes))) => {
                    for piece in bytes.chunks(limits::MAX_FRAME) {
                        if let Err(e) = send(Frame::Data(bytes.slice_ref(piece)), &mut seq).await {
                            break 'stream lost(e);
                        }
                    }
                    ping.reset();
                }
                Ok(Some(Err(e))) => break Some(e.to_string()),
                Ok(None) => break None,
                Err(_) => break Some(format!("the engine sent nothing for {}s", limits::ENGINE_IDLE.as_secs())),
            },
            _ = ping.tick() => {
                if let Err(e) = send(Frame::Ping, &mut seq).await {
                    break 'stream lost(e);
                }
            }
            _ = cancelled(&mut cancel, worker) => {
                drop(chunks);
                return cancel_job(msg, job).await;
            }
        }
    };
    if let Some(e) = &error {
        tracing::warn!(job = %job.id, error = %e, "stream broke off");
    }
    drop(chunks);
    let engine_ms = started.elapsed().as_millis() as u64;
    let _ = send(Frame::End { error, engine_ms }, &mut seq).await;
    let _ = link.client.flush().await;
    if let Err(e) = msg.ack().await {
        tracing::warn!(job = %job.id, error = %e, "ack failed; the job may run again");
    }
    Outcome::Replied(status)
}

/// Send the reply, then acknowledge: a job leaves the queue only once answered. A body too
/// big for one message goes through the object store.
async fn finish(link: &Link, msg: &jetstream::Message, job: &Job, mut reply: Reply) -> Outcome {
    let status = reply.status;
    if reply.body.len() > link.inline_limit {
        let name = proto::bodies::reply_object(&job.id);
        let stored = match &link.bodies {
            Some(store) => proto::bodies::put(store, &name, &reply.body).await,
            None => Err("no object store".to_string()),
        };
        reply = match stored {
            Ok(()) => Reply { body: Default::default(), body_ref: Some(name), ..reply },
            Err(e) => Reply::error(502, &reply.worker, "upstream_error", &format!("the reply is too big to send: {e}")),
        };
    }
    if let Err(e) = link.client.publish_with_headers(job.reply_to.clone(), reply.headers(), reply.body).await {
        tracing::warn!(job = %job.id, error = %e, "could not send reply; leaving the job for redelivery");
        return Outcome::Retried;
    }
    if let Err(e) = msg.ack().await {
        tracing::warn!(job = %job.id, error = %e, "ack failed; the job may run again");
    }
    Outcome::Replied(status)
}

/// How often a job still waiting for room looks again for an overflow instance to go to.
const HANDOFF_RECHECK: Duration = Duration::from_secs(5);

/// Wait until `job` fits in the instance's token budget. A job that still waits
/// `handoff-after` after it was queued, or that could never fit, goes to an overflow instance
/// if the model has one; a pinned job too, since a session's affinity is only a preference.
/// `Err` is what became of a job not run here.
async fn admit(
    link: &Link,
    msg: &jetstream::Message,
    job: &Job,
    a: &Admission,
    worker: &str,
    cancel: &mut Option<async_nats::Subscriber>,
) -> Result<crate::budget::Held, Outcome> {
    let b = &a.budget;
    let cost = b.cost(job).await;
    // A job handed off already stays.
    let movable = !job.model.is_empty() && msg.subject.as_str() != proto::handoff_subject(&job.model);
    let overflow = || movable && a.handoff_to.as_ref().is_some_and(|f| f(&job.model));
    if cost > b.total() {
        if overflow() && handoff_ready(link, &job.model).await {
            return Err(hand_off(link, msg, job, cost, "more than its whole token budget").await);
        }
        let message = format!(
            "the request needs about {cost} tokens (prompt and answer); this model takes {} at most",
            b.total()
        );
        return Err(finish(link, msg, job, Reply::error(400, worker, "invalid_request_error", &message)).await);
    }
    let queued =
        msg.info().map(|i| (i.published.unix_timestamp_nanos() / 1_000_000) as u64).unwrap_or_else(|_| proto::now_ms());
    let mut check_at = queued + b.handoff_after().as_millis() as u64;
    let take = b.take(cost);
    tokio::pin!(take);
    loop {
        let wake = if movable { check_at.min(job.deadline_ms) } else { job.deadline_ms };
        let sleep = tokio::time::sleep(Duration::from_millis(wake.saturating_sub(proto::now_ms())));
        tokio::select! {
            biased;
            held = &mut take => return Ok(held),
            _ = cancelled(cancel, worker) => return Err(cancel_job(msg, job).await),
            // Stopping: waiting here would hold the drain until handoff-after or the deadline.
            // Hand it to the overflow tier, else back to the queue for another instance.
            _ = a.stop.cancelled() => {
                if overflow() && handoff_ready(link, &job.model).await {
                    return Err(hand_off(link, msg, job, cost, "this worker is stopping").await);
                }
                tracing::info!(job = %job.id, model = %job.model, "stopping: job waiting for room goes back to the queue");
                let _ = msg.ack_with(AckKind::Nak(None)).await;
                return Err(Outcome::Retried);
            }
            _ = sleep => {
                if proto::now_ms() >= job.deadline_ms {
                    let reply = Reply::error(504, worker, "timeout", "deadline passed waiting for room in the token budget");
                    return Err(finish(link, msg, job, reply).await);
                }
                if overflow() && handoff_ready(link, &job.model).await {
                    return Err(hand_off(link, msg, job, cost, "no room in the token budget in time").await);
                }
                check_at = proto::now_ms() + HANDOFF_RECHECK.as_millis() as u64;
            }
        }
    }
}

/// Whether the model's handoff queue has its consumer: overflow instances older than 0.10 do
/// not read it, and a job handed to them would wait there until its deadline.
async fn handoff_ready(link: &Link, model: &str) -> bool {
    let js = jetstream::new(link.client.clone());
    let name = proto::handoff_consumer_config(model, limits::ACK_WAIT).durable_name.unwrap_or_default();
    match js.get_stream(proto::STREAM).await {
        Ok(stream) => stream.consumer_info(&name).await.is_ok(),
        Err(_) => false,
    }
}

/// Queue `msg`'s job for the model's overflow instances, then acknowledge it here. The copy
/// keeps the job's id, reply subject and deadline, so the gateway waiting on it is none the
/// wiser; it has its own message id, or the stream would drop it as a duplicate.
async fn hand_off(link: &Link, msg: &jetstream::Message, job: &Job, cost: u64, why: &str) -> Outcome {
    let mut h = msg.headers.clone().unwrap_or_default();
    h.insert(proto::header::NATS_MSG_ID, format!("{}-handoff", job.id).as_str());
    let js = jetstream::new(link.client.clone());
    let sent = match js.publish_with_headers(proto::handoff_subject(&job.model), h, msg.payload.clone()).await {
        Ok(ack) => ack.await.map(|_| ()).map_err(|e| e.to_string()),
        Err(e) => Err(e.to_string()),
    };
    match sent {
        Ok(()) => {
            tracing::info!(job = %job.id, model = %job.model, tokens = cost, why, "handed to an overflow instance");
            let _ = msg.ack().await;
            Outcome::HandedOff
        }
        Err(e) => {
            tracing::warn!(job = %job.id, error = %e, "could not hand the job off; it goes back to the queue");
            let _ = msg.ack_with(AckKind::Nak(Some(limits::RETRY_DELAY))).await;
            Outcome::Retried
        }
    }
}
