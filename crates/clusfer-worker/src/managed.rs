//! Managed workers: models a worker runs because a deployment told it to.
//!
//! A worker started with `--managed` watches the deployments bucket
//! ([`clusfer_proto::deploy`]) and runs every deployment that names it or whose labels it
//! has, next to the models it was started with. Each deployment becomes a *unit*: its spec
//! is checked against the worker's [`Policy`], planned beside what already runs (refused if
//! it would move anything that runs), installed, started, announced and pulled from,
//! like a `--model` is at start. A deployment that changes or goes away is drained (jobs in
//! hand finish), withdrawn from the registry and stopped. What the worker made of each one
//! goes in the status bucket.
//!
//! A pushed spec is untrusted input: by default it may only name an allowed engine and a
//! source matching the worker's `--managed-sources` globs, and may not pass engine
//! arguments, URLs, credentials or headers.

use crate::announce::{Announcer, InstanceInfo};
use crate::engine::{self, Kind, Plan, Settings};
use crate::hw::Hardware;
use crate::overflow::Overflow;
use crate::pull::{self, PullOptions};
use crate::spec::{self, ModelSpec};
use async_nats::jetstream::{self, kv};
use clusfer_proto::deploy::{self, Deployment, State, Status};
use futures::StreamExt;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

/// Engines a deployment may use when `--managed-engines` is not given.
pub const DEFAULT_ENGINES: &[Kind] = &[Kind::LlamaCpp, Kind::Vllm, Kind::WhisperCpp];
/// Keys a deployment's spec may use. Not among them: `args` (engine flags, such as vLLM's
/// `--trust-remote-code`), `url` and `health`, and the remote engine's credentials and headers.
pub const ALLOWED_KEYS: &[&str] = &[
    "engine",
    "slots",
    "gpus",
    "tp",
    "replicas",
    "mem",
    "max-len",
    "endpoints",
    "threads",
    "tier",
    "overflow-after",
    "tokens",
    "reserve",
    "handoff-after",
    "kv",
];
/// How often the deployments are read again without a change notice.
const RESYNC: Duration = Duration::from_secs(30);
/// How often to look for the deployments buckets before the gateway has made them.
const NO_BUCKET: Duration = Duration::from_secs(5);
/// A failed deployment is tried again after this, doubling each time up to [`RETRY_MAX`].
const RETRY_FIRST: Duration = Duration::from_secs(60);
const RETRY_MAX: Duration = Duration::from_secs(3600);

/// What a worker accepts from a deployment.
#[derive(Debug, Clone)]
pub struct Policy {
    pub engines: Vec<Kind>,
    /// Globs a source (and each LoRA adapter's) must match, e.g. `Qwen/*`, `/models/*.gguf`.
    pub sources: Vec<String>,
    /// Keys allowed beyond [`ALLOWED_KEYS`]. Not settable from the command line; tests use it
    /// to deploy to a stub server.
    pub extra_keys: Vec<String>,
}

impl Policy {
    /// From `--managed-engines` (comma-separated; empty: [`DEFAULT_ENGINES`]) and
    /// `--managed-sources` (comma-separated globs, at least one).
    pub fn parse(engines: &str, sources: &str) -> Result<Policy, String> {
        let engines = match engines.trim() {
            "" => DEFAULT_ENGINES.to_vec(),
            list => list
                .split(',')
                .map(str::trim)
                .filter(|e| !e.is_empty())
                .map(|e| match e {
                    "llamacpp" | "llama.cpp" | "llama" => Ok(Kind::LlamaCpp),
                    "vllm" => Ok(Kind::Vllm),
                    "whispercpp" | "whisper.cpp" | "whisper" => Ok(Kind::WhisperCpp),
                    other => Err(format!(
                        "--managed-engines: '{other}' cannot be deployed (llamacpp, vllm, whispercpp): external and \
                         remote engines take URLs and credentials, which only --model may give"
                    )),
                })
                .collect::<Result<_, _>>()?,
        };
        let sources: Vec<String> =
            sources.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect();
        if sources.is_empty() {
            return Err("--managed needs --managed-sources: the sources deployments may load, as globs \
                        (e.g. 'Qwen/*,ggml-org/*,unsloth/*')"
                .into());
        }
        Ok(Policy { engines, sources, extra_keys: Vec::new() })
    }

    /// The engine a deployment's spec would run, if this worker allows it.
    pub fn check(&self, spec: &ModelSpec, hw: &Hardware) -> Result<Kind, String> {
        let allowed = |k: &str| ALLOWED_KEYS.contains(&k) || self.extra_keys.iter().any(|e| e == k);
        if let Some(k) = spec.options.keys().find(|k| !allowed(k)) {
            return Err(format!("'{k}=' is not allowed in a deployment (allowed: {})", ALLOWED_KEYS.join(", ")));
        }
        if !spec.headers.is_empty() {
            return Err("'header=' is not allowed in a deployment".into());
        }
        let kind = engine::choose(spec, hw)?;
        if !self.engines.contains(&kind) {
            return Err(format!("this worker does not run engine={kind} for deployments"));
        }
        let source = spec.source.as_deref().ok_or("a deployment needs a source (name=org/repo)")?;
        self.allows(source)?;
        for l in &spec.loras {
            self.allows(&l.source)?;
        }
        Ok(kind)
    }

    fn allows(&self, source: &str) -> Result<(), String> {
        let climbs = source.split(['/', '\\']).any(|seg| seg == "..");
        if !climbs && self.sources.iter().any(|g| glob(g, source)) {
            Ok(())
        } else {
            Err(format!(
                "source '{source}' is not one this worker loads (--managed-sources {})",
                self.sources.join(",")
            ))
        }
    }
}

/// `*` matches any run of characters (slashes included), `?` any one.
pub fn glob(pattern: &str, text: &str) -> bool {
    let (p, t): (Vec<char>, Vec<char>) = (pattern.chars().collect(), text.chars().collect());
    let (mut pi, mut ti) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some((pi, ti));
            pi += 1;
        } else if let Some((sp, st)) = star {
            pi = sp + 1;
            ti = st + 1;
            star = Some((sp, st + 1));
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|c| *c == '*')
}

/// What every unit shares.
pub struct Context {
    pub client: async_nats::Client,
    pub announcer: Arc<Announcer>,
    pub hw: Hardware,
    pub settings: Settings,
    pub opts: PullOptions,
    pub namespace: String,
    pub fit_check: bool,
    pub labels: BTreeSet<String>,
    pub policy: Policy,
    /// The `--model` specs and their plans, which deployments are planned around.
    pub static_specs: Vec<ModelSpec>,
    pub static_plans: Vec<Plan>,
}

enum Phase {
    /// Its task is installing, starting or serving.
    Active,
    /// Its task is draining and stopping it.
    Stopping,
    Failed {
        retry_at: Instant,
    },
    /// Refused by policy or placement; looked at again at every pass.
    Refused,
}

struct Unit {
    dep: Deployment,
    spec: Option<ModelSpec>,
    plans: Vec<Plan>,
    phase: Phase,
    stop: CancellationToken,
    task: Option<JoinHandle<()>>,
    /// The last state reported, and its message.
    last: Option<(State, String)>,
    attempts: u32,
}

enum Msg {
    State(String, State, String),
    /// The unit's task finished: stopped as asked, or failed.
    Ended(String),
}

/// Run deployments until `stop`, then drain and stop them all.
pub async fn run(ctx: Arc<Context>, stop: CancellationToken) {
    let js = jetstream::new(ctx.client.clone());
    let mut m = Manager { ctx: ctx.clone(), units: BTreeMap::new(), status: None, tx: None };
    let (tx, mut rx) = mpsc::unbounded_channel();
    m.tx = Some(tx);
    let worker = ctx.settings.worker_name.clone();
    tracing::info!(worker = %worker, labels = ?ctx.labels, engines = ?ctx.policy.engines.iter().map(|k| k.to_string()).collect::<Vec<_>>(), sources = ?ctx.policy.sources, "managed: taking deployments");
    let mut bucket: Option<kv::Store> = None;
    let mut watch: Option<kv::Watch> = None;
    let mut refreshed = Instant::now();
    let mut warned = false;
    while !stop.is_cancelled() {
        if bucket.is_none() {
            // The gateway makes the buckets at its first deployment; until then there is
            // nothing to run. Workers only open them (production NATS lets them read
            // deployments and write status, nothing more).
            match (js.get_key_value(deploy::BUCKET).await, js.get_key_value(deploy::STATUS_BUCKET).await) {
                (Ok(b), Ok(s)) => {
                    bucket = Some(b);
                    m.status = Some(s);
                }
                _ => {
                    if !warned {
                        tracing::info!("managed: no deployments yet; looking every {} s", NO_BUCKET.as_secs());
                        warned = true;
                    }
                }
            }
        }
        if let Some(b) = &bucket {
            if watch.is_none() {
                watch = b.watch_all().await.ok();
            }
            match deploy::read_all::<Deployment>(b).await {
                Ok(all) => {
                    let mine = all
                        .into_iter()
                        .map(|(_, d)| d)
                        .filter(|d| d.targets(&worker, &ctx.labels))
                        .map(|d| (d.name.clone(), d))
                        .collect();
                    m.reconcile(mine).await;
                }
                Err(e) => tracing::warn!(error = %e, "managed: cannot read the deployments; keeping what runs"),
            }
        }
        if refreshed.elapsed() >= deploy::STATUS_EVERY {
            m.refresh().await;
            refreshed = Instant::now();
        }
        let changed = async {
            match watch.as_mut() {
                Some(w) => w.next().await.is_some(),
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = stop.cancelled() => break,
            msg = rx.recv() => if let Some(msg) = msg { m.handle(msg).await },
            open = changed => if !open { watch = None },
            _ = tokio::time::sleep(if bucket.is_some() { RESYNC } else { NO_BUCKET }) => {}
        }
        // Take every queued message before the next pass.
        while let Ok(msg) = rx.try_recv() {
            m.handle(msg).await;
        }
    }
    m.shutdown(&mut rx).await;
}

struct Manager {
    ctx: Arc<Context>,
    units: BTreeMap<String, Unit>,
    status: Option<kv::Store>,
    tx: Option<mpsc::UnboundedSender<Msg>>,
}

impl Manager {
    async fn reconcile(&mut self, desired: BTreeMap<String, Deployment>) {
        // Stop what is no longer wanted, or wanted differently.
        let names: Vec<String> = self.units.keys().cloned().collect();
        for name in names {
            let wanted = desired.get(&name).is_some_and(|d| d.spec == self.units[&name].dep.spec);
            if wanted {
                continue;
            }
            let u = self.units.get_mut(&name).expect("unit");
            match u.phase {
                Phase::Active => {
                    tracing::info!(deployment = %name, "managed: stopping (removed or changed)");
                    u.stop.cancel();
                    u.phase = Phase::Stopping;
                }
                Phase::Stopping => {}
                Phase::Failed { .. } | Phase::Refused => {
                    self.units.remove(&name);
                    self.forget_status(&name).await;
                }
            }
        }
        // Start what is wanted and not running.
        for (name, dep) in desired {
            let due = match self.units.get(&name).map(|u| &u.phase) {
                None | Some(Phase::Refused) => true,
                Some(Phase::Failed { retry_at, .. }) => Instant::now() >= *retry_at,
                Some(Phase::Active) | Some(Phase::Stopping) => false,
            };
            if due {
                self.try_start(dep).await;
            }
        }
    }

    /// Specs and plans of what holds resources now: the `--model`s, then units by name.
    fn running(&self) -> (Vec<ModelSpec>, Vec<Vec<Plan>>) {
        let mut specs = self.ctx.static_specs.clone();
        let mut plans: Vec<Vec<Plan>> = (0..specs.len())
            .map(|i| {
                self.ctx.static_plans.iter().filter(|p| p.spec == i).map(|p| Plan { spec: 0, ..p.clone() }).collect()
            })
            .collect();
        for u in self.units.values() {
            if let (Phase::Active | Phase::Stopping, Some(s)) = (&u.phase, &u.spec) {
                specs.push(s.clone());
                plans.push(u.plans.clone());
            }
        }
        (specs, plans)
    }

    async fn try_start(&mut self, dep: Deployment) {
        let name = dep.name.clone();
        let attempts = self.units.get(&name).map(|u| u.attempts).unwrap_or(0);
        let checked = spec::parse(&dep.spec).and_then(|s| self.ctx.policy.check(&s, &self.ctx.hw).map(|_| s));
        let spec = match checked {
            Ok(s) => s,
            Err(e) => return self.refuse(dep, None, e).await,
        };
        let (mut all, before) = self.running();
        all.push(spec.clone());
        let plans = match engine::plan(&all, &self.ctx.hw) {
            Ok(p) => p,
            Err(e) => return self.refuse(dep, Some(spec), e).await,
        };
        let of = |i: usize| -> Vec<Plan> {
            plans.iter().filter(|p| p.spec == i).map(|p| Plan { spec: 0, ..p.clone() }).collect()
        };
        if let Some(i) = (0..before.len()).find(|&i| of(i) != before[i]) {
            let msg = format!(
                "it would change how '{}' is placed on this worker (GPU memory shares); give the models mem= so they fit side by side",
                all[i].name
            );
            return self.refuse(dep, Some(spec), msg).await;
        }
        let mine = of(all.len() - 1);
        let stop = CancellationToken::new();
        let tx = self.tx.clone().expect("channel");
        let task = tokio::spawn(unit(self.ctx.clone(), name.clone(), spec.clone(), mine.clone(), stop.clone(), tx));
        tracing::info!(deployment = %name, spec = %dep.spec, instances = mine.len(), "managed: starting");
        self.units.insert(
            name,
            Unit {
                dep,
                spec: Some(spec),
                plans: mine,
                phase: Phase::Active,
                stop,
                task: Some(task),
                last: None,
                attempts,
            },
        );
    }

    async fn refuse(&mut self, dep: Deployment, spec: Option<ModelSpec>, why: String) {
        let name = dep.name.clone();
        let same =
            self.units.get(&name).and_then(|u| u.last.as_ref()).is_some_and(|(s, m)| *s == State::Refused && *m == why);
        if !same {
            tracing::warn!(deployment = %name, reason = %why, "managed: refused");
        }
        self.units.insert(
            name.clone(),
            Unit {
                dep,
                spec,
                plans: vec![],
                phase: Phase::Refused,
                stop: CancellationToken::new(),
                task: None,
                last: None,
                attempts: 0,
            },
        );
        self.report(&name, State::Refused, why).await;
    }

    async fn handle(&mut self, msg: Msg) {
        match msg {
            Msg::State(name, state, message) => {
                if let Some(u) = self.units.get_mut(&name).filter(|u| matches!(u.phase, Phase::Active)) {
                    if state == State::Serving {
                        u.attempts = 0;
                    }
                    self.report(&name, state, message).await;
                }
            }
            Msg::Ended(name) => {
                let Some(u) = self.units.get_mut(&name) else { return };
                u.task = None;
                match u.phase {
                    Phase::Stopping => {
                        tracing::info!(deployment = %name, "managed: stopped");
                        self.units.remove(&name);
                        self.forget_status(&name).await;
                    }
                    _ => {
                        // It ended by itself: it failed. Try again later, waiting longer each time.
                        u.attempts += 1;
                        let wait = (RETRY_FIRST * 2u32.saturating_pow(u.attempts - 1)).min(RETRY_MAX);
                        u.phase = Phase::Failed { retry_at: Instant::now() + wait };
                        tracing::warn!(deployment = %name, retry_in_s = wait.as_secs(), "managed: failed; will try again");
                    }
                }
            }
        }
    }

    async fn report(&mut self, name: &str, state: State, message: String) {
        let Some(u) = self.units.get_mut(name) else { return };
        u.last = Some((state, message));
        self.write(name).await;
    }

    async fn write(&self, name: &str) {
        let (Some(store), Some(u)) = (&self.status, self.units.get(name)) else { return };
        let Some((state, message)) = &u.last else { return };
        let status = Status {
            worker: self.ctx.settings.worker_name.clone(),
            deployment: name.to_string(),
            state: *state,
            message: message.chars().take(1000).collect(),
            spec: u.dep.spec.clone(),
            updated_ms: clusfer_proto::now_ms(),
        };
        let key = deploy::status_key(&self.ctx.settings.worker_name, name);
        if let Err(e) = store.put(&key, serde_json::to_vec(&status).unwrap_or_default().into()).await {
            tracing::debug!(deployment = %name, error = %e, "managed: cannot write status");
        }
    }

    /// Write every status again, so none expires while the worker runs.
    async fn refresh(&self) {
        for name in self.units.keys() {
            self.write(name).await;
        }
    }

    async fn forget_status(&self, name: &str) {
        if let Some(store) = &self.status {
            let _ = store.delete(&deploy::status_key(&self.ctx.settings.worker_name, name)).await;
        }
    }

    /// Stop every unit and wait for them (each drains its jobs first).
    async fn shutdown(&mut self, rx: &mut mpsc::UnboundedReceiver<Msg>) {
        let mut tasks = Vec::new();
        for u in self.units.values_mut() {
            u.stop.cancel();
            if let Some(t) = u.task.take() {
                tasks.push(t);
            }
        }
        for t in tasks {
            let _ = t.await;
        }
        while rx.try_recv().is_ok() {}
        let names: Vec<String> = self.units.keys().cloned().collect();
        for name in names {
            self.forget_status(&name).await;
        }
    }
}

/// One deployment's life: install, start, announce, pull, follow health; then, once `stop`
/// fires, drain and stop. Ends early (sending [`Msg::Ended`]) if it cannot start.
async fn unit(
    ctx: Arc<Context>,
    name: String,
    spec: ModelSpec,
    plans: Vec<Plan>,
    stop: CancellationToken,
    tx: mpsc::UnboundedSender<Msg>,
) {
    let say = |state: State, msg: String| {
        let _ = tx.send(Msg::State(name.clone(), state, msg));
    };
    let ended = || {
        let _ = tx.send(Msg::Ended(name.clone()));
    };
    let specs = [spec];
    if ctx.fit_check {
        let fit = tokio::select! {
            r = crate::fit::check(&specs, &plans, &ctx.hw) => r,
            _ = stop.cancelled() => return ended(),
        };
        if let Err(e) = fit {
            say(State::Refused, e);
            return ended();
        }
    }
    say(State::Installing, String::new());
    let programs = tokio::select! {
        r = engine::install(&specs, &plans, &ctx.hw, &ctx.settings) => r,
        _ = stop.cancelled() => return ended(),
    };
    let programs = match programs {
        Ok(p) => p,
        Err(e) => {
            say(State::Failed, e);
            return ended();
        }
    };
    let (stop_engines, stop_health) = (CancellationToken::new(), CancellationToken::new());
    let started = match engine::start(&specs, &plans, &ctx.hw, &programs, &ctx.settings, &stop_engines, &stop_health) {
        Ok(s) => s,
        Err(e) => {
            stop_health.cancel();
            stop_engines.cancel();
            say(State::Failed, e);
            return ended();
        }
    };
    let mut infos: Vec<InstanceInfo> = Vec::new();
    for (names, inst) in started.infos.into_iter().zip(&started.instances) {
        if let Some(first) = names.first() {
            crate::metrics::global().engine(&inst.worker, &first.base_url);
        }
        for info in names {
            if let Err(e) = ctx.announcer.announce(info.clone(), inst.healthy.clone()).await {
                tracing::warn!(deployment = %name, error = %e, "managed: cannot register");
            }
            infos.push(info);
        }
    }
    let mut healthy: Vec<watch::Receiver<bool>> = started.instances.iter().map(|i| i.healthy.clone()).collect();
    let workers: Vec<String> = started.instances.iter().map(|i| i.worker.clone()).collect();
    let stop_pull = CancellationToken::new();
    let mut pulls = Vec::new();
    for (mut inst, overflow) in started.instances.into_iter().zip(started.overflow) {
        if let Some(after) = overflow {
            let primaries = Overflow::primaries_from(ctx.announcer.catalog().clone(), ctx.namespace.clone());
            inst.gate = Some(Arc::new(Overflow::new(after, primaries)));
        }
        if inst.budget.is_some() {
            inst.handoff_to = Some(Overflow::instances_from(ctx.announcer.catalog().clone(), ctx.namespace.clone()));
        }
        pulls.push(tokio::spawn(pull::run(ctx.client.clone(), inst, ctx.opts.clone(), stop_pull.clone())));
    }

    let mut was: Option<bool> = None;
    loop {
        let ok = healthy.iter().all(|h| *h.borrow());
        if was != Some(ok) {
            match (ok, was) {
                (true, _) => say(State::Serving, String::new()),
                (false, None) => say(State::Starting, "loading the model".into()),
                (false, Some(_)) => {
                    say(State::Unhealthy, "the engine is not healthy; it is restarted if it exits".into())
                }
            }
            was = Some(ok);
        }
        let any = futures::future::select_all(healthy.iter_mut().map(|h| Box::pin(h.changed())));
        tokio::select! {
            _ = stop.cancelled() => break,
            (r, _, _) = any => if r.is_err() { tokio::time::sleep(Duration::from_secs(1)).await },
        }
    }

    // Stop taking jobs and finish those in hand, leave the registry, then stop the engines.
    stop_health.cancel();
    stop_pull.cancel();
    for p in pulls {
        let _ = p.await;
    }
    for info in &infos {
        ctx.announcer.withdraw(info).await;
    }
    for w in &workers {
        crate::metrics::global().forget(w);
    }
    stop_engines.cancel();
    for s in started.supervisors {
        let _ = s.await;
    }
    ended();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hw::Accel;

    #[test]
    fn globs() {
        assert!(glob("Qwen/*", "Qwen/Qwen3-8B"));
        assert!(glob("Qwen/*", "Qwen/Qwen3-0.6B-GGUF:Q8_0"));
        assert!(!glob("Qwen/*", "evil/Qwen"));
        assert!(glob("*/*-GGUF:*", "unsloth/GLM-GGUF:Q4_K_M"));
        assert!(glob("/models/*.gguf", "/models/a/b.gguf"));
        assert!(!glob("/models/*.gguf", "/models/a.bin"));
        assert!(glob("ggml-org/whisper.cpp/ggml-?ase.en.bin", "ggml-org/whisper.cpp/ggml-base.en.bin"));
        assert!(glob("*", "anything"));
        assert!(!glob("", "x"));
    }

    #[test]
    fn the_policy_is_strict() {
        let hw = Hardware { accel: Accel::Cpu, gpus: vec![], cpus: 8, mem_mib: 16384 };
        let p = Policy::parse("", "Qwen/*,/models/*").unwrap();
        let check = |s: &str| p.check(&spec::parse(s).unwrap(), &hw);
        assert_eq!(check("q=Qwen/Qwen3-0.6B-GGUF:Q8_0,slots=2,alias=small").unwrap(), Kind::LlamaCpp);
        assert!(check("q=evil/Model-GGUF:Q8_0").unwrap_err().contains("not one this worker loads"));
        assert!(check("q=/models/../etc/x.gguf").is_err(), "no climbing out of an allowed directory");
        assert!(check("q=Qwen/Qwen3-0.6B-GGUF:Q8_0,args=--trust-remote-code").unwrap_err().contains("'args='"));
        assert!(check("q=Qwen/Q-GGUF:Q8_0,lora=x=evil/lora.gguf").is_err(), "adapters too");
        assert!(check("q,engine=external,url=http://x,slots=1").is_err());
        assert!(check("q=Qwen/x,engine=remote,url=https://x,key-env=AWS_SECRET_ACCESS_KEY").is_err());
        assert!(check("q").is_err());
        let e = check("q=Qwen/Qwen3-0.6B-GGUF:Q8_0,map.response.override.provider=x").unwrap_err();
        assert!(e.contains("'map.response.override.provider='"), "request-map overrides stay with the operator: {e}");
        let llama_only = Policy::parse("llamacpp", "*").unwrap();
        assert!(llama_only.check(&spec::parse("w=ggml-org/whisper.cpp/ggml-base.en.bin").unwrap(), &hw).is_err());
        assert!(Policy::parse("remote", "*").is_err());
        assert!(Policy::parse("", "").unwrap_err().contains("--managed-sources"));
    }
}
