//! Registering instances in Lictor, over the worker's own NATS connection.
//!
//! Each instance is one Lictor service (name [`registry::SERVICE`]) with its model, engine,
//! hardware and slots in metadata, and an HTTP check on its engine's health URL, so the
//! registry (and the gateway's `/v1/models`) shows what is loading, serving or broken.
//! A worker that stops leaves the registry at once; one that dies drops out when its lease
//! runs out (30 s).

use crate::caps;
use crate::hw::{Accel, Gpu, Hardware};
use clusfer_proto::registry::{self, meta};
use lictor_core::{Agent, AgentConfig, Registry, RegistryConfig};
use lictor_store_nats::NatsStore;
use lictor_types::{CheckDefinition, CheckKind, HealthStatus, HealthUpdate, ServiceRegistration};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::watch;

/// How long a worker-reported health state stays valid; it is reported every
/// [`SELF_HEALTH_EVERY`] and at each change.
pub const SELF_HEALTH_TTL: Duration = Duration::from_secs(30);
pub const SELF_HEALTH_EVERY: Duration = Duration::from_secs(10);

/// Where in the registry clusfer lives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistrySettings {
    pub namespace: String,
    /// Lictor region of this worker (e.g. `gcp-us-east1`, `runpod`, `home`).
    pub region: String,
    pub bucket_prefix: String,
    /// Replicas for the registry buckets if this worker creates them.
    pub replicas: usize,
}

impl Default for RegistrySettings {
    fn default() -> Self {
        RegistrySettings {
            namespace: registry::DEFAULT_NAMESPACE.into(),
            region: "dc1".into(),
            bucket_prefix: registry::DEFAULT_BUCKET_PREFIX.into(),
            replicas: 1,
        }
    }
}

impl RegistrySettings {
    pub fn registry_config(&self) -> RegistryConfig {
        RegistryConfig { bucket_prefix: self.bucket_prefix.clone(), replicas: self.replicas, ..Default::default() }
    }
}

/// What the registry records about one instance.
#[derive(Debug, Clone, PartialEq)]
pub struct InstanceInfo {
    pub model: String,
    pub n: usize,
    pub engine: String,
    pub engine_version: Option<String>,
    pub source: Option<String>,
    /// For a LoRA adapter, the model it adapts.
    pub base: Option<String>,
    pub accel: Accel,
    /// The GPUs it uses.
    pub gpus: Vec<Gpu>,
    pub mem: Option<f64>,
    pub slots: usize,
    pub context_length: Option<u64>,
    /// What the engine answers; `None` until probed.
    pub endpoints: Option<BTreeSet<String>>,
    pub features: Option<BTreeSet<String>>,
    /// The engine's root URL on this machine.
    pub base_url: String,
    /// What Lictor checks; `None` for an engine with no health URL (always passing).
    pub health_url: Option<String>,
    /// The worker label replies carry.
    pub worker: String,
    /// The engine's own name for the model, when it is not `model` (an external server's).
    pub upstream: Option<String>,
    /// `overflow` for an instance that takes jobs only when the others cannot keep up.
    pub tier: Option<String>,
    /// The worker reports this instance's health itself (a Lictor TTL check fed from its
    /// health channel), for engines with no health URL to poll, such as a remote API.
    pub self_health: bool,
}

impl InstanceInfo {
    pub fn service_id(&self) -> String {
        registry::service_id(&self.model, self.n)
    }

    /// Check ids are unique per node, and one engine may serve several model names.
    fn check_id(&self) -> String {
        format!("health-{}", self.service_id()).chars().take(128).collect()
    }

    /// The Lictor registration.
    pub fn registration(&self) -> ServiceRegistration {
        let port = self.base_url.rsplit(':').next().and_then(|p| p.trim_end_matches('/').parse().ok()).unwrap_or(
            match self.base_url.split_once("://") {
                Some(("https", _)) => 443,
                Some(("http", _)) => 80,
                _ => 0,
            },
        );
        let mut r = ServiceRegistration::new(registry::SERVICE, port);
        r.id = Some(self.service_id());
        r.address = Some("127.0.0.1".into());
        r.protocol = Some("http".into());
        r.tags = vec![registry::model_tag(&self.model), format!("engine:{}", self.engine)];
        let m = &mut r.metadata;
        let mut put = |k: &str, v: String| {
            if !v.is_empty() {
                m.insert(k.to_string(), v.chars().take(512).collect());
            }
        };
        put(meta::MODEL, self.model.clone());
        put(meta::ENGINE, self.engine.clone());
        put(meta::ENGINE_VERSION, self.engine_version.clone().unwrap_or_default());
        put(meta::SOURCE, self.source.clone().unwrap_or_default());
        put(meta::BASE, self.base.clone().unwrap_or_default());
        put(meta::ACCEL, self.accel.to_string());
        put(meta::GPUS, self.gpus.iter().map(|g| g.index.to_string()).collect::<Vec<_>>().join(","));
        put(meta::GPU_NAME, self.gpus.first().map(|g| g.name.clone()).unwrap_or_default());
        put(meta::GPU_MEM_MIB, self.gpus.first().map(|g| g.mem_mib.to_string()).unwrap_or_default());
        put(meta::MEM, self.mem.map(|m| m.to_string()).unwrap_or_default());
        put(meta::SLOTS, self.slots.to_string());
        put(meta::CONTEXT_LENGTH, self.context_length.map(|c| c.to_string()).unwrap_or_default());
        let list = |set: &Option<BTreeSet<String>>| match set {
            None => String::new(),
            Some(s) if s.is_empty() => "none".to_string(),
            Some(s) => s.iter().cloned().collect::<Vec<_>>().join(","),
        };
        put(meta::ENDPOINTS, list(&self.endpoints));
        put(meta::FEATURES, list(&self.features));
        put(meta::WORKER, self.worker.clone());
        put(meta::VERSION, env!("CARGO_PKG_VERSION").to_string());
        put(meta::TIER, self.tier.clone().unwrap_or_default());
        if self.self_health {
            let mut check = CheckDefinition::new(CheckKind::Ttl { ttl: SELF_HEALTH_TTL });
            check.id = self.check_id();
            check.name = "worker-reported health".into();
            r.checks.push(check);
        } else if let Some(url) = &self.health_url {
            let mut check = CheckDefinition::new(CheckKind::Http {
                url: url.clone(),
                method: "GET".into(),
                headers: Default::default(),
                tls_skip_verify: false,
            });
            check.id = self.check_id();
            check.name = "engine health".into();
            check.interval = Some(Duration::from_secs(5));
            check.timeout = Some(Duration::from_secs(3));
            r.checks.push(check);
        }
        r
    }
}

/// A node id that survives restarts: kept in `<data-dir>/node-id-<worker>`, so two workers on
/// one machine get different ids when they have different names.
pub fn node_id(data_dir: &Path, worker_name: &str) -> String {
    let clean: String = worker_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .take(80)
        .collect();
    let file = data_dir.join(format!("node-id-{clean}"));
    if let Ok(id) = std::fs::read_to_string(&file) {
        let id = id.trim().to_string();
        if lictor_types::validate::ident("node id", &id).is_ok() {
            return id;
        }
    }
    let id = format!("clusfer-{clean}-{}", &ulid::Ulid::new().to_string().to_lowercase()[20..]);
    if let Err(e) = std::fs::create_dir_all(data_dir).and_then(|()| std::fs::write(&file, &id)) {
        tracing::warn!(file = %file.display(), error = %e, "cannot keep the node id; a restart will register as a new node");
    }
    id
}

/// The embedded Lictor agent.
pub struct Announcer {
    agent: Agent,
}

impl Announcer {
    /// Start an agent for this worker. Node metadata describes the hardware.
    pub async fn start(
        client: async_nats::Client,
        settings: &RegistrySettings,
        node_id: String,
        hw: &Hardware,
    ) -> Result<Arc<Announcer>, String> {
        Self::start_with(client, settings, node_id, hw, BTreeMap::new()).await
    }

    /// [`Announcer::start`] with more node metadata (the worker's name, labels...).
    pub async fn start_with(
        client: async_nats::Client,
        settings: &RegistrySettings,
        node_id: String,
        hw: &Hardware,
        extra: BTreeMap<String, String>,
    ) -> Result<Arc<Announcer>, String> {
        let store = Arc::new(NatsStore::from_client(client));
        let mut cfg = AgentConfig::new(node_id);
        cfg.registry = settings.registry_config();
        cfg.namespace = settings.namespace.clone();
        cfg.region = settings.region.clone();
        cfg.hostname = gethostname::gethostname().to_string_lossy().trim().to_string();
        cfg.agent_version = format!("clusfer {}", env!("CARGO_PKG_VERSION"));
        // Instances come and go with the worker; nothing to adopt from a previous run.
        cfg.reconcile = lictor_core::ReconcilePolicy::Drop;
        cfg.stale_retention = Some(Duration::from_secs(3600));
        let mut node = BTreeMap::new();
        node.insert(meta::ACCEL.to_string(), hw.accel.to_string());
        node.insert("cpus".to_string(), hw.cpus.to_string());
        node.insert("mem_mib".to_string(), hw.mem_mib.to_string());
        node.insert("gpu_count".to_string(), hw.gpus.len().to_string());
        if let Some(g) = hw.gpus.first() {
            node.insert(meta::GPU_NAME.to_string(), g.name.chars().take(512).collect());
            node.insert(meta::GPU_MEM_MIB.to_string(), g.mem_mib.to_string());
        }
        node.insert(meta::VERSION.to_string(), env!("CARGO_PKG_VERSION").to_string());
        for (k, v) in extra {
            node.insert(k, v.chars().take(512).collect());
        }
        cfg.metadata = node;
        let agent = Agent::start(store, cfg).await.map_err(|e| format!("starting the registry agent: {e}"))?;
        Ok(Arc::new(Announcer { agent }))
    }

    /// Register an instance now. Each time its engine turns healthy, register again: that
    /// runs the registry's health check at once instead of at its next interval, so the
    /// registry calls the instance passing as soon as it takes jobs (affinity pins only to
    /// passing instances). The first time, also probe what it can do (endpoints, features,
    /// context length) and register with that, unless `info` already lists its endpoints.
    pub async fn announce(self: &Arc<Self>, info: InstanceInfo, healthy: watch::Receiver<bool>) -> Result<(), String> {
        self.agent
            .register(info.registration())
            .await
            .map_err(|e| format!("registering {}: {e}", info.service_id()))?;
        if info.self_health {
            self.report_health(info.check_id(), healthy.clone());
        }
        let me = self.clone();
        tokio::spawn(async move {
            let mut healthy = healthy;
            let mut info = info;
            loop {
                if healthy.wait_for(|h| *h).await.is_err() {
                    return;
                }
                if let Err(e) = me.agent.register(info.registration()).await {
                    tracing::debug!(instance = %info.service_id(), error = %e, "could not register again");
                }
                if info.endpoints.is_none() {
                    let caps = caps::discover(&info.base_url, info.upstream.as_deref().unwrap_or(&info.model)).await;
                    info = InstanceInfo {
                        context_length: caps.context_length.or(info.context_length),
                        endpoints: Some(caps.endpoints),
                        features: Some(caps.features),
                        ..info
                    };
                    match me.agent.register(info.registration()).await {
                        Ok(_) => tracing::info!(
                            instance = %info.service_id(),
                            endpoints = ?info.endpoints.as_ref().map(|e| e.iter().cloned().collect::<Vec<_>>()),
                            features = ?info.features.as_ref().map(|e| e.iter().cloned().collect::<Vec<_>>()),
                            context_length = ?info.context_length,
                            "capabilities recorded"
                        ),
                        Err(e) => {
                            tracing::warn!(instance = %info.service_id(), error = %e, "could not record capabilities")
                        }
                    }
                }
                if healthy.wait_for(|h| !*h).await.is_err() {
                    return;
                }
            }
        });
        Ok(())
    }

    /// Feed a TTL check from `healthy`: at each change, and often enough that it never expires
    /// while the worker runs.
    fn report_health(self: &Arc<Self>, check_id: String, mut healthy: watch::Receiver<bool>) {
        let me = self.clone();
        tokio::spawn(async move {
            loop {
                let ok = *healthy.borrow_and_update();
                let update = HealthUpdate {
                    check_id: check_id.clone(),
                    status: if ok { HealthStatus::Passing } else { HealthStatus::Critical },
                    output: if ok { "taking jobs" } else { "not taking jobs (see the worker's log)" }.into(),
                };
                if let Err(e) = me.agent.update_health(update).await {
                    tracing::debug!(check = %check_id, error = %e, "could not report health");
                }
                tokio::select! {
                    r = healthy.changed() => if r.is_err() { return },
                    _ = tokio::time::sleep(SELF_HEALTH_EVERY) => {}
                }
            }
        });
    }

    /// The registry as this worker sees it.
    pub fn catalog(&self) -> &Arc<lictor_core::Catalog> {
        self.agent.catalog()
    }

    /// Take an instance out of the registry (a deployment being stopped).
    pub async fn withdraw(&self, info: &InstanceInfo) {
        if let Err(e) = self.agent.deregister(&info.service_id()).await {
            tracing::debug!(instance = %info.service_id(), error = %e, "could not deregister");
        }
    }

    /// Resolves when the agent stops by itself: another process took over its node id.
    pub async fn stopped(&self) {
        self.agent.stopped().await
    }

    pub fn is_fenced(&self) -> bool {
        self.agent.is_fenced()
    }

    /// Leave the registry (instances disappear at once).
    pub async fn shutdown(&self) {
        self.agent.shutdown(true).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info() -> InstanceInfo {
        InstanceInfo {
            model: "qwen3.5".into(),
            n: 1,
            engine: "vllm".into(),
            engine_version: Some("0.35.0".into()),
            source: Some("Qwen/Qwen3.5-9B".into()),
            base: None,
            accel: Accel::Cuda,
            gpus: vec![
                Gpu { index: 2, name: "NVIDIA L40S".into(), mem_mib: 46068 },
                Gpu { index: 3, name: "NVIDIA L40S".into(), mem_mib: 46068 },
            ],
            mem: Some(0.45),
            slots: 64,
            context_length: None,
            endpoints: None,
            features: None,
            base_url: "http://127.0.0.1:41234".into(),
            health_url: Some("http://127.0.0.1:41234/health".into()),
            worker: "gpu-a/qwen3.5/1".into(),
            upstream: None,
            tier: None,
            self_health: false,
        }
    }

    #[test]
    fn registration_carries_what_the_gateway_needs() {
        let r = info().registration();
        r.validate().unwrap();
        assert_eq!(r.name, registry::SERVICE);
        assert_eq!(r.port, 41234);
        assert!(r.tags.contains(&"model:qwen3.5".to_string()));
        let m = &r.metadata;
        assert_eq!(m[meta::MODEL], "qwen3.5");
        assert_eq!(m[meta::GPUS], "2,3");
        assert_eq!(m[meta::SLOTS], "64");
        assert_eq!(m[meta::MEM], "0.45");
        assert!(!m.contains_key(meta::CONTEXT_LENGTH));
        assert!(!m.contains_key(meta::ENDPOINTS), "not probed yet");
        assert_eq!(r.checks.len(), 1);
        assert_eq!(r.checks[0].id, format!("health-{}", info().service_id()));
        lictor_types::validate::ident("check id", &r.checks[0].id).unwrap();
        let mut no_health = info();
        no_health.health_url = None;
        no_health.context_length = Some(8192);
        no_health.endpoints = Some(["chat".to_string(), "completions".to_string()].into());
        no_health.features = Some(BTreeSet::new());
        let r = no_health.registration();
        assert!(r.checks.is_empty());
        assert_eq!(r.metadata[meta::CONTEXT_LENGTH], "8192");
        assert_eq!(r.metadata[meta::ENDPOINTS], "chat,completions");
        assert_eq!(r.metadata[meta::FEATURES], "none");
        let mut remote = info();
        (remote.self_health, remote.tier) = (true, Some("overflow".into()));
        let r = remote.registration();
        r.validate().unwrap();
        assert_eq!(r.checks[0].kind, CheckKind::Ttl { ttl: SELF_HEALTH_TTL }, "not the HTTP check");
        assert_eq!(r.metadata[meta::TIER], "overflow");
        assert!(!info().registration().metadata.contains_key(meta::TIER));
    }

    #[test]
    fn node_ids_persist_per_worker_name() {
        let dir = tempfile::tempdir().unwrap();
        let a = node_id(dir.path(), "gpu box.1");
        assert!(a.starts_with("clusfer-gpu_box_1-"), "{a}");
        lictor_types::validate::ident("node id", &a).unwrap();
        assert_eq!(node_id(dir.path(), "gpu box.1"), a);
        assert_ne!(node_id(dir.path(), "other"), a);
    }

    #[test]
    fn vllm_models_response() {
        let body = serde_json::json!({"object":"list","data":[{"id":"q","max_model_len":32768}]});
        assert_eq!(caps::context_from_models(&body, "q"), Some(32768));
        assert_eq!(caps::context_from_models(&serde_json::json!({"data":[{"id":"q"}]}), "q"), None);
    }
}
