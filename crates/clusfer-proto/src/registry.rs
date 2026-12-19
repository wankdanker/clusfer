//! How workers describe their instances in the Lictor registry, and how the gateway and
//! `clusfer status` read them back.
//!
//! Every instance registers under one service name, [`SERVICE`], in the namespace
//! [`DEFAULT_NAMESPACE`] (configurable), with the public model name in metadata and in a
//! `model:<name>` tag. One service name rather than one per model, because Lictor service
//! names allow only letters, digits, `_` and `-`, and model names may contain dots.

use lictor_types::{HealthStatus, ServiceInstance};
use std::collections::{BTreeMap, BTreeSet};

/// The Lictor service name of every clusfer instance.
pub const SERVICE: &str = "clusfer";
/// The Lictor namespace clusfer registers in unless told otherwise.
pub const DEFAULT_NAMESPACE: &str = "clusfer";
/// Lictor's own default bucket prefix, so a Lictor deployment on the same NATS shows clusfer.
pub const DEFAULT_BUCKET_PREFIX: &str = "LICTOR";

/// Metadata keys of an instance registration.
pub mod meta {
    /// Public model name (the queue it serves).
    pub const MODEL: &str = "model";
    /// `llamacpp`, `vllm` or `external`.
    pub const ENGINE: &str = "engine";
    /// Engine release (`b13385`, `0.35.0`), when known.
    pub const ENGINE_VERSION: &str = "engine_version";
    /// What the engine loaded (Hugging Face repo, file or URL).
    pub const SOURCE: &str = "source";
    /// For a LoRA adapter, the model it adapts.
    pub const BASE: &str = "base_model";
    /// `cuda`, `rocm`, `metal` or `cpu`.
    pub const ACCEL: &str = "accel";
    /// GPU indices the instance uses, comma-separated.
    pub const GPUS: &str = "gpus";
    /// Name of the instance's first GPU.
    pub const GPU_NAME: &str = "gpu_name";
    /// Memory of one of the instance's GPUs, in MiB.
    pub const GPU_MEM_MIB: &str = "gpu_mem_mib";
    /// vLLM's share of each GPU's memory.
    pub const MEM: &str = "mem";
    /// Requests in flight at once.
    pub const SLOTS: &str = "slots";
    /// Longest context one request may use, in tokens, when known.
    pub const CONTEXT_LENGTH: &str = "context_length";
    /// API endpoints the engine answers (names from [`super::ENDPOINTS`]), comma-separated;
    /// absent until the worker has probed the engine, `none` if nothing answered.
    pub const ENDPOINTS: &str = "endpoints";
    /// Features found: `tools`, `parallel_tools`, `reasoning`, `vision`, `audio`, `video`.
    pub const FEATURES: &str = "features";
    /// The worker label replies carry (`<worker>/<model>/<n>`).
    pub const WORKER: &str = "worker";
    /// clusfer version of the worker.
    pub const VERSION: &str = "clusfer_version";
    /// `overflow` for an instance that takes a model's jobs only when its other instances
    /// cannot keep up (a paid remote API behind owned hardware); absent otherwise.
    pub const TIER: &str = "tier";
    /// Node metadata: the worker's name (`--name`).
    pub const WORKER_NAME: &str = "worker_name";
    /// Node metadata: the worker's labels, comma-separated.
    pub const LABELS: &str = "labels";
    /// Node metadata: `on` for a worker that runs deployments.
    pub const MANAGED: &str = "managed";
}

/// API endpoints the gateway routes, by the name the registry uses for them.
pub const ENDPOINTS: &[(&str, &str)] = &[
    ("chat", "/v1/chat/completions"),
    ("completions", "/v1/completions"),
    ("embeddings", "/v1/embeddings"),
    ("responses", "/v1/responses"),
    ("rerank", "/v1/rerank"),
    // Speech to text (vLLM with Whisper, whisper.cpp): multipart uploads.
    ("transcriptions", "/v1/audio/transcriptions"),
    ("translations", "/v1/audio/translations"),
    // Decision models (llama.cpp, vidx's VideoJev server): typed answers, no generated text.
    ("systemone", "/v1/systemone"),
];

/// The registry name of an API path, if the gateway routes it.
pub fn endpoint_of(path: &str) -> Option<&'static str> {
    ENDPOINTS.iter().find(|(_, p)| *p == path).map(|(n, _)| *n)
}

/// The tag that marks an instance of `model`.
pub fn model_tag(model: &str) -> String {
    format!("model:{model}")
}

/// FNV-1a: a hash stable across versions and platforms.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3))
}

/// A service id for instance `n` of `model`: Lictor ids allow letters, digits, `_` and `-`,
/// so other characters become `_` and a short hash keeps distinct names distinct.
pub fn service_id(model: &str, n: usize) -> String {
    let clean: String =
        model.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect();
    let clean = clean.trim_start_matches('-');
    let mut id = format!("{}-{n}", &clean[..clean.len().min(100)]);
    if clean != model {
        let hash = fnv1a(model.as_bytes());
        id = format!("{}-{n}-{:08x}", &clean[..clean.len().min(100)], hash as u32);
    }
    id
}

/// Whether an instance counts as serving (passing or warning).
pub fn is_healthy(status: HealthStatus) -> bool {
    matches!(status, HealthStatus::Passing | HealthStatus::Warning)
}

/// What the registry says about one model, across all its instances.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct ModelSummary {
    pub model: String,
    /// Registered instances, healthy or not.
    pub instances: usize,
    /// Instances passing their health checks.
    pub healthy: usize,
    /// Slots of the healthy instances.
    pub slots: usize,
    /// The smallest context length any healthy instance reports (requests longer than this
    /// may fail on some instance), or of any instance when none is healthy.
    pub context_length: Option<u64>,
    /// Endpoints every probed healthy instance answers (a request may land on any of them);
    /// `None` until some healthy instance has been probed.
    pub endpoints: Option<BTreeSet<String>>,
    /// Features every probed healthy instance has.
    pub features: Option<BTreeSet<String>>,
    /// What the instances load: a Hugging Face repo (with its GGUF quant), a file or a URL.
    /// More than one means the name is served by different weights.
    pub sources: BTreeSet<String>,
    /// For a LoRA adapter, the model(s) it adapts.
    pub bases: BTreeSet<String>,
    pub engines: BTreeSet<String>,
    pub accels: BTreeSet<String>,
    pub regions: BTreeSet<String>,
}

/// A comma-separated metadata list (`none` is the empty list).
pub fn list_of(i: &ServiceInstance, key: &str) -> Option<BTreeSet<String>> {
    let v = i.metadata.get(key)?;
    Some(v.split(',').map(str::trim).filter(|x| !x.is_empty() && *x != "none").map(str::to_string).collect())
}

/// The model an instance serves, from its metadata.
pub fn model_of(i: &ServiceInstance) -> Option<&str> {
    i.metadata.get(meta::MODEL).map(String::as_str).filter(|m| !m.is_empty())
}

/// Roll instances up by model.
pub fn summarize(instances: &[ServiceInstance]) -> BTreeMap<String, ModelSummary> {
    let mut out: BTreeMap<String, ModelSummary> = BTreeMap::new();
    let num = |i: &ServiceInstance, k: &str| i.metadata.get(k).and_then(|v| v.parse::<u64>().ok());
    for i in instances {
        let Some(model) = model_of(i) else { continue };
        let s =
            out.entry(model.to_string()).or_insert_with(|| ModelSummary { model: model.into(), ..Default::default() });
        s.instances += 1;
        let healthy = is_healthy(i.status);
        if healthy {
            s.healthy += 1;
            s.slots += num(i, meta::SLOTS).unwrap_or(0) as usize;
        }
        for (set, key) in [
            (&mut s.sources, meta::SOURCE),
            (&mut s.bases, meta::BASE),
            (&mut s.engines, meta::ENGINE),
            (&mut s.accels, meta::ACCEL),
        ] {
            if let Some(v) = i.metadata.get(key).filter(|v| !v.is_empty()) {
                set.insert(v.clone());
            }
        }
        s.regions.insert(i.region.clone());
    }
    // Context: the smallest among healthy instances, else among all.
    for (model, s) in out.iter_mut() {
        let of = |want_healthy: bool| {
            instances
                .iter()
                .filter(|i| model_of(i) == Some(model.as_str()) && (!want_healthy || is_healthy(i.status)))
                .filter_map(|i| num(i, meta::CONTEXT_LENGTH))
                .min()
        };
        s.context_length = of(true).or_else(|| of(false));
        let common = |key: &str| {
            instances
                .iter()
                .filter(|i| model_of(i) == Some(model.as_str()) && is_healthy(i.status))
                .filter_map(|i| list_of(i, key))
                .reduce(|a, b| a.intersection(&b).cloned().collect())
        };
        s.endpoints = common(meta::ENDPOINTS);
        s.features = common(meta::FEATURES);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(model: &str, status: HealthStatus, slots: u64, ctx: Option<u64>, engine: &str) -> ServiceInstance {
        let mut metadata = BTreeMap::new();
        metadata.insert(meta::MODEL.to_string(), model.to_string());
        metadata.insert(meta::SLOTS.to_string(), slots.to_string());
        metadata.insert(meta::ENGINE.to_string(), engine.to_string());
        metadata.insert(meta::ACCEL.to_string(), "cpu".to_string());
        if model == "tiny" {
            metadata.insert(meta::SOURCE.to_string(), "org/tiny-GGUF:Q4_K_M".to_string());
        }
        if let Some(c) = ctx {
            metadata.insert(meta::CONTEXT_LENGTH.to_string(), c.to_string());
            // Instances that report a context in these tests were also probed.
            metadata.insert(meta::ENDPOINTS.to_string(), if c >= 2048 { "chat,completions" } else { "chat" }.into());
            metadata.insert(meta::FEATURES.to_string(), if c == 4096 { "tools,vision" } else { "tools" }.into());
        }
        ServiceInstance {
            namespace: "clusfer".into(),
            region: "dc1".into(),
            service_id: "x".into(),
            service_name: SERVICE.into(),
            address: "127.0.0.1".into(),
            port: 1,
            protocol: "http".into(),
            tags: vec![model_tag(model)],
            metadata,
            status,
            checks: vec![],
            node_id: "n".into(),
            node_hostname: "h".into(),
            node_addresses: vec![],
            node_metadata: BTreeMap::new(),
            generation: "g".into(),
            revision: 1,
        }
    }

    #[test]
    fn rollup_by_model() {
        let list = vec![
            inst("tiny", HealthStatus::Passing, 4, Some(4096), "llamacpp"),
            inst("tiny", HealthStatus::Passing, 2, Some(2048), "llamacpp"),
            inst("tiny", HealthStatus::Critical, 8, Some(1024), "vllm"),
            inst("qwen", HealthStatus::Unknown, 64, None, "vllm"),
        ];
        let s = summarize(&list);
        let tiny = &s["tiny"];
        assert_eq!((tiny.instances, tiny.healthy, tiny.slots), (3, 2, 6));
        assert_eq!(tiny.context_length, Some(2048), "the loading instance's 1024 does not count");
        assert_eq!(tiny.engines.iter().cloned().collect::<Vec<_>>(), vec!["llamacpp", "vllm"]);
        assert_eq!(tiny.sources.iter().cloned().collect::<Vec<_>>(), vec!["org/tiny-GGUF:Q4_K_M"]);
        let set = |v: &[&str]| Some(v.iter().map(|x| x.to_string()).collect::<BTreeSet<_>>());
        assert_eq!(tiny.endpoints, set(&["chat", "completions"]), "only what both healthy instances answer");
        assert_eq!(tiny.features, set(&["tools"]));
        let qwen = &s["qwen"];
        assert_eq!((qwen.endpoints.clone(), qwen.features.clone()), (None, None), "not probed yet");
        assert_eq!((qwen.instances, qwen.healthy, qwen.slots, qwen.context_length), (1, 0, 0, None));
    }

    #[test]
    fn endpoint_names() {
        assert_eq!(endpoint_of("/v1/chat/completions"), Some("chat"));
        assert_eq!(endpoint_of("/v1/rerank"), Some("rerank"));
        assert_eq!(endpoint_of("/v1/nope"), None);
    }

    #[test]
    fn service_ids_are_lictor_identifiers() {
        assert_eq!(service_id("tiny", 0), "tiny-0");
        let a = service_id("qwen3.5-9b", 1);
        let b = service_id("qwen3_5-9b", 1);
        assert!(a.starts_with("qwen3_5-9b-1-"), "{a}");
        assert_ne!(a, b);
        assert_eq!(a, service_id("qwen3.5-9b", 1));
        let long = service_id(&"m".repeat(128), 7);
        assert!(long.len() <= 128);
        for id in [a, b, long] {
            lictor_types::validate::ident("service id", &id).unwrap();
        }
    }
}
