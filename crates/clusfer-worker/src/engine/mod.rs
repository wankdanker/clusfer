//! Engines: which one serves a model, where its instances go, and starting them.
//!
//! A model spec becomes one or more *instances*, each an engine process on its own
//! localhost port (or, for `engine=external`, a server someone else runs). Every instance
//! gets its own pull loop, and serves the model's name plus one per LoRA adapter.

pub mod llamacpp;
pub mod remote;
pub mod vllm;
pub mod whispercpp;

use crate::announce::InstanceInfo;
use crate::hw::{Accel, Hardware};
use crate::spec::ModelSpec;
use crate::{HttpEngine, Instance, health, process};
use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Vllm,
    LlamaCpp,
    WhisperCpp,
    External,
    Remote,
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Kind::Vllm => "vllm",
            Kind::LlamaCpp => "llamacpp",
            Kind::WhisperCpp => "whispercpp",
            Kind::External => "external",
            Kind::Remote => "remote",
        })
    }
}

/// Whether `source` names a GGUF model (llama.cpp's format).
pub fn is_gguf(source: &str) -> bool {
    let lower = source.to_ascii_lowercase();
    lower.ends_with(".gguf")
        || lower.contains("gguf")
        || (source.contains('/') && source.contains(':') && !lower.starts_with("http"))
}

/// The engine for a spec: `engine=` when given, else from the source and the hardware.
pub fn choose(spec: &ModelSpec, hw: &Hardware) -> Result<Kind, String> {
    let name = &spec.name;
    match spec.get("engine").unwrap_or("auto") {
        "external" => return Ok(Kind::External),
        "remote" => return Ok(Kind::Remote),
        "vllm" => return Ok(Kind::Vllm),
        "llamacpp" | "llama.cpp" | "llama" => return Ok(Kind::LlamaCpp),
        "whispercpp" | "whisper.cpp" | "whisper" => return Ok(Kind::WhisperCpp),
        "auto" => {}
        other => {
            return Err(format!(
                "model '{name}': unknown engine '{other}' (vllm, llamacpp, whispercpp, external, remote)"
            ));
        }
    }
    let Some(source) = spec.source.as_deref() else {
        return if spec.get("url").is_some() {
            Ok(Kind::External)
        } else {
            Err(format!("model '{name}': say what to load (--model {name}=org/repo) or give engine=external,url=..."))
        };
    };
    if whispercpp::is_model(source) {
        return Ok(Kind::WhisperCpp);
    }
    if is_gguf(source) {
        return Ok(Kind::LlamaCpp);
    }
    match hw.accel {
        Accel::Cuda => Ok(Kind::Vllm),
        accel => Err(format!(
            "model '{name}': '{source}' is not a GGUF model, and this machine ({accel}) runs llama.cpp, which needs one \
             (e.g. Qwen/Qwen3-0.6B-GGUF:Q8_0). Set engine=vllm to use vLLM anyway{}",
            if accel == Accel::Rocm { " (with a ROCm build of vLLM on PATH or in CLUSFER_VLLM)" } else { "" }
        )),
    }
}

/// One planned instance.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Index into the specs.
    pub spec: usize,
    pub model: String,
    pub kind: Kind,
    /// Instance number within its model, from 0.
    pub n: usize,
    /// GPUs it may use (empty on CPU).
    pub gpus: Vec<usize>,
    /// Share of each GPU's memory (vLLM only).
    pub mem: Option<f64>,
    pub slots: usize,
}

impl Plan {
    pub fn label(&self) -> String {
        format!("{}/{}", self.model, self.n)
    }
}

/// Largest total of `mem` shares allowed on one GPU.
pub const MEM_LIMIT: f64 = 0.95;
/// Default total of `mem` shares on one GPU, split between the vLLM instances on it.
pub const MEM_DEFAULT: f64 = 0.90;

/// Place every spec's instances on the hardware.
pub fn plan(specs: &[ModelSpec], hw: &Hardware) -> Result<Vec<Plan>, String> {
    let mut names = std::collections::BTreeSet::new();
    for n in specs
        .iter()
        .flat_map(|s| std::iter::once(&s.name).chain(s.aliases.iter()).chain(s.loras.iter().map(|l| &l.name)))
    {
        if !names.insert(n) {
            return Err(format!("the model name '{n}' is given twice"));
        }
    }
    let mut plans = Vec::new();
    for (i, s) in specs.iter().enumerate() {
        let kind = choose(s, hw)?;
        s.endpoints()?; // a bad endpoints= fails at start, not after the engine loads
        let name = &s.name;
        let replicas = s.count("replicas")?;
        let slots = s.count("slots")?;
        let mem = match s.get("mem") {
            None => None,
            Some(v) => match v.parse::<f64>() {
                Ok(m) if m > 0.0 && m <= 1.0 => Some(m),
                _ => return Err(format!("model '{name}': mem must be a share between 0 and 1, not '{v}'")),
            },
        };
        if kind == Kind::External {
            let slots =
                slots.ok_or_else(|| format!("model '{name}': engine=external needs slots= (jobs in flight)"))?;
            s.get("url").ok_or_else(|| format!("model '{name}': engine=external needs url="))?;
            plans.push(Plan { spec: i, model: name.clone(), kind, n: 0, gpus: vec![], mem: None, slots });
            continue;
        }
        if kind == Kind::Remote {
            s.get("url").ok_or_else(|| {
                format!("model '{name}': engine=remote needs url= (the API root, e.g. https://openrouter.ai/api/v1)")
            })?;
            if !s.loras.is_empty() {
                return Err(format!("model '{name}': a remote takes no LoRA adapters; give each its own model"));
            }
            let slots = slots.unwrap_or(remote::DEFAULT_SLOTS);
            for n in 0..replicas.unwrap_or(1) {
                plans.push(Plan { spec: i, model: name.clone(), kind, n, gpus: vec![], mem: None, slots });
            }
            continue;
        }
        if !s.headers.is_empty() {
            return Err(format!("model '{name}': header= is for engine=remote"));
        }
        if s.source.is_none() {
            return Err(format!("model '{name}': engine={kind} needs a source (--model {name}=org/repo)"));
        }
        if kind == Kind::Vllm && !matches!(hw.accel, Accel::Cuda | Accel::Rocm) {
            return Err(format!("model '{name}': vLLM needs an NVIDIA or AMD GPU and this machine has {}", hw.accel));
        }
        if kind != Kind::Vllm && mem.is_some() {
            tracing::warn!(model = %name, engine = %kind, "mem= applies to vLLM only; ignored");
        }
        if kind == Kind::WhisperCpp && !s.loras.is_empty() {
            return Err(format!("model '{name}': whisper.cpp takes no LoRA adapters"));
        }
        let slots = slots.unwrap_or(match kind {
            Kind::Vllm => vllm::DEFAULT_SLOTS,
            Kind::WhisperCpp => whispercpp::DEFAULT_SLOTS,
            _ => llamacpp::DEFAULT_SLOTS,
        });
        let pool: Vec<usize> = if !hw.accel.is_gpu() {
            Vec::new()
        } else if let Some(list) = s.get("gpus") {
            let mut pool = Vec::new();
            for g in list.split([',', ':', '+']).map(str::trim).filter(|g| !g.is_empty()) {
                let g: usize = g.parse().map_err(|_| format!("model '{name}': bad GPU '{g}' in gpus="))?;
                if !hw.gpus.iter().any(|x| x.index == g) {
                    return Err(format!("model '{name}': no GPU {g} on this machine (have {:?})", hw.gpu_indices()));
                }
                pool.push(g);
            }
            pool
        } else {
            hw.gpu_indices()
        };
        if pool.is_empty() {
            let replicas = replicas.unwrap_or(1);
            for n in 0..replicas {
                plans.push(Plan { spec: i, model: name.clone(), kind, n, gpus: vec![], mem: None, slots });
            }
            continue;
        }
        // vLLM: one GPU per instance unless tp= says otherwise. llama.cpp: one instance
        // across all the GPUs it may use (it splits layers between them).
        let tp = s.count("tp")?.unwrap_or(match kind {
            Kind::Vllm => 1,
            _ => pool.len(),
        });
        if tp > pool.len() {
            return Err(format!("model '{name}': tp={tp} needs {tp} GPUs and it may use {}", pool.len()));
        }
        let replicas = replicas.unwrap_or((pool.len() / tp).max(1));
        for n in 0..replicas {
            let gpus = (0..tp).map(|j| pool[(n * tp + j) % pool.len()]).collect();
            let mem = if kind == Kind::Vllm { mem } else { None };
            plans.push(Plan { spec: i, model: name.clone(), kind, n, gpus, mem, slots });
        }
    }
    share_memory(&mut plans)?;
    Ok(plans)
}

/// Give vLLM instances without `mem=` an equal part of what is left on their GPUs, and
/// refuse shares that add up past [`MEM_LIMIT`].
fn share_memory(plans: &mut [Plan]) -> Result<(), String> {
    let mut on_gpu: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, p) in plans.iter().enumerate().filter(|(_, p)| p.kind == Kind::Vllm) {
        for g in &p.gpus {
            on_gpu.entry(*g).or_default().push(i);
        }
    }
    for (g, users) in &on_gpu {
        let mut models: Vec<&str> = users.iter().map(|&i| plans[i].model.as_str()).collect();
        models.sort();
        if models.windows(2).any(|w| w[0] == w[1]) {
            tracing::warn!(
                gpu = g,
                "two instances of one model share a GPU: each holds its own weights; one instance with more slots usually batches the same work better"
            );
        }
    }
    for i in 0..plans.len() {
        if plans[i].kind != Kind::Vllm || plans[i].mem.is_some() {
            continue;
        }
        let share = plans[i]
            .gpus
            .iter()
            .map(|g| {
                let users = &on_gpu[g];
                let fixed: f64 = users.iter().filter_map(|&u| plans[u].mem).sum();
                let open = users.iter().filter(|&&u| plans[u].mem.is_none()).count().max(1);
                ((MEM_DEFAULT - fixed) / open as f64).max(0.0)
            })
            .fold(f64::INFINITY, f64::min);
        if share < 0.05 {
            return Err(format!(
                "model '{}': no GPU memory left on GPUs {:?}; lower the other models' mem=",
                plans[i].model, plans[i].gpus
            ));
        }
        plans[i].mem = Some((share * 100.0).floor() / 100.0);
    }
    for (g, users) in &on_gpu {
        let total: f64 = users.iter().filter_map(|&u| plans[u].mem).sum();
        if total > MEM_LIMIT + 1e-9 {
            let parts: Vec<String> =
                users.iter().map(|&u| format!("{}={}", plans[u].label(), plans[u].mem.unwrap_or(0.0))).collect();
            return Err(format!("GPU {g}: memory shares add up to {total:.2} (> {MEM_LIMIT}): {}", parts.join(", ")));
        }
    }
    Ok(())
}

/// Where engines and weights live.
#[derive(Debug, Clone)]
pub struct Settings {
    pub data_dir: PathBuf,
    pub hf_home: PathBuf,
    /// `llama-server` to use instead of finding or installing one.
    pub llama_server: Option<PathBuf>,
    /// `vllm` to use instead of finding or installing one.
    pub vllm: Option<PathBuf>,
    /// `whisper-server` to use instead of finding one on PATH.
    pub whisper_server: Option<PathBuf>,
    pub worker_name: String,
}

impl Settings {
    pub fn engines_dir(&self) -> PathBuf {
        self.data_dir.join("engines")
    }
}

/// The engine programs a plan needs, found or installed.
#[derive(Debug, Clone, Default)]
pub struct Programs {
    pub llama_server: Option<PathBuf>,
    pub vllm: Option<PathBuf>,
    pub whisper_server: Option<PathBuf>,
    /// whisper.cpp model files, by their source.
    pub model_files: BTreeMap<String, PathBuf>,
    /// The pinned release, when the worker installed it (unknown for one found on PATH).
    pub llama_version: Option<String>,
    pub vllm_version: Option<String>,
    /// llama.cpp LoRA adapter files, by their source.
    pub lora_files: BTreeMap<String, PathBuf>,
}

/// Find or install every engine the plans use, and fetch llama.cpp's LoRA adapters.
pub async fn install(
    specs: &[ModelSpec],
    plans: &[Plan],
    hw: &Hardware,
    settings: &Settings,
) -> Result<Programs, String> {
    let mut programs = Programs::default();
    let managed = |p: &PathBuf| p.starts_with(settings.engines_dir());
    if plans.iter().any(|p| p.kind == Kind::LlamaCpp) {
        let bin = llamacpp::ensure(hw, settings).await?;
        programs.llama_version = managed(&bin).then(|| llamacpp::BUILD.to_string());
        programs.llama_server = Some(bin);
    }
    for p in plans.iter().filter(|p| p.kind == Kind::LlamaCpp) {
        for l in &specs[p.spec].loras {
            if !programs.lora_files.contains_key(&l.source) {
                let file = llamacpp::lora_file(&l.source, settings).await?;
                programs.lora_files.insert(l.source.clone(), file);
            }
        }
    }
    if plans.iter().any(|p| p.kind == Kind::WhisperCpp) {
        programs.whisper_server = Some(whispercpp::ensure(settings)?);
    }
    for p in plans.iter().filter(|p| p.kind == Kind::WhisperCpp) {
        if let Some(src) = &specs[p.spec].source
            && !programs.model_files.contains_key(src)
        {
            programs.model_files.insert(src.clone(), whispercpp::model_file(src, settings).await?);
        }
    }
    if plans.iter().any(|p| p.kind == Kind::Vllm) {
        let bin = vllm::ensure(hw, settings).await?;
        programs.vllm_version = managed(&bin).then(|| vllm::VERSION.to_string());
        programs.vllm = Some(bin);
    }
    Ok(programs)
}

/// Engines started by [`start`].
pub struct Started {
    pub instances: Vec<Instance>,
    /// What to register for each instance, in the same order: one per model name it serves.
    pub infos: Vec<Vec<InstanceInfo>>,
    /// Supervisor tasks; they end once the engine-stop token is cancelled and the engines exit.
    pub supervisors: Vec<tokio::task::JoinHandle<()>>,
    /// For each instance, in the same order: `overflow-after` if it is in the overflow tier.
    pub overflow: Vec<Option<Duration>>,
}

const HEALTH_EVERY: Duration = Duration::from_secs(2);

/// Start an engine process per planned instance and build the instances the pull loops serve.
/// `stop_engines` stops the processes; `stop_health` ends the health pollers.
pub fn start(
    specs: &[ModelSpec],
    plans: &[Plan],
    hw: &Hardware,
    programs: &Programs,
    settings: &Settings,
    stop_engines: &CancellationToken,
    stop_health: &CancellationToken,
) -> Result<Started, String> {
    let mut started =
        Started { instances: Vec::new(), infos: Vec::new(), supervisors: Vec::new(), overflow: Vec::new() };
    for p in plans {
        let s = &specs[p.spec];
        let worker = format!("{}/{}", settings.worker_name, p.label());
        let overflow = tier(s)?;
        let mut remote_setup = None;
        let (base, health_url, healthy) = match p.kind {
            Kind::Remote => {
                let setup = remote::Setup::from_spec(s)?;
                let health = remote::Health::new(remote::AUTH_PAUSE);
                let healthy = health.subscribe();
                let base = setup.url.clone();
                remote_setup = Some((setup, health));
                (base, None, healthy)
            }
            Kind::External => {
                let url = s.get("url").unwrap_or_default().trim_end_matches('/').to_string();
                let health_url = match s.get("health") {
                    Some("none") => None,
                    Some(h) => Some(h.to_string()),
                    None => Some(format!("{url}/health")),
                };
                let healthy = match &health_url {
                    None => health::always(),
                    Some(h) => health::poll(h.clone(), HEALTH_EVERY, stop_health.clone()),
                };
                (url, health_url, healthy)
            }
            kind => {
                let port = process::free_port().map_err(|e| format!("no free port for {}: {e}", p.label()))?;
                let spec = match kind {
                    Kind::LlamaCpp => {
                        let loras = s
                            .loras
                            .iter()
                            .map(|l| programs.lora_files.get(&l.source).cloned().ok_or("a LoRA adapter is missing"))
                            .collect::<Result<Vec<_>, _>>()?;
                        llamacpp::command(
                            s,
                            p,
                            hw,
                            programs.llama_server.as_ref().ok_or("llama.cpp is not installed")?,
                            port,
                            settings,
                            &loras,
                        )?
                    }
                    Kind::WhisperCpp => whispercpp::command(
                        s,
                        p,
                        hw,
                        programs.whisper_server.as_ref().ok_or("whisper-server was not found")?,
                        s.source
                            .as_ref()
                            .and_then(|src| programs.model_files.get(src))
                            .ok_or("the whisper.cpp model is missing")?,
                        port,
                        plans.iter().filter(|q| q.spec == p.spec).count(),
                    )?,
                    _ => {
                        vllm::command(s, p, hw, programs.vllm.as_ref().ok_or("vLLM is not installed")?, port, settings)?
                    }
                };
                started.supervisors.push(tokio::spawn(process::supervise(spec, worker.clone(), stop_engines.clone())));
                let base = format!("http://127.0.0.1:{port}");
                let health_url = format!("{base}/health");
                let healthy = health::poll(health_url.clone(), HEALTH_EVERY, stop_health.clone());
                (base, Some(health_url), healthy)
            }
        };
        let context_length = match p.kind {
            // llama.cpp's per-slot context is what the worker sets; a shared one is all of it.
            Kind::LlamaCpp if s.get("kv") == Some("shared") => Some(llamacpp::context(s, p.slots)?),
            Kind::LlamaCpp => Some(s.count("max-len")?.unwrap_or(llamacpp::DEFAULT_MAX_LEN) as u64),
            _ => s.count("max-len")?.map(|n| n as u64),
        };
        // whisper.cpp serves speech to text and nothing else, so there is nothing to probe;
        // a remote is not probed (it may charge for it), so it says chat unless told otherwise.
        let endpoints = match (s.endpoints()?, p.kind) {
            (None, Kind::WhisperCpp) => Some(["transcriptions".to_string(), "translations".to_string()].into()),
            (None, Kind::Remote) => Some(["chat".to_string()].into()),
            (e, _) => e,
        };
        let base_info = InstanceInfo {
            model: p.model.clone(),
            base: None,
            n: p.n,
            engine: p.kind.to_string(),
            engine_version: match p.kind {
                Kind::LlamaCpp => programs.llama_version.clone(),
                Kind::Vllm => programs.vllm_version.clone(),
                Kind::WhisperCpp | Kind::External | Kind::Remote => None,
            },
            // Only the remote's origin: its path may carry settings from the environment.
            source: match &remote_setup {
                Some((r, _)) => Some(format!("{} at {}", r.upstream, remote::origin(&r.url))),
                None => s.source.clone().or_else(|| s.get("url").map(str::to_string)),
            },
            accel: hw.accel,
            gpus: hw.gpus.iter().filter(|g| p.gpus.contains(&g.index)).cloned().collect(),
            mem: p.mem,
            slots: p.slots,
            context_length,
            features: endpoints.as_ref().map(|_| Default::default()),
            endpoints,
            base_url: if remote_setup.is_some() { remote::origin(&base) } else { base.clone() },
            health_url,
            worker: worker.clone(),
            upstream: None,
            tier: overflow.map(|_| crate::overflow::TIER.to_string()),
            self_health: remote_setup.is_some(),
        };
        // Each adapter is its own model on the same instance. llama.cpp loads them all and is
        // told on every request which to apply: none for the model itself (it would apply
        // them all otherwise), just the one for an adapter's name. vLLM and external servers
        // serve each adapter under its name already.
        let mut infos = vec![base_info.clone()];
        let mut adapters = std::collections::HashMap::new();
        let scales = |on: Option<usize>| {
            let list: Vec<_> = (0..s.loras.len())
                .map(|id| serde_json::json!({ "id": id, "scale": if Some(id) == on { 1.0 } else { 0.0 } }))
                .collect();
            serde_json::json!({ "lora": list })
        };
        if p.kind == Kind::LlamaCpp && !s.loras.is_empty() {
            adapters.insert(p.model.clone(), scales(None));
        }
        // The name the engine knows the model by: a remote's own name for it, or an external
        // server's when the spec gives one (a llama.cpp router serves several models and
        // answers only to the names it lists).
        let engine_name = match (&remote_setup, p.kind, &s.source) {
            (Some((r, _)), _, _) => r.upstream.clone(),
            (None, Kind::External, Some(src)) => src.clone(),
            _ => p.model.clone(),
        };
        if engine_name != p.model {
            adapters.insert(p.model.clone(), serde_json::json!({ "model": engine_name }));
            for info in &mut infos {
                info.upstream = Some(engine_name.clone());
            }
        }
        // Aliases are more names for the model itself, each its own queue. The engine knows the
        // model by its first name (vLLM refuses any other), so requests say that one.
        for alias in &s.aliases {
            infos.push(InstanceInfo { model: alias.clone(), ..infos[0].clone() });
            let mut fields = match adapters.get(&p.model) {
                Some(serde_json::Value::Object(f)) => f.clone(),
                _ => serde_json::Map::new(),
            };
            fields.insert("model".into(), engine_name.clone().into());
            adapters.insert(alias.clone(), fields.into());
        }
        for (i, l) in s.loras.iter().enumerate() {
            infos.push(InstanceInfo {
                model: l.name.clone(),
                base: Some(p.model.clone()),
                source: Some(l.source.clone()),
                ..base_info.clone()
            });
            if p.kind == Kind::LlamaCpp {
                adapters.insert(l.name.clone(), scales(Some(i)));
            }
        }
        let models: Vec<String> = infos.iter().map(|i| i.model.clone()).collect();
        started.infos.push(infos);
        let shown = if remote_setup.is_some() { remote::origin(&base) } else { base.clone() };
        tracing::info!(instance = %p.label(), engine = %p.kind, models = ?models, gpus = ?p.gpus, mem = ?p.mem, slots = p.slots, url = %shown, tier = ?overflow.map(|_| crate::overflow::TIER), "instance planned");
        let base_for_budget = base.clone();
        let mut engine = HttpEngine::new(base).with_adapters(adapters);
        if p.kind == Kind::WhisperCpp {
            engine = engine.with_translate_at(whispercpp::PATH);
        }
        if let Some(map) =
            crate::request_map::RequestMap::for_spec(s).map_err(|e| format!("model '{}': {e}", s.name))?
        {
            engine = engine.with_request_map(map);
        }
        let executor: Arc<dyn crate::Executor> = match remote_setup {
            Some((r, health)) => {
                Arc::new(remote::RemoteEngine::new(engine.api_base().with_headers(r.headers), r.credential, health))
            }
            None => Arc::new(engine),
        };
        let budget = match p.kind {
            Kind::LlamaCpp => crate::budget::from_spec(s, Some(llamacpp::context(s, p.slots)?), Some(base_for_budget))?,
            Kind::External => crate::budget::from_spec(s, None, Some(base_for_budget))?,
            _ => match crate::budget::from_spec(s, None, None)? {
                Some(_) => {
                    return Err(format!("model '{}': a token budget is for engine=llamacpp or external", s.name));
                }
                None => None,
            },
        };
        if let Some(b) = &budget {
            tracing::info!(instance = %p.label(), tokens = b.total(), handoff_after = ?b.handoff_after(), "token budget");
        }
        started.instances.push(Instance {
            models,
            worker,
            slots: p.slots,
            executor,
            healthy,
            gate: None,
            budget: budget.map(Arc::new),
            handoff_to: None,
        });
        started.overflow.push(overflow);
    }
    Ok(started)
}

/// `overflow-after` for a spec in the overflow tier (`tier=overflow`), `None` otherwise.
fn tier(s: &ModelSpec) -> Result<Option<Duration>, String> {
    let name = &s.name;
    match s.get("tier") {
        None | Some("primary") => {
            if s.get("overflow-after").is_some() {
                return Err(format!("model '{name}': overflow-after= needs tier=overflow"));
            }
            Ok(None)
        }
        Some(crate::overflow::TIER) => match s.get("overflow-after") {
            None => Ok(Some(crate::overflow::DEFAULT_AFTER)),
            Some(v) => {
                crate::overflow::parse_duration(v).map(Some).map_err(|e| format!("model '{name}': overflow-after: {e}"))
            }
        },
        Some(other) => Err(format!("model '{name}': tier={other} is not known (overflow, primary)")),
    }
}

/// Extra engine arguments from `args=`, split on whitespace.
pub fn extra_args(spec: &ModelSpec) -> Vec<String> {
    spec.get("args").map(|a| a.split_whitespace().map(str::to_string).collect()).unwrap_or_default()
}

/// Environment variables that limit an engine to its GPUs.
pub fn visible_devices(accel: Accel, gpus: &[usize]) -> Vec<(String, String)> {
    if gpus.is_empty() {
        return Vec::new();
    }
    let list = gpus.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
    let names: &[&str] = match accel {
        Accel::Cuda => &["CUDA_VISIBLE_DEVICES"],
        Accel::Rocm => &["HIP_VISIBLE_DEVICES"],
        _ => &[],
    };
    names.iter().map(|n| (n.to_string(), list.clone())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hw::Gpu;
    use crate::spec::parse;

    fn gpus(n: usize, accel: Accel) -> Hardware {
        Hardware {
            accel,
            gpus: (0..n).map(|i| Gpu { index: i, name: "G".into(), mem_mib: 98304 }).collect(),
            cpus: 16,
            mem_mib: 65536,
        }
    }
    fn cpu() -> Hardware {
        Hardware { accel: Accel::Cpu, gpus: vec![], cpus: 8, mem_mib: 16384 }
    }
    #[tokio::test]
    async fn an_alias_is_its_own_queue_and_reaches_the_engine_by_the_first_name() {
        crate::install_crypto();
        // An OpenAI-style server that says which model each request named.
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(|body: axum::body::Bytes| async move {
                let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
                axum::Json(serde_json::json!({"model": v["model"]}))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let specs = vec![parse(&format!("qwen,engine=external,url={url},slots=2,health=none,alias=ccr.qwen")).unwrap()];
        let plans = plan(&specs, &cpu()).unwrap();
        let settings = Settings {
            data_dir: "/d".into(),
            hf_home: "/d/hf".into(),
            llama_server: None,
            vllm: None,
            whisper_server: None,
            worker_name: "box".into(),
        };
        let stop = CancellationToken::new();
        let started = start(&specs, &plans, &cpu(), &Programs::default(), &settings, &stop, &stop).unwrap();
        let inst = &started.instances[0];
        assert_eq!(inst.models, ["qwen", "ccr.qwen"]);
        let names: Vec<_> = started.infos[0].iter().map(|i| (i.model.as_str(), i.base.as_deref())).collect();
        assert_eq!(names, [("qwen", None), ("ccr.qwen", None)]);
        for asked in ["qwen", "ccr.qwen"] {
            let job = clusfer_proto::Job {
                id: "j".into(),
                model: asked.into(),
                path: "/v1/chat/completions".into(),
                reply_to: "r".into(),
                deadline_ms: clusfer_proto::now_ms() + 10_000,
                content_type: "application/json".into(),
                key_id: String::new(),
                body: bytes::Bytes::from(format!(r#"{{"model":"{asked}","messages":[]}}"#)),
                body_ref: None,
            };
            let crate::Body::Whole(b) = inst.executor.run(&job).await.unwrap().body else { panic!("a stream") };
            assert_eq!(serde_json::from_slice::<serde_json::Value>(&b).unwrap()["model"], "qwen", "asked {asked}");
        }
        assert!(plan(&[specs[0].clone(), parse("ccr.qwen,engine=external,url=x,slots=1").unwrap()], &cpu()).is_err());

        // An external server that knows the model by another name (a llama.cpp router): the
        // source is that name, and every request and probe uses it.
        let specs = vec![
            parse(&format!("nemo=org/Nemo-GGUF:MXFP4,engine=external,url={url},slots=1,health=none,alias=n2")).unwrap(),
        ];
        let plans = plan(&specs, &cpu()).unwrap();
        let started = start(&specs, &plans, &cpu(), &Programs::default(), &settings, &stop, &stop).unwrap();
        let ups: Vec<_> = started.infos[0].iter().map(|i| i.upstream.as_deref()).collect();
        assert_eq!(ups, [Some("org/Nemo-GGUF:MXFP4"); 2]);
        for asked in ["nemo", "n2"] {
            let mut job = clusfer_proto::Job {
                id: "j".into(),
                model: asked.into(),
                path: "/v1/chat/completions".into(),
                reply_to: "r".into(),
                deadline_ms: clusfer_proto::now_ms() + 10_000,
                content_type: "application/json".into(),
                key_id: String::new(),
                body: bytes::Bytes::new(),
                body_ref: None,
            };
            job.body = bytes::Bytes::from(format!(r#"{{"model":"{asked}","messages":[]}}"#));
            let crate::Body::Whole(b) = started.instances[0].executor.run(&job).await.unwrap().body else {
                panic!("a stream")
            };
            let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
            assert_eq!(v["model"], "org/Nemo-GGUF:MXFP4", "asked {asked}");
        }
    }

    fn specs(list: &[&str]) -> Vec<ModelSpec> {
        list.iter().map(|s| parse(s).unwrap()).collect()
    }

    #[test]
    fn engine_choice() {
        let s = |x: &str| parse(x).unwrap();
        assert_eq!(choose(&s("t=Qwen/Qwen3-0.6B-GGUF:Q8_0"), &cpu()).unwrap(), Kind::LlamaCpp);
        assert_eq!(choose(&s("t=/models/x.gguf"), &gpus(1, Accel::Cuda)).unwrap(), Kind::LlamaCpp);
        assert_eq!(choose(&s("t=Qwen/Qwen3-0.6B"), &gpus(1, Accel::Cuda)).unwrap(), Kind::Vllm);
        assert!(choose(&s("t=Qwen/Qwen3-0.6B"), &cpu()).unwrap_err().contains("GGUF"));
        assert_eq!(choose(&s("t=Qwen/Qwen3-0.6B,engine=vllm"), &cpu()).unwrap(), Kind::Vllm);
        assert_eq!(choose(&s("t,url=http://x:1"), &cpu()).unwrap(), Kind::External);
        assert!(choose(&s("t"), &cpu()).is_err());
        assert!(choose(&s("t=a/b,engine=sglang"), &cpu()).is_err());
    }

    #[test]
    fn cpu_llamacpp_defaults() {
        let p = plan(&specs(&["tiny=Qwen/Qwen3-0.6B-GGUF:Q8_0"]), &cpu()).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(
            (p[0].kind, p[0].gpus.len(), p[0].slots, p[0].mem),
            (Kind::LlamaCpp, 0, llamacpp::DEFAULT_SLOTS, None)
        );
        let p = plan(&specs(&["tiny=a/b-GGUF:Q4,replicas=2,slots=3"]), &cpu()).unwrap();
        assert_eq!(p.iter().map(|p| (p.n, p.slots)).collect::<Vec<_>>(), vec![(0, 3), (1, 3)]);
    }

    #[test]
    fn vllm_one_instance_per_gpu() {
        let p = plan(&specs(&["q=Qwen/Qwen3-8B"]), &gpus(4, Accel::Cuda)).unwrap();
        assert_eq!(p.iter().map(|p| p.gpus.clone()).collect::<Vec<_>>(), vec![vec![0], vec![1], vec![2], vec![3]]);
        assert!(p.iter().all(|p| p.mem == Some(0.9)));
        let p = plan(&specs(&["q=Qwen/Qwen3-32B,tp=2"]), &gpus(4, Accel::Cuda)).unwrap();
        assert_eq!(p.iter().map(|p| p.gpus.clone()).collect::<Vec<_>>(), vec![vec![0, 1], vec![2, 3]]);
        assert!(plan(&specs(&["q=a/b,tp=8"]), &gpus(4, Accel::Cuda)).is_err());
    }

    #[test]
    fn two_models_share_one_gpu() {
        let hw = gpus(1, Accel::Cuda);
        let p = plan(&specs(&["chat=a/b,mem=0.55", "embed=c/d,mem=0.30"]), &hw).unwrap();
        assert_eq!(p.iter().map(|p| p.mem).collect::<Vec<_>>(), vec![Some(0.55), Some(0.30)]);
        // Unset shares split what is left of the default.
        let p = plan(&specs(&["chat=a/b,mem=0.5", "embed=c/d"]), &hw).unwrap();
        assert_eq!(p[1].mem, Some(0.4));
        let p = plan(&specs(&["chat=a/b", "embed=c/d"]), &hw).unwrap();
        assert_eq!(p.iter().map(|p| p.mem).collect::<Vec<_>>(), vec![Some(0.45), Some(0.45)]);
        let err = plan(&specs(&["chat=a/b,mem=0.7", "embed=c/d,mem=0.3"]), &hw).unwrap_err();
        assert!(err.contains("add up to 1.00"), "{err}");
    }

    #[test]
    fn gpu_lists_and_errors() {
        let hw = gpus(4, Accel::Cuda);
        let p = plan(&specs(&[r#"q=a/b,gpus="2,3""#]), &hw).unwrap();
        assert_eq!(p.iter().map(|p| p.gpus.clone()).collect::<Vec<_>>(), vec![vec![2], vec![3]]);
        let p = plan(&specs(&["q=a/b,gpus=1:2,tp=2"]), &hw).unwrap();
        assert_eq!(p[0].gpus, vec![1, 2]);
        assert!(plan(&specs(&["q=a/b,gpus=7"]), &hw).unwrap_err().contains("no GPU 7"));
        assert!(plan(&specs(&["q=a/b,mem=1.5"]), &hw).is_err());
        assert!(plan(&specs(&["q=a/b,engine=vllm"]), &cpu()).unwrap_err().contains("needs an NVIDIA or AMD GPU"));
        assert!(plan(&specs(&["q,engine=llamacpp"]), &cpu()).unwrap_err().contains("needs a source"));
    }

    #[test]
    fn llamacpp_on_gpus_uses_them_all() {
        let p = plan(&specs(&["t=a/b-GGUF:Q4_K_M"]), &gpus(2, Accel::Rocm)).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].gpus, vec![0, 1]);
        assert_eq!(p[0].mem, None);
    }

    #[test]
    fn external_needs_url_and_slots() {
        assert!(plan(&specs(&["t,engine=external,url=http://x"]), &cpu()).is_err());
        let p = plan(&specs(&["t,engine=external,url=http://x,slots=2"]), &cpu()).unwrap();
        assert_eq!((p[0].kind, p[0].slots), (Kind::External, 2));
    }
}
