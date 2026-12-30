//! `clusfer worker`.

use clusfer_proto::registry::meta;
use clusfer_worker::announce::{self, Announcer};
use clusfer_worker::engine::{self, Settings};
use clusfer_worker::hw::{self, Accel};
use clusfer_worker::overflow::Overflow;
use clusfer_worker::spec::{self, ModelSpec};
use clusfer_worker::{PullOptions, managed, pull};
use clyops::Values;
use std::path::PathBuf;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// The models to serve: `--model` flags, else `CLUSFER_MODEL` (`;`-separated).
pub fn model_specs(v: &Values) -> Result<Vec<ModelSpec>, String> {
    let managed = v.bool("CLUSFER_MANAGED");
    let mut raw: Vec<String> = v.strs("CLUSFER_MODEL_ARG").into_iter().map(str::to_string).collect();
    if raw.is_empty()
        && let Ok(env) = std::env::var("CLUSFER_MODEL")
    {
        raw = env.split(';').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect();
    }
    if raw.is_empty() && !managed {
        return Err("no model to serve: pass --model name=source (or set CLUSFER_MODEL), or --managed".into());
    }
    let specs: Vec<ModelSpec> = raw.iter().map(|s| spec::parse(s)).collect::<Result<_, _>>()?;
    Ok(specs)
}

/// `--label` flags, else `CLUSFER_LABELS` (comma-separated).
fn labels(v: &Values) -> Result<std::collections::BTreeSet<String>, String> {
    let mut raw: Vec<String> = v.strs("CLUSFER_LABEL_ARG").into_iter().map(str::to_string).collect();
    if raw.is_empty()
        && let Ok(env) = std::env::var("CLUSFER_LABELS")
    {
        raw = env.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect();
    }
    raw.iter().try_for_each(|l| clusfer_proto::deploy::validate_label(l))?;
    Ok(raw.into_iter().collect())
}

/// `--data-dir`, else `/var/lib/clusfer` as root, else the user's data directory.
fn data_dir(v: &Values) -> PathBuf {
    match v.str("CLUSFER_DATA_DIR") {
        "" => default_data_dir(),
        s => PathBuf::from(s),
    }
}

fn default_data_dir() -> PathBuf {
    #[cfg(unix)]
    // SAFETY: geteuid has no preconditions.
    if unsafe { libc::geteuid() } == 0 {
        return PathBuf::from("/var/lib/clusfer");
    }
    if cfg!(windows)
        && let Some(d) = std::env::var_os("LOCALAPPDATA")
    {
        return PathBuf::from(d).join("clusfer");
    }
    if let Some(d) = std::env::var_os("XDG_DATA_HOME").filter(|d| !d.is_empty()) {
        return PathBuf::from(d).join("clusfer");
    }
    match std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        Some(home) => PathBuf::from(home).join(".local").join("share").join("clusfer"),
        None => PathBuf::from(".clusfer"),
    }
}

fn optional_path(v: &Values, var: &str) -> Option<PathBuf> {
    Some(v.str(var)).filter(|s| !s.is_empty()).map(PathBuf::from)
}

pub async fn run(v: &Values) -> Result<(), String> {
    let specs = model_specs(v)?;
    let labels = labels(v)?;
    let managed = v.bool("CLUSFER_MANAGED");
    let policy = if managed {
        Some(managed::Policy::parse(v.str("CLUSFER_MANAGED_ENGINES"), v.str("CLUSFER_MANAGED_SOURCES"))?)
    } else {
        None
    };
    let force = match v.str("CLUSFER_ACCEL") {
        "auto" | "" => None,
        s => Some(s.parse::<Accel>()?),
    };
    let hw = hw::detect(force);
    tracing::info!(hardware = %hw.summary(), "detected");
    let plans = engine::plan(&specs, &hw)?;
    if v.str("CLUSFER_FIT_CHECK") != "off" {
        clusfer_worker::fit::check(&specs, &plans, &hw).await?;
    }

    let data_dir = data_dir(v);
    let settings = Settings {
        hf_home: optional_path(v, "CLUSFER_HF_HOME").unwrap_or_else(|| data_dir.join("hf")),
        data_dir,
        llama_server: optional_path(v, "CLUSFER_LLAMA_SERVER"),
        vllm: optional_path(v, "CLUSFER_VLLM"),
        whisper_server: optional_path(v, "CLUSFER_WHISPER_SERVER"),
        worker_name: match v.str("CLUSFER_WORKER_NAME") {
            "" => crate::hostname(),
            s => s.to_string(),
        },
    };
    let programs = engine::install(&specs, &plans, &hw, &settings).await?;
    if v.bool("CLUSFER_INSTALL_ONLY") {
        tracing::info!(data_dir = %settings.data_dir.display(), "engines installed");
        return Ok(());
    }

    let opts = PullOptions {
        stream_replicas: v.int("CLUSFER_STREAM_REPLICAS") as usize,
        drain_timeout: crate::duration(v, "CLUSFER_DRAIN_TIMEOUT")?,
        ..Default::default()
    };
    // Pull loops stop first and drain their jobs; engines stop after them.
    let shutdown = CancellationToken::new();
    let stop_engines = CancellationToken::new();
    let started = engine::start(&specs, &plans, &hw, &programs, &settings, &stop_engines, &shutdown)?;
    let fit_check = v.str("CLUSFER_FIT_CHECK") != "off";

    let registry = crate::registry_settings(v);
    let node_id = announce::node_id(&settings.data_dir, &settings.worker_name);
    let infos = started.infos;
    let result = async {
        let client = crate::connect(v, "worker").await?;
        let mut node = std::collections::BTreeMap::new();
        node.insert(meta::WORKER_NAME.to_string(), settings.worker_name.clone());
        node.insert(meta::LABELS.to_string(), labels.iter().cloned().collect::<Vec<_>>().join(","));
        node.insert(meta::MANAGED.to_string(), if managed { "on" } else { "off" }.to_string());
        let announcer = Announcer::start_with(client.clone(), &registry, node_id.clone(), &hw, node).await?;
        tracing::info!(node = %node_id, namespace = %registry.namespace, region = %registry.region, "registered with Lictor");
        for (names, inst) in infos.into_iter().zip(&started.instances) {
            // A remote's /metrics is not the worker's to pass through.
            if let Some(first) = names.first().filter(|i| i.engine != "remote") {
                clusfer_worker::metrics::global().engine(&inst.worker, &first.base_url);
            }
            for info in names {
                announcer.announce(info, inst.healthy.clone()).await?;
            }
        }
        let mut tasks = Vec::new();
        if let Some(addr) = Some(v.str("CLUSFER_METRICS_LISTEN")).filter(|a| !a.is_empty()) {
            let listener = clusfer_worker::metrics::bind(addr).await?;
            let stop = stop_engines.clone();
            let token = Some(v.str("CLUSFER_METRICS_TOKEN").to_string()).filter(|t| !t.is_empty());
            tokio::spawn(async move {
                if let Err(e) = clusfer_worker::metrics::serve(listener, token, stop).await {
                    tracing::warn!(error = %e, "metrics listener stopped");
                }
            });
        }
        for (mut inst, overflow) in started.instances.into_iter().zip(started.overflow) {
            if let Some(after) = overflow {
                let primaries = Overflow::primaries_from(announcer.catalog().clone(), registry.namespace.clone());
                inst.gate = Some(Arc::new(Overflow::new(after, primaries)));
            }
            if inst.budget.is_some() {
                inst.handoff_to = Some(Overflow::instances_from(announcer.catalog().clone(), registry.namespace.clone()));
            }
            tasks.push(tokio::spawn(pull::run(client.clone(), inst, opts.clone(), shutdown.clone())));
        }
        let managed_task = policy.map(|policy| {
            let ctx = Arc::new(managed::Context {
                client: client.clone(),
                announcer: announcer.clone(),
                hw: hw.clone(),
                settings: settings.clone(),
                opts: opts.clone(),
                namespace: registry.namespace.clone(),
                fit_check,
                labels: labels.clone(),
                policy,
                static_specs: specs.clone(),
                static_plans: plans.clone(),
            });
            tokio::spawn(managed::run(ctx, shutdown.clone()))
        });
        let fenced = tokio::select! {
            _ = crate::shutdown_signal() => false,
            _ = announcer.stopped() => true,
        };
        if fenced {
            tracing::error!(node = %node_id, "another worker took over this node id (same --name and data directory?); stopping");
        }
        tracing::info!("shutting down");
        // Leave the registry first, so the gateway stops listing us while jobs drain.
        announcer.shutdown().await;
        shutdown.cancel();
        for t in tasks {
            match t.await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => tracing::warn!(error = %e, "pull loop ended with an error"),
                Err(e) => tracing::warn!(error = %e, "pull loop panicked"),
            }
        }
        if let Some(t) = managed_task {
            let _ = t.await;
        }
        if fenced {
            return Err(format!("node id {node_id} was taken over by another worker"));
        }
        Ok::<(), String>(())
    }
    .await;
    shutdown.cancel();
    stop_engines.cancel();
    for s in started.supervisors {
        let _ = s.await;
    }
    result
}
