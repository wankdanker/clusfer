//! `clusfer worker`.

use clusfer_worker::spec::{self, ModelSpec};
use clusfer_worker::{HttpEngine, Instance, PullOptions, health, pull};
use clyops::Values;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// The models to serve: `--model` flags, else `CLUSFER_MODEL` (`;`-separated).
pub fn model_specs(v: &Values) -> Result<Vec<ModelSpec>, String> {
    let mut raw: Vec<String> = v.strs("CLUSFER_MODEL_ARG").into_iter().map(str::to_string).collect();
    if raw.is_empty()
        && let Ok(env) = std::env::var("CLUSFER_MODEL")
    {
        raw = env.split(';').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect();
    }
    if raw.is_empty() {
        return Err("no model to serve: pass --model name=source (or set CLUSFER_MODEL)".into());
    }
    let specs: Vec<ModelSpec> = raw.iter().map(|s| spec::parse(s)).collect::<Result<_, _>>()?;
    Ok(specs)
}

pub async fn run(v: &Values) -> Result<(), String> {
    let specs = model_specs(v)?;
    let worker_name = match v.str("CLUSFER_WORKER_NAME") {
        "" => crate::hostname(),
        s => s.to_string(),
    };
    let opts = PullOptions {
        stream_replicas: v.int("CLUSFER_STREAM_REPLICAS") as usize,
        drain_timeout: crate::duration(v, "CLUSFER_DRAIN_TIMEOUT")?,
        ..Default::default()
    };
    let shutdown = CancellationToken::new();

    // Engines are started here (phase 3); for now only servers run by someone else.
    let mut instances = Vec::new();
    for s in &specs {
        let engine = s.get("engine").unwrap_or("auto");
        match engine {
            "external" => {
                let url = s.get("url").ok_or_else(|| format!("model '{}': engine=external needs url=", s.name))?;
                let slots = s
                    .count("slots")?
                    .ok_or_else(|| format!("model '{}': engine=external needs slots= (jobs in flight)", s.name))?;
                let healthy = match s.get("health") {
                    Some("none") => health::always(),
                    Some(h) => health::poll(h.to_string(), Duration::from_secs(2), shutdown.clone()),
                    None => health::poll(
                        format!("{}/health", url.trim_end_matches('/')),
                        Duration::from_secs(2),
                        shutdown.clone(),
                    ),
                };
                instances.push(Instance {
                    model: s.name.clone(),
                    worker: format!("{worker_name}/{}/0", s.name),
                    slots,
                    executor: Arc::new(HttpEngine::new(url)),
                    healthy,
                });
            }
            other => {
                return Err(format!(
                    "model '{}': engine '{other}' is not available yet; use engine=external,url=...,slots=N",
                    s.name
                ));
            }
        }
    }

    let client = crate::connect(v, "worker").await?;
    let mut tasks = Vec::new();
    for inst in instances {
        tasks.push(tokio::spawn(pull::run(client.clone(), inst, opts.clone(), shutdown.clone())));
    }
    crate::shutdown_signal().await;
    tracing::info!("shutting down");
    shutdown.cancel();
    for t in tasks {
        match t.await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => tracing::warn!(error = %e, "pull loop ended with an error"),
            Err(e) => tracing::warn!(error = %e, "pull loop panicked"),
        }
    }
    Ok(())
}
