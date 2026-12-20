//! The deployments API (`deploy` scope): what managed workers are told to run.
//!
//! - `GET /v1/clusfer/deployments`: every deployment, with each targeted worker's report.
//! - `GET /v1/clusfer/deployments/{name}`: one.
//! - `PUT /v1/clusfer/deployments/{name}`: create or replace, from `{"spec", "workers", "labels"}`.
//! - `DELETE /v1/clusfer/deployments/{name}`: workers drain and stop it.
//! - `GET /v1/clusfer/workers`: registered workers, with their labels and whether they are managed.

use crate::{Gateway, Scope, denied, error};
use async_nats::jetstream::kv;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use clusfer_proto::deploy::{self, Deployment, Status};
use clusfer_proto::registry::meta;
use serde_json::{Value, json};
use std::sync::Arc;

/// The body of a PUT.
#[derive(serde::Deserialize)]
struct Put {
    spec: String,
    #[serde(default)]
    workers: Vec<String>,
    #[serde(default)]
    labels: Vec<String>,
}

fn unavailable(e: String) -> Response {
    error(StatusCode::SERVICE_UNAVAILABLE, "api_error", &format!("deployments are unavailable: {e}"))
}

fn view(d: &Deployment, statuses: &[Status]) -> Value {
    let mut v = serde_json::to_value(d).unwrap_or(Value::Null);
    let mine: Vec<&Status> = statuses.iter().filter(|s| s.deployment == d.name).collect();
    v["status"] = json!(mine);
    v
}

impl Gateway {
    async fn buckets(&self) -> Result<&(kv::Store, kv::Store), String> {
        self.deploy
            .get_or_try_init(|| async {
                let d = deploy::bucket(&self.js, self.cfg.stream_replicas).await?;
                let s = deploy::status_bucket(&self.js, self.cfg.stream_replicas).await?;
                Ok((d, s))
            })
            .await
    }
}

pub(crate) async fn list(State(gw): State<Arc<Gateway>>, headers: HeaderMap) -> Response {
    if let Err(d) = gw.cfg.auth.check(&headers, Scope::Deploy).await {
        return denied(d);
    }
    let (d, s) = match gw.buckets().await {
        Ok(b) => b,
        Err(e) => return unavailable(e),
    };
    let (deployments, statuses) = match (deploy::read_all::<Deployment>(d).await, deploy::read_all::<Status>(s).await) {
        (Ok(d), Ok(s)) => (d, s.into_iter().map(|(_, s)| s).collect::<Vec<_>>()),
        (Err(e), _) | (_, Err(e)) => return unavailable(e),
    };
    let data: Vec<Value> = deployments.iter().map(|(_, d)| view(d, &statuses)).collect();
    axum::Json(json!({"object": "list", "data": data})).into_response()
}

pub(crate) async fn get_one(State(gw): State<Arc<Gateway>>, headers: HeaderMap, Path(name): Path<String>) -> Response {
    if let Err(d) = gw.cfg.auth.check(&headers, Scope::Deploy).await {
        return denied(d);
    }
    let (d, s) = match gw.buckets().await {
        Ok(b) => b,
        Err(e) => return unavailable(e),
    };
    if deploy::validate_name(&name).is_err() {
        return error(StatusCode::NOT_FOUND, "invalid_request_error", &format!("no deployment '{name}'"));
    }
    let found = match d.get(&name).await {
        Ok(Some(v)) => serde_json::from_slice::<Deployment>(&v).ok(),
        Ok(None) => None,
        Err(e) => return unavailable(e.to_string()),
    };
    let Some(dep) = found else {
        return error(StatusCode::NOT_FOUND, "invalid_request_error", &format!("no deployment '{name}'"));
    };
    let statuses =
        deploy::read_all::<Status>(s).await.unwrap_or_default().into_iter().map(|(_, s)| s).collect::<Vec<_>>();
    axum::Json(view(&dep, &statuses)).into_response()
}

pub(crate) async fn put(
    State(gw): State<Arc<Gateway>>,
    headers: HeaderMap,
    Path(name): Path<String>,
    body: axum::body::Bytes,
) -> Response {
    let caller = match gw.cfg.auth.check(&headers, Scope::Deploy).await {
        Ok(c) => c,
        Err(d) => return denied(d),
    };
    let put: Put = match serde_json::from_slice(&body) {
        Ok(p) => p,
        Err(e) => {
            return error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &format!("expected {{\"spec\": ..., \"workers\": [...], \"labels\": [...]}}: {e}"),
            );
        }
    };
    let dep = Deployment {
        name: name.clone(),
        spec: put.spec.trim().to_string(),
        workers: put.workers,
        labels: put.labels,
        updated_by: caller.id.clone(),
        updated_ms: clusfer_proto::now_ms(),
    };
    if let Err(e) = dep.validate() {
        return error(StatusCode::BAD_REQUEST, "invalid_request_error", &e);
    }
    let (d, _) = match gw.buckets().await {
        Ok(b) => b,
        Err(e) => return unavailable(e),
    };
    let bytes = serde_json::to_vec(&dep).unwrap_or_default();
    if let Err(e) = d.put(&name, bytes.into()).await {
        return unavailable(e.to_string());
    }
    tracing::info!(deployment = %name, spec = %dep.spec, workers = ?dep.workers, labels = ?dep.labels, by = %caller.id, "deployment stored");
    axum::Json(view(&dep, &[])).into_response()
}

pub(crate) async fn delete(State(gw): State<Arc<Gateway>>, headers: HeaderMap, Path(name): Path<String>) -> Response {
    let caller = match gw.cfg.auth.check(&headers, Scope::Deploy).await {
        Ok(c) => c,
        Err(d) => return denied(d),
    };
    let (d, _) = match gw.buckets().await {
        Ok(b) => b,
        Err(e) => return unavailable(e),
    };
    match d.get(&name).await {
        Ok(Some(_)) => {}
        Ok(None) => return error(StatusCode::NOT_FOUND, "invalid_request_error", &format!("no deployment '{name}'")),
        Err(e) => return unavailable(e.to_string()),
    }
    if let Err(e) = d.delete(&name).await {
        return unavailable(e.to_string());
    }
    tracing::info!(deployment = %name, by = %caller.id, "deployment removed");
    StatusCode::NO_CONTENT.into_response()
}

pub(crate) async fn workers(State(gw): State<Arc<Gateway>>, headers: HeaderMap) -> Response {
    if let Err(d) = gw.cfg.auth.check(&headers, Scope::Deploy).await {
        return denied(d);
    }
    let Some(o) = gw.observer.get() else {
        return axum::Json(json!({"object": "list", "data": []})).into_response();
    };
    let scope = lictor_types::RegistryScope { namespace: Some(gw.cfg.registry_namespace.clone()), region: None };
    let data: Vec<Value> = o
        .catalog()
        .list_nodes(&scope)
        .into_iter()
        .map(|n| {
            let m = |k: &str| n.metadata.get(k).cloned().unwrap_or_default();
            let labels: Vec<String> =
                m(meta::LABELS).split(',').filter(|l| !l.is_empty()).map(str::to_string).collect();
            json!({
                "name": m(meta::WORKER_NAME),
                "node": n.node_id,
                "hostname": n.hostname,
                "region": n.region,
                "managed": m(meta::MANAGED) == "on",
                "labels": labels,
                "accel": m(meta::ACCEL),
                "gpu_name": m(meta::GPU_NAME),
                "gpu_count": m("gpu_count").parse::<u64>().unwrap_or(0),
                "gpu_mem_mib": m(meta::GPU_MEM_MIB).parse::<u64>().unwrap_or(0),
                "services": n.services,
            })
        })
        .collect();
    axum::Json(json!({"object": "list", "data": data})).into_response()
}
