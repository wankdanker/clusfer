//! Deployments: models that managed workers run because they were told to, not because
//! they were started with them.
//!
//! A deployment is a model spec (as `--model` takes it) and the workers it is for: named
//! ones, or every managed worker that has all of its labels. Deployments live in the
//! [`BUCKET`] key-value bucket, keyed by name; each managed worker watches it and runs the
//! deployments that target it. What each worker made of each deployment (installing,
//! serving, refused...) goes in [`STATUS_BUCKET`], keyed `<worker>.<deployment>`; a worker
//! writes its entries again every [`STATUS_EVERY`], and the bucket drops entries older than
//! [`STATUS_MAX_AGE`], so a worker that dies drops out.

use async_nats::jetstream::{self, kv};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::time::Duration;

pub const BUCKET: &str = "CLUSFER_DEPLOY";
pub const STATUS_BUCKET: &str = "CLUSFER_DEPLOY_STATUS";
/// Earlier versions of each deployment kept, as a record of who changed what.
pub const HISTORY: i64 = 10;
pub const STATUS_EVERY: Duration = Duration::from_secs(60);
pub const STATUS_MAX_AGE: Duration = Duration::from_secs(300);
/// Longest spec accepted.
pub const MAX_SPEC: usize = 4096;

/// One deployment, as stored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Deployment {
    pub name: String,
    /// A model spec: `name[=source][,key=value...]`.
    pub spec: String,
    /// Workers it is for, by name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub workers: Vec<String>,
    /// Labels a managed worker must all have to run it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<String>,
    /// Who stored this version (a key id or `jwt:<sub>`).
    #[serde(default)]
    pub updated_by: String,
    #[serde(default)]
    pub updated_ms: u64,
}

/// A deployment name: letters, digits, `-` and `_`.
pub fn validate_name(name: &str) -> Result<(), String> {
    let ok = !name.is_empty()
        && name.len() <= 64
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'));
    if ok { Ok(()) } else { Err(format!("deployment name '{name}': use up to 64 letters, digits, '-' or '_'")) }
}

/// A label: up to 64 letters, digits and `-_.:=` (so `gpu=l40s` is one label).
pub fn validate_label(label: &str) -> Result<(), String> {
    let ok = !label.is_empty()
        && label.len() <= 64
        && label.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':' | '='));
    if ok { Ok(()) } else { Err(format!("label '{label}': use up to 64 letters, digits and -_.:=")) }
}

impl Deployment {
    /// Checks a deployment can be stored. The spec itself is checked by the workers, which
    /// report what they make of it.
    pub fn validate(&self) -> Result<(), String> {
        validate_name(&self.name)?;
        let spec = self.spec.trim();
        if spec.is_empty() || spec.len() > MAX_SPEC || spec.contains(['\n', '\r', ';']) {
            return Err(format!("spec: one model spec of up to {MAX_SPEC} bytes, without ';' or newlines"));
        }
        if self.workers.is_empty() && self.labels.is_empty() {
            return Err("say which workers it is for: workers, labels, or both".into());
        }
        for w in &self.workers {
            if w.is_empty() || w.len() > 128 || w.contains(char::is_whitespace) {
                return Err(format!("worker name '{w}' is not valid"));
            }
        }
        self.labels.iter().try_for_each(|l| validate_label(l))
    }

    /// Whether a worker with this name and these labels runs it: it is named, or it has
    /// every label (a deployment with no labels is for its named workers only).
    pub fn targets(&self, worker: &str, labels: &BTreeSet<String>) -> bool {
        self.workers.iter().any(|w| w == worker)
            || (!self.labels.is_empty() && self.labels.iter().all(|l| labels.contains(l)))
    }
}

/// Where a worker is with one deployment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    /// Downloading the engine or weights.
    Installing,
    /// Engines started, not yet healthy.
    Starting,
    /// Healthy and taking jobs.
    Serving,
    /// Started but its engines are not healthy now.
    Unhealthy,
    /// Could not be installed or started; tried again later.
    Failed,
    /// Not allowed by this worker's policy, or does not fit beside what it runs.
    Refused,
}

/// A worker's report on one deployment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Status {
    pub worker: String,
    pub deployment: String,
    pub state: State,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub message: String,
    /// The spec it is reporting on (a deployment changed since may not be applied yet).
    pub spec: String,
    pub updated_ms: u64,
}

/// The status key for a worker's report on a deployment.
pub fn status_key(worker: &str, deployment: &str) -> String {
    // Key-value keys allow letters, digits and `-_=./`; worker names are host names mostly.
    let w: String = worker
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '=') { c } else { '_' })
        .collect();
    format!("{w}.{deployment}")
}

/// The deployments bucket, created if missing.
pub async fn bucket(js: &jetstream::Context, replicas: usize) -> Result<kv::Store, String> {
    if let Ok(b) = js.get_key_value(BUCKET).await {
        return Ok(b);
    }
    js.create_key_value(kv::Config {
        bucket: BUCKET.into(),
        description: "clusfer deployments: models managed workers are told to run".into(),
        history: HISTORY,
        num_replicas: replicas.max(1),
        ..Default::default()
    })
    .await
    .map_err(|e| format!("creating the {BUCKET} bucket: {e}"))
}

/// The status bucket, created if missing.
pub async fn status_bucket(js: &jetstream::Context, replicas: usize) -> Result<kv::Store, String> {
    if let Ok(b) = js.get_key_value(STATUS_BUCKET).await {
        return Ok(b);
    }
    js.create_key_value(kv::Config {
        bucket: STATUS_BUCKET.into(),
        description: "clusfer deployments: what each worker made of them".into(),
        history: 1,
        max_age: STATUS_MAX_AGE,
        num_replicas: replicas.max(1),
        ..Default::default()
    })
    .await
    .map_err(|e| format!("creating the {STATUS_BUCKET} bucket: {e}"))
}

/// Every value in a bucket, by key, decoded (entries that do not decode are skipped).
pub async fn read_all<T: serde::de::DeserializeOwned>(store: &kv::Store) -> Result<Vec<(String, T)>, String> {
    use futures::StreamExt;
    let mut keys = store.keys().await.map_err(|e| format!("listing {}: {e}", store.name))?;
    let mut names = Vec::new();
    while let Some(k) = keys.next().await {
        names.push(k.map_err(|e| format!("listing {}: {e}", store.name))?);
    }
    let mut out = Vec::new();
    for k in names {
        if let Ok(Some(v)) = store.get(&k).await
            && let Ok(t) = serde_json::from_slice(&v)
        {
            out.push((k, t));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(workers: &[&str], labels: &[&str]) -> Deployment {
        Deployment {
            name: "qwen".into(),
            spec: "qwen=Qwen/Qwen3-8B".into(),
            workers: workers.iter().map(|s| s.to_string()).collect(),
            labels: labels.iter().map(|s| s.to_string()).collect(),
            updated_by: String::new(),
            updated_ms: 0,
        }
    }

    #[test]
    fn targets() {
        let labels: BTreeSet<String> = ["cuda96gb".to_string(), "pool=prod".to_string()].into();
        assert!(d(&["gpu-a"], &[]).targets("gpu-a", &BTreeSet::new()));
        assert!(!d(&["gpu-a"], &[]).targets("gpu-b", &labels));
        assert!(d(&[], &["cuda96gb"]).targets("gpu-b", &labels));
        assert!(d(&[], &["cuda96gb", "pool=prod"]).targets("gpu-b", &labels));
        assert!(!d(&[], &["cuda96gb", "pool=dev"]).targets("gpu-b", &labels), "every label");
        assert!(d(&["gpu-c"], &["cuda96gb"]).targets("gpu-c", &BTreeSet::new()), "named, whatever its labels");
    }

    #[test]
    fn validation() {
        assert!(d(&[], &["cuda96gb"]).validate().is_ok());
        assert!(d(&[], &[]).validate().unwrap_err().contains("which workers"));
        assert!(d(&[], &["bad label"]).validate().is_err());
        let mut x = d(&["a"], &[]);
        x.spec = "a=b;c=d".into();
        assert!(x.validate().is_err());
        x.spec = "a".into();
        x.name = "has.dot".into();
        assert!(x.validate().is_err());
        assert_eq!(status_key("gpu-a.lan", "qwen"), "gpu-a_lan.qwen");
    }
}
