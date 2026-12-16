//! `clusfer status`: the models, instances and queues in the cluster.

use async_nats::jetstream;
use clusfer_proto::queue::{QueueInfo, queue_info};
use clusfer_proto::registry::{self, ModelSummary, meta};
use clyops::Values;
use lictor_core::Observer;
use lictor_types::{DiscoveryQuery, ServiceInstance};
use std::collections::BTreeMap;
use std::sync::Arc;

pub async fn run(v: &Values) -> Result<(), String> {
    let settings = crate::registry_settings(v);
    let client = crate::connect(v, "status").await?;
    let store = Arc::new(lictor_store_nats::NatsStore::from_client(client.clone()));
    let observer = Observer::start(store, settings.registry_config())
        .await
        .map_err(|e| format!("reading the registry (has any worker started?): {e}"))?;
    let mut instances =
        observer.catalog().discover(&DiscoveryQuery::service(registry::SERVICE).namespace(&settings.namespace));
    observer.stop();
    instances.sort_by(|a, b| {
        (registry::model_of(a), &a.node_hostname, &a.service_id).cmp(&(
            registry::model_of(b),
            &b.node_hostname,
            &b.service_id,
        ))
    });
    let models = registry::summarize(&instances);

    let js = jetstream::new(client);
    let mut queues = BTreeMap::new();
    if let Ok(stream) = js.get_stream(clusfer_proto::STREAM).await {
        for m in models.keys() {
            queues.insert(m.clone(), queue_info(&stream, m).await);
        }
    }

    if v.bool("CLUSFER_JSON") {
        let out = serde_json::json!({
            "models": models.values().map(|m| {
                let mut o = serde_json::to_value(m).unwrap_or_default();
                o["queue"] = serde_json::to_value(queues.get(&m.model).copied().unwrap_or_default()).unwrap_or_default();
                o
            }).collect::<Vec<_>>(),
            "instances": instances.iter().map(instance_json).collect::<Vec<_>>(),
        });
        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
        return Ok(());
    }
    print!("{}", render(&models, &queues, &instances));
    Ok(())
}

fn instance_json(i: &ServiceInstance) -> serde_json::Value {
    serde_json::json!({
        "id": i.service_id,
        "node": i.node_id,
        "host": i.node_hostname,
        "region": i.region,
        "status": i.status.as_str(),
        "metadata": i.metadata,
    })
}

fn set(s: &Option<std::collections::BTreeSet<String>>) -> String {
    match s {
        None => "?".into(),
        Some(s) if s.is_empty() => "-".into(),
        Some(s) => s.iter().cloned().collect::<Vec<_>>().join(","),
    }
}

/// Text tables: one row per model, then one per instance.
pub fn render(
    models: &BTreeMap<String, ModelSummary>,
    queues: &BTreeMap<String, QueueInfo>,
    instances: &[ServiceInstance],
) -> String {
    if models.is_empty() {
        return "No workers are registered.\n".into();
    }
    let mut rows = vec![
        ["MODEL", "HEALTHY", "SLOTS", "CONTEXT", "WAITING", "RUNNING", "OLDEST", "ENDPOINTS", "FEATURES"]
            .map(String::from)
            .to_vec(),
    ];
    for m in models.values() {
        let q = queues.get(&m.model).copied().unwrap_or_default();
        rows.push(vec![
            m.model.clone(),
            format!("{}/{}", m.healthy, m.instances),
            m.slots.to_string(),
            m.context_length.map(|c| c.to_string()).unwrap_or_else(|| "?".into()),
            q.waiting.to_string(),
            q.running.to_string(),
            if q.waiting == 0 { "-".into() } else { format!("{}s", q.oldest_age.as_secs()) },
            set(&m.endpoints),
            set(&m.features),
        ]);
    }
    let mut out = table(&rows);
    out.push('\n');
    let mut rows = vec![
        ["INSTANCE", "STATUS", "SOURCE", "ENGINE", "ACCEL", "GPUS", "SLOTS", "HOST", "REGION"]
            .map(String::from)
            .to_vec(),
    ];
    for i in instances {
        let m = |k: &str| i.metadata.get(k).cloned().filter(|v| !v.is_empty()).unwrap_or_else(|| "-".into());
        let gpus = match (i.metadata.get(meta::GPUS), i.metadata.get(meta::GPU_NAME)) {
            (Some(g), Some(n)) if !g.is_empty() => format!("{g} ({n})"),
            _ => "-".into(),
        };
        rows.push(vec![
            m(meta::WORKER),
            i.status.as_str().into(),
            m(meta::SOURCE),
            m(meta::ENGINE),
            m(meta::ACCEL),
            gpus,
            m(meta::SLOTS),
            i.node_hostname.clone(),
            i.region.clone(),
        ]);
    }
    out.push_str(&table(&rows));
    out
}

fn table(rows: &[Vec<String>]) -> String {
    let cols = rows.iter().map(Vec::len).max().unwrap_or(0);
    let widths: Vec<usize> =
        (0..cols).map(|c| rows.iter().map(|r| r.get(c).map_or(0, |s| s.chars().count())).max().unwrap_or(0)).collect();
    let mut out = String::new();
    for r in rows {
        let line: Vec<String> = r.iter().enumerate().map(|(c, s)| format!("{s:<w$}", w = widths[c])).collect();
        out.push_str(line.join("  ").trim_end());
        out.push('\n');
    }
    out
}
