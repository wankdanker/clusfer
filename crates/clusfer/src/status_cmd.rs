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
            match (q.waiting, q.oldest_age) {
                (0, _) => "-".into(),
                (_, Some(age)) => format!("{}s", age.as_secs()),
                (_, None) => "?".into(),
            },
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

#[cfg(test)]
mod tests {
    use super::*;
    use lictor_types::HealthStatus;
    use std::time::Duration;

    fn inst(worker: &str, model: &str, status: HealthStatus, extra: &[(&str, &str)]) -> ServiceInstance {
        let metadata: BTreeMap<String, String> = [
            (meta::MODEL, model),
            (meta::WORKER, worker),
            (meta::ENGINE, "llamacpp"),
            (meta::ACCEL, "cuda"),
            (meta::SLOTS, "4"),
            (meta::SOURCE, ""),
        ]
        .iter()
        .chain(extra)
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        ServiceInstance {
            namespace: "clusfer".into(),
            region: "eu".into(),
            service_id: worker.replace('/', "-"),
            service_name: registry::SERVICE.into(),
            address: "127.0.0.1".into(),
            port: 1,
            protocol: "http".into(),
            tags: vec![registry::model_tag(model)],
            metadata,
            status,
            checks: vec![],
            node_id: "n1".into(),
            node_hostname: "gpu-box".into(),
            node_addresses: vec![],
            node_metadata: BTreeMap::new(),
            generation: "g".into(),
            revision: 1,
        }
    }

    #[test]
    fn nothing_registered() {
        assert_eq!(render(&BTreeMap::new(), &BTreeMap::new(), &[]), "No workers are registered.\n");
    }

    #[test]
    fn tables() {
        let instances = vec![
            inst(
                "gpu-box/qwen/0",
                "qwen",
                HealthStatus::Passing,
                &[
                    (meta::GPUS, "0,1"),
                    (meta::GPU_NAME, "H100"),
                    (meta::CONTEXT_LENGTH, "32768"),
                    (meta::ENDPOINTS, "chat,completions"),
                    (meta::FEATURES, ""),
                    (meta::SOURCE, "Qwen/Qwen3-32B"),
                ],
            ),
            inst("gpu-box/tiny/0", "tiny", HealthStatus::Critical, &[(meta::GPUS, "")]),
        ];
        let models = registry::summarize(&instances);
        let mut queues = BTreeMap::new();
        queues.insert(
            "qwen".to_string(),
            QueueInfo { exists: true, waiting: 3, running: 2, oldest_age: Some(Duration::from_secs(12)) },
        );
        let out = render(&models, &queues, &instances);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 7, "{out}");
        assert!(lines[0].starts_with("MODEL  HEALTHY  SLOTS  CONTEXT  WAITING  RUNNING  OLDEST  ENDPOINTS"), "{out}");
        let qwen: Vec<&str> = lines[1].split_whitespace().collect();
        assert_eq!(qwen, ["qwen", "1/1", "4", "32768", "3", "2", "12s", "chat,completions", "-"]);
        let tiny: Vec<&str> = lines[2].split_whitespace().collect();
        assert_eq!(tiny[..7], ["tiny", "0/1", "0", "?", "0", "0", "-"]);
        assert_eq!(tiny[7..], ["?", "?"], "unprobed endpoints and features show '?'");
        assert_eq!(lines[3], "");
        assert!(lines[5].contains("gpu-box/qwen/0") && lines[5].contains("0,1 (H100)") && lines[5].contains("eu"));
        let t: Vec<&str> = lines[6].split_whitespace().collect();
        assert_eq!(t, ["gpu-box/tiny/0", "critical", "-", "llamacpp", "cuda", "-", "4", "gpu-box", "eu"]);

        let j = instance_json(&instances[0]);
        assert_eq!(j["status"], "passing");
        assert_eq!(j["metadata"]["gpu_name"], "H100");
    }
}
