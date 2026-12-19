//! `clusfer deploy`, `undeploy`, `deployments` and `workers`: the gateway's deployments API,
//! with a token that has the `deploy` scope.

use clyops::Values;
use serde_json::{Value, json};

struct Api {
    base: String,
    token: String,
    client: reqwest::Client,
}

impl Api {
    fn new(v: &Values) -> Result<Api, String> {
        let token = v.str("CLUSFER_DEPLOY_TOKEN").to_string();
        if token.is_empty() {
            return Err("set --token (CLUSFER_DEPLOY_TOKEN): an API key or JWT with the deploy scope".into());
        }
        let base = v.str("CLUSFER_GATEWAY_URL").trim_end_matches('/').to_string();
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .map_err(|e| format!("HTTP client: {e}"))?;
        Ok(Api { base, token, client })
    }

    async fn call(&self, method: reqwest::Method, path: &str, body: Option<Value>) -> Result<(u16, Value), String> {
        let url = format!("{}/v1/clusfer/{path}", self.base);
        let mut req = self.client.request(method, &url).bearer_auth(&self.token);
        if let Some(b) = body {
            req = req.header("content-type", "application/json").body(b.to_string());
        }
        let resp = req.send().await.map_err(|e| format!("{url}: {e}"))?;
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        let value = serde_json::from_str(&text).unwrap_or(Value::Null);
        if status >= 400 {
            let msg = value["error"]["message"].as_str().map(str::to_string).unwrap_or(text);
            return Err(format!("{url}: HTTP {status}: {msg}"));
        }
        Ok((status, value))
    }
}

/// The model name a spec starts with: what a deployment is called unless `--name` says.
pub fn spec_name(spec: &str) -> &str {
    spec.split([',', '=']).next().unwrap_or("").trim()
}

pub async fn deploy(v: &Values) -> Result<(), String> {
    let spec = v.str("CLUSFER_DEPLOY_SPEC").trim().to_string();
    let name = match v.str("CLUSFER_DEPLOY_NAME") {
        "" => spec_name(&spec).replace('.', "-"),
        n => n.to_string(),
    };
    let workers: Vec<&str> = v.strs("CLUSFER_DEPLOY_WORKER");
    let labels: Vec<&str> = v.strs("CLUSFER_DEPLOY_LABEL");
    if workers.is_empty() && labels.is_empty() {
        return Err("say where it runs: --label (every managed worker with it) or --worker (by name)".into());
    }
    let api = Api::new(v)?;
    let body = json!({"spec": spec, "workers": workers, "labels": labels});
    api.call(reqwest::Method::PUT, &format!("deployments/{name}"), Some(body)).await?;
    let target: Vec<String> =
        labels.iter().map(|l| format!("label {l}")).chain(workers.iter().map(|w| format!("worker {w}"))).collect();
    println!("deployed {name} to {}; 'clusfer deployments' shows each worker's progress", target.join(", "));
    Ok(())
}

pub async fn undeploy(v: &Values) -> Result<(), String> {
    let name = v.str("CLUSFER_DEPLOY_NAME");
    Api::new(v)?.call(reqwest::Method::DELETE, &format!("deployments/{name}"), None).await?;
    println!("removed {name}; its workers drain and stop it");
    Ok(())
}

pub async fn list(v: &Values) -> Result<(), String> {
    let (_, out) = Api::new(v)?.call(reqwest::Method::GET, "deployments", None).await?;
    if v.bool("CLUSFER_JSON") {
        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
        return Ok(());
    }
    print!("{}", render_deployments(&out));
    Ok(())
}

pub async fn workers(v: &Values) -> Result<(), String> {
    let (_, out) = Api::new(v)?.call(reqwest::Method::GET, "workers", None).await?;
    if v.bool("CLUSFER_JSON") {
        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
        return Ok(());
    }
    print!("{}", render_workers(&out));
    Ok(())
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default()
}

fn table(header: &[&str], rows: &[Vec<String>]) -> String {
    let mut widths: Vec<usize> = header.iter().map(|h| h.len()).collect();
    for r in rows {
        for (i, c) in r.iter().enumerate() {
            widths[i] = widths[i].max(c.chars().count());
        }
    }
    let line = |cells: Vec<String>| {
        let mut s: String =
            cells.iter().enumerate().map(|(i, c)| format!("{c:<w$}", w = widths[i])).collect::<Vec<_>>().join("  ");
        s.truncate(s.trim_end().len());
        s + "\n"
    };
    let mut out = line(header.iter().map(|h| h.to_string()).collect());
    for r in rows {
        out += &line(r.clone());
    }
    out
}

pub fn render_deployments(out: &Value) -> String {
    let list = out["data"].as_array().cloned().unwrap_or_default();
    if list.is_empty() {
        return "No deployments.\n".into();
    }
    let mut rows = Vec::new();
    for d in &list {
        let target: Vec<String> = strs(&d["labels"])
            .into_iter()
            .map(|l| format!("label:{l}"))
            .chain(strs(&d["workers"]).into_iter().map(|w| format!("worker:{w}")))
            .collect();
        let statuses = d["status"].as_array().cloned().unwrap_or_default();
        let workers = if statuses.is_empty() {
            "(no worker has taken it)".to_string()
        } else {
            statuses
                .iter()
                .map(|s| {
                    let mut x =
                        format!("{} {}", s["worker"].as_str().unwrap_or("?"), s["state"].as_str().unwrap_or("?"));
                    if let Some(m) = s["message"].as_str().filter(|m| !m.is_empty()) {
                        x += &format!(" ({m})");
                    }
                    x
                })
                .collect::<Vec<_>>()
                .join("; ")
        };
        rows.push(vec![
            d["name"].as_str().unwrap_or("").to_string(),
            d["spec"].as_str().unwrap_or("").to_string(),
            target.join(","),
            workers,
        ]);
    }
    table(&["NAME", "SPEC", "TARGET", "WORKERS"], &rows)
}

pub fn render_workers(out: &Value) -> String {
    let list = out["data"].as_array().cloned().unwrap_or_default();
    if list.is_empty() {
        return "No workers registered.\n".into();
    }
    let rows: Vec<Vec<String>> = list
        .iter()
        .map(|w| {
            let gpus = match w["gpu_count"].as_u64().unwrap_or(0) {
                0 => "-".to_string(),
                n => format!(
                    "{n}x {} ({} GiB)",
                    w["gpu_name"].as_str().unwrap_or("?"),
                    w["gpu_mem_mib"].as_u64().unwrap_or(0) / 1024
                ),
            };
            vec![
                w["name"]
                    .as_str()
                    .filter(|n| !n.is_empty())
                    .unwrap_or(w["hostname"].as_str().unwrap_or("?"))
                    .to_string(),
                if w["managed"] == true { "yes" } else { "no" }.to_string(),
                strs(&w["labels"]).join(","),
                w["accel"].as_str().unwrap_or("").to_string(),
                gpus,
                w["region"].as_str().unwrap_or("").to_string(),
            ]
        })
        .collect();
    table(&["WORKER", "MANAGED", "LABELS", "ACCEL", "GPUS", "REGION"], &rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_tables() {
        assert_eq!(spec_name("qwen=Qwen/Qwen3-8B,replicas=2"), "qwen");
        assert_eq!(spec_name("tiny,engine=external"), "tiny");
        let out = json!({"data": [{"name": "qwen", "spec": "qwen=Qwen/Qwen3-8B", "labels": ["cuda96gb"],
            "status": [{"worker": "box-1", "state": "serving"}, {"worker": "box-2", "state": "refused", "message": "no room"}]}]});
        let t = render_deployments(&out);
        assert!(t.contains("label:cuda96gb"), "{t}");
        assert!(t.contains("box-1 serving; box-2 refused (no room)"), "{t}");
        assert_eq!(render_deployments(&json!({"data": []})), "No deployments.\n");
        let w = render_workers(
            &json!({"data": [{"name": "box-1", "managed": true, "labels": ["cuda96gb"], "accel": "cuda",
            "gpu_count": 1, "gpu_name": "RTX PRO 6000", "gpu_mem_mib": 98304, "region": "home"}]}),
        );
        assert!(w.contains("box-1   yes      cuda96gb  cuda   1x RTX PRO 6000 (96 GiB)  home"), "{w}");
    }
}
