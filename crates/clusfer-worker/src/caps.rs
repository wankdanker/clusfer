//! What an engine can do, found by asking it.
//!
//! Endpoints are probed with the smallest valid request (one token, one word); an endpoint
//! counts only if it answers 2xx, so this works for any OpenAI-compatible engine. Features
//! come from llama.cpp's `/props` (chat template capabilities, input modalities) or, for
//! other engines, from a probe (tool calling). The context length comes from `/props`
//! (llama.cpp's per-slot context) or `/v1/models` (vLLM's `max_model_len`, or the entry
//! of a llama.cpp router serving several models).
//!
//! `model` is the name the engine knows the model by: a llama.cpp router answers only for
//! the models it lists, and its `/props` takes the model as a query parameter.

use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::time::Duration;

pub use clusfer_proto::registry::{ENDPOINTS, endpoint_of};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Capabilities {
    /// Endpoint names from [`ENDPOINTS`] that answered.
    pub endpoints: BTreeSet<String>,
    /// `tools`, `parallel_tools`, `reasoning`, `vision`, `audio`, `video`.
    pub features: BTreeSet<String>,
    pub context_length: Option<u64>,
}

fn probe_body(endpoint: &str, model: &str) -> Value {
    match endpoint {
        "chat" => json!({"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}),
        "completions" => json!({"model": model, "prompt": "hi", "max_tokens": 1}),
        "embeddings" => json!({"model": model, "input": "hi"}),
        "responses" => json!({"model": model, "input": "hi", "max_output_tokens": 16}),
        "rerank" => json!({"model": model, "query": "hi", "documents": ["hello"]}),
        "systemone" => json!({"model": model, "state": "hi",
            "questions": {"probe": {"type": "noul", "instructions": "Is this a greeting?"}}}),
        _ => json!({}),
    }
}

/// A multipart form with `model` and half a second of 16 kHz silence as `file` (a WAV).
pub fn audio_form(model: &str) -> (String, Vec<u8>) {
    let samples = 8000u32;
    let data_len = samples * 2;
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&16000u32.to_le_bytes()); // sample rate
    wav.extend_from_slice(&32000u32.to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.resize(44 + data_len as usize, 0);
    let boundary = "clusfer-probe-7d1f3a";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!("--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n").as_bytes(),
    );
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"probe.wav\"\r\n\
             Content-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(&wav);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={boundary}"), body)
}

/// Percent-encode a query value.
fn encode(v: &str) -> String {
    v.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// Ask the engine at `base` (serving `model`) what it can do.
pub async fn discover(base: &str, model: &str) -> Capabilities {
    let base = base.trim_end_matches('/');
    let client = match reqwest::Client::builder().timeout(Duration::from_secs(60)).build() {
        Ok(c) => c,
        Err(_) => return Capabilities::default(),
    };
    let mut caps = Capabilities::default();
    let get = |path: &str, query: &[(&str, &str)]| {
        let query: Vec<String> = query.iter().map(|(k, v)| format!("{k}={}", encode(v))).collect();
        let url = if query.is_empty() { format!("{base}{path}") } else { format!("{base}{path}?{}", query.join("&")) };
        let req = client.get(url);
        async move {
            let resp = req.send().await.ok().filter(|r| r.status().is_success())?;
            resp.json::<Value>().await.ok()
        }
    };
    // Endpoints first: a router loads a model on its first request, and reports its
    // settings only once it is loaded.
    for (name, path) in ENDPOINTS {
        let req = client.post(format!("{base}{path}"));
        let req = match *name {
            // Speech to text takes a multipart upload: half a second of silence.
            "transcriptions" | "translations" => {
                let (content_type, body) = audio_form(model);
                req.header("content-type", content_type).body(body)
            }
            _ => req.json(&probe_body(name, model)),
        };
        let ok = req.send().await.is_ok_and(|r| r.status().is_success());
        if ok {
            caps.endpoints.insert(name.to_string());
        }
    }
    let models = get("/v1/models", &[]).await;
    let has = |p: &Value| p.get("chat_template_caps").is_some() || p.get("modalities").is_some();
    let props = match get("/props", &[("model", model)]).await.filter(has) {
        Some(p) => Some(p),
        // Not every server ignores a query it does not know.
        None => get("/props", &[]).await.filter(has),
    };
    if let Some(m) = &models {
        caps.context_length = context_from_models(m, model);
    }
    if let Some(p) = &props {
        read_props(p, &mut caps);
    }
    // A decision model (System One) keeps a chat template but generates no text, so the
    // template's tool and reasoning support mean nothing for it.
    if !caps.endpoints.contains("chat") && !caps.endpoints.contains("responses") {
        caps.features.retain(|f| !matches!(f.as_str(), "tools" | "parallel_tools" | "reasoning"));
    }
    // Without llama.cpp's template capabilities, try a tool call: vLLM refuses `tools`
    // unless it was started with tool calling on.
    if props.is_none() && caps.endpoints.contains("chat") {
        let mut body = probe_body("chat", model);
        body["tools"] = json!([{"type": "function", "function": {"name": "probe", "description": "probe",
            "parameters": {"type": "object", "properties": {}}}}]);
        body["tool_choice"] = json!("auto");
        let ok = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&body)
            .send()
            .await
            .is_ok_and(|r| r.status().is_success());
        if ok {
            caps.features.insert("tools".into());
        }
    }
    caps
}

/// vLLM's `max_model_len` on `/v1/models`.
pub fn context_from_models(body: &Value, model: &str) -> Option<u64> {
    let list = body["data"].as_array()?;
    let length = |m: &Value| {
        // vLLM's max_model_len; a llama.cpp router's loaded context, else the model's own.
        m["max_model_len"].as_u64().or(m["meta"]["n_ctx"].as_u64()).or(m["context_length"].as_u64())
    };
    match list.iter().find(|m| m["id"].as_str() == Some(model)) {
        Some(m) => length(m),
        None => list.iter().filter_map(|m| m["max_model_len"].as_u64()).min(),
    }
}

/// llama.cpp's `/props`: template capabilities, input modalities and per-slot context.
pub fn read_props(p: &Value, caps: &mut Capabilities) {
    let t = &p["chat_template_caps"];
    let on = |v: &Value| v.as_bool() == Some(true);
    if on(&t["supports_tools"]) || on(&t["supports_tool_calls"]) {
        caps.features.insert("tools".into());
    }
    if on(&t["supports_parallel_tool_calls"]) {
        caps.features.insert("parallel_tools".into());
    }
    if on(&t["supports_reasoning_effort"]) || on(&t["supports_preserve_reasoning"]) {
        caps.features.insert("reasoning".into());
    }
    for m in ["vision", "audio", "video"] {
        if on(&p["modalities"][m]) {
            caps.features.insert(m.into());
        }
    }
    if let Some(n) = p["default_generation_settings"]["n_ctx"].as_u64().filter(|n| *n > 0) {
        caps.context_length = Some(n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::http::StatusCode;
    use axum::routing::{get, post};

    #[test]
    fn llama_props() {
        let p = json!({
            "chat_template_caps": {"supports_tools": true, "supports_parallel_tool_calls": false,
                "supports_reasoning_effort": true, "supports_system_role": true},
            "modalities": {"vision": true, "video": false, "audio": false},
            "default_generation_settings": {"n_ctx": 2048}
        });
        let mut c = Capabilities::default();
        read_props(&p, &mut c);
        assert_eq!(c.features.iter().cloned().collect::<Vec<_>>(), vec!["reasoning", "tools", "vision"]);
        assert_eq!(c.context_length, Some(2048));
    }

    /// A vLLM-like embedding server: `/v1/models` with a length, embeddings only, no `/props`.
    #[tokio::test]
    async fn probes_an_engine_without_props() {
        crate::install_crypto();
        let app = Router::new()
            .route("/v1/models", get(|| async { axum::Json(json!({"data": [{"id": "e", "max_model_len": 8192}]})) }))
            .route("/v1/embeddings", post(|| async { axum::Json(json!({"data": [{"embedding": [0.1]}]})) }))
            .route("/v1/chat/completions", post(|| async { (StatusCode::BAD_REQUEST, "not a chat model") }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let c = discover(&base, "e").await;
        assert_eq!(c.endpoints.iter().cloned().collect::<Vec<_>>(), vec!["embeddings"]);
        assert!(c.features.is_empty());
        assert_eq!(c.context_length, Some(8192));
    }

    /// A llama.cpp router: it lists several models and answers only for one it lists.
    #[tokio::test]
    async fn a_router_is_asked_for_its_own_name() {
        crate::install_crypto();
        const ID: &str = "ggml-org/Nemo-GGUF:MXFP4";
        let app = Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    axum::Json(json!({"data": [
                        {"id": "other/Model-GGUF:Q8_0", "context_length": 1048576},
                        {"id": ID, "context_length": 1048576, "meta": {"n_ctx": 131072}}]}))
                }),
            )
            .route(
                "/props",
                get(|q: axum::extract::Query<std::collections::HashMap<String, String>>| async move {
                    match q.get("model").map(String::as_str) {
                        Some(ID) => Ok(axum::Json(json!({"chat_template_caps": {"supports_tools": true},
                            "modalities": {"vision": true}}))),
                        _ => Err((StatusCode::BAD_REQUEST, "which model?")),
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                post(|body: axum::Json<Value>| async move {
                    if body["model"] == ID {
                        Ok(axum::Json(json!({"choices": []})))
                    } else {
                        Err(StatusCode::BAD_REQUEST)
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        assert!(discover(&base, "nemo").await.endpoints.is_empty(), "the public name means nothing to it");
        let c = discover(&base, ID).await;
        assert_eq!(c.endpoints.iter().cloned().collect::<Vec<_>>(), vec!["chat"]);
        assert_eq!(c.features.iter().cloned().collect::<Vec<_>>(), vec!["tools", "vision"]);
        assert_eq!(c.context_length, Some(131072));
    }

    #[tokio::test]
    async fn decision_model() {
        crate::install_crypto();
        let app = Router::new()
            .route(
                "/props",
                get(|| async {
                    axum::Json(json!({"chat_template_caps": {"supports_tools": true},
                    "default_generation_settings": {"n_ctx": 4096}}))
                }),
            )
            .route("/v1/chat/completions", post(|| async { (StatusCode::NOT_IMPLEMENTED, "a decision model") }))
            .route(
                "/v1/systemone",
                post(|| async { axum::Json(json!({"answers": {"probe": {"type": "noul", "noul": 0.5}}})) }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let c = discover(&base, "d").await;
        assert_eq!(c.endpoints.iter().cloned().collect::<Vec<_>>(), vec!["systemone"]);
        assert!(c.features.is_empty(), "{:?}", c.features);
        assert_eq!(c.context_length, Some(4096));
    }
}
