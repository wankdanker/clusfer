//! Session affinity: send a conversation's requests to the engine instance that answered it
//! last, where its prompt is likely still cached (llama.cpp keeps each slot's prompt and
//! picks the slot that matches best; vLLM caches prefixes across requests), so the engine
//! skips most of the prefill.
//!
//! A request's key is, in order: the `X-Session-Affinity` header, OpenAI's
//! `prompt_cache_key` field, or a hash of the start of its prompt (for chat, the messages up
//! to and including the first user message), so agents that resend the whole conversation
//! each turn get affinity with no setup. The map is per gateway, bounded, and forgets keys
//! unused for its TTL.

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// How much of a plain-text prompt goes into its key.
const PROMPT_PREFIX: usize = 4096;

/// A conversation's key for `model`, if the request has one.
pub fn key(model: &str, path: &str, headers: &axum::http::HeaderMap, body: &Value) -> Option<u128> {
    let explicit = headers
        .get("x-session-affinity")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
        .or_else(|| body["prompt_cache_key"].as_str().map(str::to_string))
        .filter(|k| !k.is_empty());
    let material = match explicit {
        Some(k) => format!("key\0{k}"),
        None => format!("prefix\0{}", prefix(path, body)?),
    };
    Some(hash(model, &material))
}

/// The key of a System One clip id, which the server that encoded it returns in its answer:
/// a request naming that clip goes back to that server, which has it cached.
pub fn clip_key(model: &str, clip: &str) -> u128 {
    hash(model, &format!("prefix\0{}", clip_material(clip)))
}

fn clip_material(clip: &str) -> String {
    format!("clip\0{clip}")
}

fn hash(model: &str, material: &str) -> u128 {
    let mut h = Sha256::new();
    h.update(model.as_bytes());
    h.update([0]);
    h.update(material.as_bytes());
    let d = h.finalize();
    u128::from_be_bytes(d[..16].try_into().expect("16 bytes"))
}

/// The part of a request that stays the same for the rest of its conversation.
fn prefix(path: &str, body: &Value) -> Option<String> {
    match path {
        "/v1/chat/completions" => through_first_user(body["messages"].as_array()?),
        "/v1/completions" => {
            let p = &body["prompt"];
            let text = p.as_str().or_else(|| p.as_array()?.first()?.as_str())?;
            Some(head(text))
        }
        "/v1/responses" => {
            let instructions = body["instructions"].as_str().unwrap_or("");
            let input = &body["input"];
            let rest = match input.as_str() {
                Some(text) => head(text),
                None => through_first_user(input.as_array()?)?,
            };
            Some(format!("{instructions}\0{rest}"))
        }
        "/v1/systemone" => {
            // A video question is about a clip the server caches: follow-ups name the clip it
            // returned (see `clip_key`), or the same file or URL again.
            let v = &body["video"];
            if let Some(c) = v["clip"].as_str() {
                return Some(clip_material(c));
            }
            if let Some(src) = v["path"].as_str().or_else(|| v["url"].as_str()) {
                return Some(format!("video\0{src}"));
            }
            let state = &body["state"];
            Some(head(&state.as_str().map(str::to_string).unwrap_or_else(|| state.to_string())))
        }
        // Embeddings and reranking keep nothing between requests.
        _ => None,
    }
}

/// The messages up to and including the first from the user, as JSON.
fn through_first_user(messages: &[Value]) -> Option<String> {
    let end = messages.iter().position(|m| m["role"] == "user").map(|i| i + 1).unwrap_or(messages.len());
    (end > 0).then(|| serde_json::to_string(&messages[..end]).unwrap_or_default())
}

fn head(text: &str) -> String {
    text.chars().take(PROMPT_PREFIX).collect()
}

struct Entry {
    worker: String,
    used: Instant,
}

/// Which instance answered each conversation last.
pub struct Affinity {
    map: Mutex<HashMap<u128, Entry>>,
    ttl: Duration,
    max: usize,
}

impl Affinity {
    pub fn new(ttl: Duration, max: usize) -> Self {
        Affinity { map: Mutex::default(), ttl, max: max.max(1) }
    }

    /// The instance that answered `key` last, if within the TTL.
    pub fn get(&self, key: u128) -> Option<String> {
        let mut map = self.map.lock().expect("affinity");
        let e = map.get_mut(&key)?;
        if e.used.elapsed() > self.ttl {
            map.remove(&key);
            return None;
        }
        e.used = Instant::now();
        Some(e.worker.clone())
    }

    /// Remember that `worker` answered `key`.
    pub fn put(&self, key: u128, worker: &str) {
        let mut map = self.map.lock().expect("affinity");
        if map.len() >= self.max && !map.contains_key(&key) {
            // Full: drop what has expired, then the least recently used half.
            let ttl = self.ttl;
            map.retain(|_, e| e.used.elapsed() <= ttl);
            if map.len() >= self.max {
                let mut ages: Vec<Instant> = map.values().map(|e| e.used).collect();
                ages.sort();
                let cut = ages[ages.len() / 2];
                map.retain(|_, e| e.used > cut);
            }
        }
        map.insert(key, Entry { worker: worker.to_string(), used: Instant::now() });
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.lock().expect("affinity").len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderMap;
    use serde_json::json;

    fn chat(msgs: Value) -> Value {
        json!({ "model": "m", "messages": msgs })
    }

    #[test]
    fn a_conversation_keeps_its_key_as_it_grows() {
        let h = HeaderMap::new();
        let sys = json!({"role": "system", "content": "You are a coding agent."});
        let first = json!({"role": "user", "content": "Fix the build"});
        let turn1 = chat(json!([sys, first]));
        let turn2 =
            chat(json!([sys, first, {"role": "assistant", "content": "Done"}, {"role": "user", "content": "Thanks"}]));
        let other = chat(json!([sys, {"role": "user", "content": "Write a README"}]));
        let k1 = key("m", "/v1/chat/completions", &h, &turn1).unwrap();
        assert_eq!(Some(k1), key("m", "/v1/chat/completions", &h, &turn2));
        assert_ne!(Some(k1), key("m", "/v1/chat/completions", &h, &other));
        assert_ne!(Some(k1), key("other-model", "/v1/chat/completions", &h, &turn1));
        assert_eq!(key("m", "/v1/embeddings", &h, &json!({"input": "x"})), None);
        assert_eq!(key("m", "/v1/chat/completions", &h, &json!({"messages": []})), None);
    }

    #[test]
    fn explicit_keys_win() {
        let mut h = HeaderMap::new();
        let a = chat(json!([{"role": "user", "content": "a"}]));
        let b = json!({"messages": [{"role": "user", "content": "b"}], "prompt_cache_key": "s1"});
        let c = json!({"messages": [{"role": "user", "content": "c"}], "prompt_cache_key": "s1"});
        assert_eq!(key("m", "/v1/chat/completions", &h, &b), key("m", "/v1/chat/completions", &h, &c));
        h.insert("x-session-affinity", "s2".parse().unwrap());
        assert_eq!(key("m", "/v1/chat/completions", &h, &a), key("m", "/v1/chat/completions", &h, &b));
        assert_eq!(key("m", "/v1/embeddings", &h, &json!({})), key("m", "/v1/chat/completions", &h, &a));
    }

    #[test]
    fn system_one() {
        let h = HeaderMap::new();
        let p = "/v1/systemone";
        let by_path = key("m", p, &h, &json!({"video": {"path": "/a.ts"}, "questions": {"x": {}}}));
        assert_eq!(by_path, key("m", p, &h, &json!({"video": {"path": "/a.ts"}, "questions": {"y": {}}})));
        assert_ne!(by_path, key("m", p, &h, &json!({"video": {"path": "/b.ts"}})));
        assert_eq!(key("m", p, &h, &json!({"video": {"clip": "c1"}})), Some(clip_key("m", "c1")));
        assert_eq!(
            key("m", p, &h, &json!({"state": "s", "questions": {"x": {}}})),
            key("m", p, &h, &json!({"state": "s"}))
        );
    }

    #[test]
    fn completions_and_responses() {
        let h = HeaderMap::new();
        let long = "x".repeat(10_000);
        let p1 = json!({"prompt": format!("{long}a")});
        let p2 = json!({"prompt": format!("{long}b")});
        assert_eq!(key("m", "/v1/completions", &h, &p1), key("m", "/v1/completions", &h, &p2));
        let r1 = json!({"instructions": "be brief", "input": [{"role": "user", "content": "hi"}]});
        let r2 = json!({"instructions": "be brief", "input": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]});
        assert_eq!(key("m", "/v1/responses", &h, &r1), key("m", "/v1/responses", &h, &r2));
    }

    #[test]
    fn the_map_expires_and_stays_bounded() {
        let a = Affinity::new(Duration::from_millis(50), 4);
        a.put(1, "w1");
        assert_eq!(a.get(1).as_deref(), Some("w1"));
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(a.get(1), None);
        let a = Affinity::new(Duration::from_secs(60), 4);
        for k in 0..20 {
            a.put(k, "w");
        }
        assert!(a.len() <= 4, "{}", a.len());
        assert_eq!(a.get(19).as_deref(), Some("w"), "the newest stays");
    }
}
