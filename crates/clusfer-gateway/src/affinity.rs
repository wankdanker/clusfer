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
use serde_json::value::RawValue;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// How much of a plain-text prompt goes into its key.
const PROMPT_PREFIX: usize = 4096;

/// The fields of a request body the gateway reads. Everything else, such as the rest of a
/// long conversation or its images, is skipped without being parsed into a tree, and the
/// fields kept are borrowed text, parsed only when needed.
#[derive(Debug, Default, serde::Deserialize)]
pub struct Head<'a> {
    #[serde(borrow, default)]
    model: Option<&'a RawValue>,
    #[serde(borrow, default)]
    prompt_cache_key: Option<&'a RawValue>,
    #[serde(borrow, default)]
    messages: Option<&'a RawValue>,
    #[serde(borrow, default)]
    prompt: Option<&'a RawValue>,
    #[serde(borrow, default)]
    instructions: Option<&'a RawValue>,
    #[serde(borrow, default)]
    input: Option<&'a RawValue>,
    #[serde(borrow, default)]
    video: Option<&'a RawValue>,
    #[serde(borrow, default)]
    state: Option<&'a RawValue>,
}

fn parse(raw: Option<&RawValue>) -> Value {
    raw.and_then(|r| serde_json::from_str(r.get()).ok()).unwrap_or(Value::Null)
}

fn text(raw: Option<&RawValue>) -> Option<String> {
    raw.and_then(|r| serde_json::from_str::<String>(r.get()).ok())
}

impl Head<'_> {
    /// The model it names, if a string.
    pub fn model(&self) -> Option<String> {
        text(self.model)
    }

    /// The System One clip it asks about, if any.
    pub fn clip(&self) -> Option<String> {
        parse(self.video)["clip"].as_str().map(str::to_string)
    }
}

/// A conversation's key for `model`, if the request has one.
pub fn key(model: &str, path: &str, headers: &axum::http::HeaderMap, body: &Head) -> Option<u128> {
    let explicit = headers
        .get("x-session-affinity")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
        .or_else(|| text(body.prompt_cache_key))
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
fn prefix(path: &str, body: &Head) -> Option<String> {
    match path {
        "/v1/chat/completions" => through_first_user(body.messages?),
        "/v1/completions" => {
            let first = match text(body.prompt) {
                Some(t) => t,
                None => {
                    let list: Vec<&RawValue> = serde_json::from_str(body.prompt?.get()).ok()?;
                    text(Some(list.first()?))?
                }
            };
            Some(head(&first))
        }
        "/v1/responses" => {
            let instructions = text(body.instructions).unwrap_or_default();
            let rest = match text(body.input) {
                Some(t) => head(&t),
                None => through_first_user(body.input?)?,
            };
            Some(format!("{instructions}\0{rest}"))
        }
        "/v1/systemone" => {
            // A video question is about a clip the server caches: follow-ups name the clip it
            // returned (see `clip_key`), or the same file or URL again.
            let v = parse(body.video);
            if let Some(c) = v["clip"].as_str() {
                return Some(clip_material(c));
            }
            if let Some(src) = v["path"].as_str().or_else(|| v["url"].as_str()) {
                return Some(format!("video\0{src}"));
            }
            let state = parse(body.state);
            Some(head(&state.as_str().map(str::to_string).unwrap_or_else(|| state.to_string())))
        }
        // Embeddings and reranking keep nothing between requests.
        _ => None,
    }
}

/// The messages up to and including the first from the user, as JSON. Only those are parsed.
fn through_first_user(messages: &RawValue) -> Option<String> {
    let list: Vec<&RawValue> = serde_json::from_str(messages.get()).ok()?;
    let mut kept = Vec::new();
    for m in list {
        let v: Value = serde_json::from_str(m.get()).ok()?;
        let user = v["role"] == "user";
        kept.push(v);
        if user {
            break;
        }
    }
    (!kept.is_empty()).then(|| serde_json::to_string(&kept).unwrap_or_default())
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

    /// `super::key` for a body given as a JSON value.
    fn key(model: &str, path: &str, h: &HeaderMap, body: &Value) -> Option<u128> {
        let text = body.to_string();
        let head: Head = serde_json::from_str(&text).unwrap();
        super::key(model, path, h, &head)
    }

    #[test]
    fn the_head_reads_only_what_routing_needs() {
        let body = r#"{"model": "m", "stream": true, "messages": [{"role": "user", "content": "hi"}],
            "video": {"clip": "c1"}, "tools": [{"type": "function"}], "model_extra": {"deep": [1, 2]}}"#;
        let head: Head = serde_json::from_str(body).unwrap();
        assert_eq!(head.model().as_deref(), Some("m"));
        assert_eq!(head.clip().as_deref(), Some("c1"));
        let odd: Head = serde_json::from_str(r#"{"model": 7}"#).unwrap();
        assert_eq!(odd.model(), None, "a model that is not a string names no model");
        assert!(serde_json::from_str::<Head>(r#""just text""#).is_err());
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
