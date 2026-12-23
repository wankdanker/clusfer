//! `request-map=PATH`: reshape a request before it goes to the engine, for a server whose API
//! differs from OpenAI's for some endpoint. OpenRouter's speech to text, for one, takes JSON
//! with the audio in base64 where OpenAI's takes a multipart form.
//!
//! The file is JSON, keyed by endpoint name (`chat`, `transcriptions`, ...). Each entry may say:
//!
//! - `body`: the body to send instead, as a template. A string that is a whole reference is
//!   replaced by what it names: `$field` is a field of the request (a JSON field, or a form's
//!   text field), `$model` the model's name at the engine, and `$field.base64`, `.ext`,
//!   `.name`, `.type` or `.size` describe an uploaded file. `:number`, `:int`, `:bool`, `:json`
//!   or `:string` after a reference converts it (form fields are text). A reference to
//!   something the request does not have leaves its member out, and an object or array left
//!   with nothing in it is left out too. `$$` starts a string that begins with `$`.
//! - `defaults`: fields added to a JSON body where the request does not set them.
//! - `override`: fields set in a JSON body whatever the request said.
//! - `path`: another path to send it to, such as `/v1/audio/speech-to-text`.
//!
//! Endpoints without an entry go through unchanged. The body sent is JSON whenever an entry
//! applies.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use clusfer_proto::registry::ENDPOINTS;
use serde_json::{Map, Value};
use std::collections::HashMap;

/// What a map does to one endpoint's requests.
#[derive(Debug, Clone, Default)]
struct Entry {
    path: Option<String>,
    body: Option<Value>,
    defaults: Option<Map<String, Value>>,
    overrides: Option<Map<String, Value>>,
}

/// A model's request map, by API path.
#[derive(Debug, Clone, Default)]
pub struct RequestMap {
    entries: HashMap<String, Entry>,
}

/// A reshaped request.
#[derive(Debug, PartialEq)]
pub struct Reshaped {
    pub path: String,
    pub content_type: String,
    pub body: Bytes,
}

const ATTRS: &[&str] = &["base64", "ext", "name", "type", "size"];
const TYPES: &[&str] = &["string", "number", "int", "bool", "json"];

/// A parsed `$name[.attr][:type]`.
struct Ref<'a> {
    name: &'a str,
    attr: Option<&'a str>,
    ty: Option<&'a str>,
}

fn parse_ref(s: &str) -> Result<Ref<'_>, String> {
    let body = &s[1..];
    let (path, ty) = match body.split_once(':') {
        Some((p, t)) => (p, Some(t)),
        None => (body, None),
    };
    let (name, attr) = match path.split_once('.') {
        Some((n, a)) => (n, Some(a)),
        None => (path, None),
    };
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
        return Err(format!("'{s}': '{name}' is not a field name (use $$ for a literal '$')"));
    }
    if let Some(a) = attr
        && !ATTRS.contains(&a)
    {
        return Err(format!("'{s}': .{a} is not known ({})", ATTRS.join(", ")));
    }
    if let Some(t) = ty
        && !TYPES.contains(&t)
    {
        return Err(format!("'{s}': :{t} is not known ({})", TYPES.join(", ")));
    }
    Ok(Ref { name, attr, ty })
}

/// Check every reference in a template.
fn check(t: &Value) -> Result<(), String> {
    match t {
        Value::String(s) if s.starts_with('$') && !s.starts_with("$$") => parse_ref(s).map(|_| ()),
        Value::Array(a) => a.iter().try_for_each(check),
        Value::Object(o) => o.values().try_for_each(check),
        _ => Ok(()),
    }
}

impl RequestMap {
    /// Read a map file.
    pub fn load(path: &str) -> Result<RequestMap, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("request-map {path}: {e}"))?;
        RequestMap::parse(&text).map_err(|e| format!("request-map {path}: {e}"))
    }

    pub fn parse(text: &str) -> Result<RequestMap, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("not JSON: {e}"))?;
        let Value::Object(top) = v else { return Err("must be a JSON object keyed by endpoint".into()) };
        let mut entries = HashMap::new();
        for (endpoint, e) in top {
            let Some((_, path)) = ENDPOINTS.iter().find(|(n, _)| *n == endpoint) else {
                let known: Vec<_> = ENDPOINTS.iter().map(|(n, _)| *n).collect();
                return Err(format!("'{endpoint}' is not an endpoint ({})", known.join(", ")));
            };
            let Value::Object(e) = e else { return Err(format!("{endpoint}: must be an object")) };
            let mut entry = Entry::default();
            for (k, v) in e {
                match (k.as_str(), v) {
                    ("path", Value::String(p)) if p.starts_with('/') => entry.path = Some(p),
                    ("path", _) => return Err(format!("{endpoint}: path must be a string starting with '/'")),
                    ("body", v) => {
                        check(&v).map_err(|e| format!("{endpoint}: body: {e}"))?;
                        entry.body = Some(v);
                    }
                    ("defaults", Value::Object(o)) => entry.defaults = Some(o),
                    ("override", Value::Object(o)) => entry.overrides = Some(o),
                    ("defaults" | "override", _) => return Err(format!("{endpoint}: {k} must be an object")),
                    (other, _) => {
                        return Err(format!("{endpoint}: '{other}' is not known (path, body, defaults, override)"));
                    }
                }
            }
            let form = matches!(endpoint.as_str(), "transcriptions" | "translations");
            if form && entry.body.is_none() && (entry.defaults.is_some() || entry.overrides.is_some()) {
                return Err(format!(
                    "{endpoint}: requests here are forms, so defaults and override need a body template"
                ));
            }
            entries.insert(path.to_string(), entry);
        }
        Ok(RequestMap { entries })
    }

    /// Whether the map changes requests to `path`.
    pub fn covers(&self, path: &str) -> bool {
        self.entries.contains_key(path)
    }

    /// Reshape a request to `path`, or `None` when the map has no entry for it. `model` is the
    /// model's name at the engine. An error is the caller's: the request does not fit the map.
    pub async fn apply(
        &self,
        path: &str,
        content_type: &str,
        body: &Bytes,
        model: &str,
    ) -> Option<Result<Reshaped, String>> {
        let entry = self.entries.get(path)?;
        Some(apply(entry, path, content_type, body, model).await)
    }
}

/// An uploaded file.
struct File {
    name: Option<String>,
    content_type: Option<String>,
    data: Bytes,
}

/// What a template can refer to.
#[derive(Default)]
struct Input {
    fields: Map<String, Value>,
    files: HashMap<String, File>,
    /// The request was JSON (an object), so it can be the body itself.
    json: bool,
}

async fn read(content_type: &str, body: &Bytes) -> Result<Input, String> {
    if content_type.starts_with("multipart/form-data") {
        let boundary = multer::parse_boundary(content_type).map_err(|e| format!("the form: {e}"))?;
        let chunk = body.clone();
        let mut form =
            multer::Multipart::new(futures::stream::once(async move { Ok::<_, std::io::Error>(chunk) }), boundary);
        let mut input = Input::default();
        while let Some(field) = form.next_field().await.map_err(|e| format!("the form: {e}"))? {
            let raw = field.name().unwrap_or_default().to_string();
            let listed = raw.ends_with("[]");
            let name = raw.trim_end_matches("[]").to_string();
            if let Some(file_name) = field.file_name().map(str::to_string) {
                let ct = field.content_type().map(|m| m.essence_str().to_string());
                let data = field.bytes().await.map_err(|e| format!("the form: {e}"))?;
                input.files.insert(name, File { name: Some(file_name), content_type: ct, data });
                continue;
            }
            let text = field.text().await.map_err(|e| format!("the form: {e}"))?;
            match input.fields.get_mut(&name) {
                Some(Value::Array(a)) => a.push(Value::String(text)),
                Some(one) => *one = Value::Array(vec![one.take(), Value::String(text)]),
                None if listed => {
                    input.fields.insert(name, Value::Array(vec![Value::String(text)]));
                }
                None => {
                    input.fields.insert(name, Value::String(text));
                }
            }
        }
        return Ok(input);
    }
    match serde_json::from_slice::<Value>(body) {
        Ok(Value::Object(fields)) => Ok(Input { fields, files: HashMap::new(), json: true }),
        _ => Err("the body is neither a JSON object nor a multipart form".into()),
    }
}

async fn apply(entry: &Entry, path: &str, content_type: &str, body: &Bytes, model: &str) -> Result<Reshaped, String> {
    let input = read(content_type, body).await?;
    let mut out = match &entry.body {
        Some(t) => eval(t, &input, model)?.unwrap_or_else(|| Value::Object(Map::new())),
        None if input.json => {
            let mut fields = input.fields.clone();
            fields.insert("model".into(), Value::String(model.to_string()));
            Value::Object(fields)
        }
        None => return Err("this endpoint's map needs a JSON request".into()),
    };
    if let Value::Object(o) = &mut out {
        if let Some(d) = &entry.defaults {
            fill(o, d);
        }
        if let Some(s) = &entry.overrides {
            set(o, s);
        }
    }
    Ok(Reshaped {
        path: entry.path.clone().unwrap_or_else(|| path.to_string()),
        content_type: "application/json".into(),
        body: Bytes::from(serde_json::to_vec(&out).expect("JSON")),
    })
}

/// Add `from`'s fields where `to` has none, looking inside objects both have.
fn fill(to: &mut Map<String, Value>, from: &Map<String, Value>) {
    for (k, v) in from {
        match (to.get_mut(k), v) {
            (Some(Value::Object(t)), Value::Object(f)) => fill(t, f),
            (Some(_), _) => {}
            (None, _) => {
                to.insert(k.clone(), v.clone());
            }
        }
    }
}

/// Set `from`'s fields in `to`, looking inside objects both have.
fn set(to: &mut Map<String, Value>, from: &Map<String, Value>) {
    for (k, v) in from {
        match (to.get_mut(k), v) {
            (Some(Value::Object(t)), Value::Object(f)) => set(t, f),
            _ => {
                to.insert(k.clone(), v.clone());
            }
        }
    }
}

fn eval(t: &Value, input: &Input, model: &str) -> Result<Option<Value>, String> {
    Ok(match t {
        Value::String(s) if s.starts_with("$$") => Some(Value::String(s[1..].to_string())),
        Value::String(s) if s.starts_with('$') => resolve(&parse_ref(s)?, input, model)?,
        Value::Array(a) => {
            let items = a.iter().map(|v| eval(v, input, model)).collect::<Result<Vec<_>, _>>()?;
            let items: Vec<Value> = items.into_iter().flatten().collect();
            (a.is_empty() || !items.is_empty()).then_some(Value::Array(items))
        }
        Value::Object(o) => {
            let mut out = Map::new();
            for (k, v) in o {
                if let Some(v) = eval(v, input, model)? {
                    out.insert(k.clone(), v);
                }
            }
            (o.is_empty() || !out.is_empty()).then_some(Value::Object(out))
        }
        other => Some(other.clone()),
    })
}

fn resolve(r: &Ref, input: &Input, model: &str) -> Result<Option<Value>, String> {
    let value = match r.attr {
        Some(attr) => {
            let Some(f) = input.files.get(r.name) else { return Ok(None) };
            match attr {
                "base64" => Some(Value::String(STANDARD.encode(&f.data))),
                "ext" => extension(f).map(Value::String),
                "name" => f.name.clone().map(Value::String),
                "type" => f.content_type.clone().map(Value::String),
                "size" => Some(Value::from(f.data.len())),
                _ => unreachable!("checked when parsed"),
            }
        }
        None if r.name == "model" => Some(Value::String(model.to_string())),
        None => input.fields.get(r.name).cloned(),
    };
    match (value, r.ty) {
        (Some(v), Some(ty)) => convert(v, ty, r.name).map(Some),
        (v, _) => Ok(v),
    }
}

/// A file's format, from its name, else its content type: `wav`, `mp3`, ...
fn extension(f: &File) -> Option<String> {
    if let Some(ext) = f.name.as_deref().and_then(|n| n.rsplit_once('.')).map(|(_, e)| e.to_ascii_lowercase())
        && !ext.is_empty()
    {
        return Some(ext);
    }
    let ct = f.content_type.as_deref()?;
    let sub = ct.split_once('/')?.1;
    Some(
        match sub {
            "mpeg" | "mp3" => "mp3",
            "wav" | "x-wav" | "wave" | "vnd.wave" => "wav",
            "x-flac" | "flac" => "flac",
            "mp4" | "x-m4a" | "m4a" => "m4a",
            "ogg" => "ogg",
            "webm" => "webm",
            other => other,
        }
        .to_string(),
    )
}

fn convert(v: Value, ty: &str, name: &str) -> Result<Value, String> {
    if let Value::Array(items) = v {
        return items.into_iter().map(|i| convert(i, ty, name)).collect::<Result<Vec<_>, _>>().map(Value::Array);
    }
    let Value::String(s) = &v else {
        return Ok(match ty {
            "string" => Value::String(v.to_string()),
            _ => v,
        });
    };
    let bad = |what: &str| format!("field '{name}': '{s}' is not {what}");
    Ok(match ty {
        "string" => v,
        "number" => match s.trim().parse::<i64>() {
            Ok(i) => Value::from(i),
            Err(_) => s
                .trim()
                .parse::<f64>()
                .ok()
                .and_then(serde_json::Number::from_f64)
                .map(Value::Number)
                .ok_or_else(|| bad("a number"))?,
        },
        "int" => Value::from(s.trim().parse::<i64>().map_err(|_| bad("a whole number"))?),
        "bool" => match s.trim() {
            "true" | "1" | "yes" | "on" => Value::Bool(true),
            "false" | "0" | "no" | "off" => Value::Bool(false),
            _ => return Err(bad("true or false")),
        },
        "json" => serde_json::from_str(s).map_err(|_| bad("JSON"))?,
        _ => unreachable!("checked when parsed"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const STT: &str = r#"{"transcriptions": {"body": {
        "model": "$model",
        "input_audio": {"data": "$file.base64", "format": "$file.ext"},
        "language": "$language",
        "temperature": "$temperature:number",
        "timestamp_granularities": "$timestamp_granularities",
        "literal": "$$5",
        "fixed": 1
    }}}"#;

    fn form(parts: &[(&str, Option<&str>, &[u8])]) -> (String, Bytes) {
        let mut b = Vec::new();
        for (name, file, data) in parts {
            b.extend_from_slice(b"--XyZ\r\n");
            match file {
                Some(f) => b.extend_from_slice(
                    format!(
                        "Content-Disposition: form-data; name=\"{name}\"; filename=\"{f}\"\r\nContent-Type: audio/wav\r\n\r\n"
                    )
                    .as_bytes(),
                ),
                None => b.extend_from_slice(format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes()),
            }
            b.extend_from_slice(data);
            b.extend_from_slice(b"\r\n");
        }
        b.extend_from_slice(b"--XyZ--\r\n");
        ("multipart/form-data; boundary=XyZ".into(), Bytes::from(b))
    }

    async fn run(map: &str, path: &str, ct: &str, body: &Bytes) -> Result<(Reshaped, Value), String> {
        let m = RequestMap::parse(map).unwrap();
        let r = m.apply(path, ct, body, "openai/whisper-large-v3-turbo").await.expect("an entry")?;
        let v = serde_json::from_slice(&r.body).unwrap();
        Ok((r, v))
    }

    #[tokio::test]
    async fn a_form_becomes_json_with_the_audio_in_base64() {
        let (ct, body) = form(&[
            ("model", None, b"stt"),
            ("file", Some("Clip.WAV"), b"RIFFdata"),
            ("temperature", None, b"0.2"),
            ("timestamp_granularities[]", None, b"word"),
            ("timestamp_granularities[]", None, b"segment"),
        ]);
        let (r, v) = run(STT, "/v1/audio/transcriptions", &ct, &body).await.unwrap();
        assert_eq!(r.path, "/v1/audio/transcriptions");
        assert_eq!(r.content_type, "application/json");
        assert_eq!(
            v,
            serde_json::json!({
                "model": "openai/whisper-large-v3-turbo",
                "input_audio": {"data": STANDARD.encode(b"RIFFdata"), "format": "wav"},
                "temperature": 0.2,
                "timestamp_granularities": ["word", "segment"],
                "literal": "$5",
                "fixed": 1
            }),
            "language was not sent, so it is left out"
        );
    }

    #[tokio::test]
    async fn missing_parts_drop_out_and_bad_values_are_the_callers_error() {
        let (ct, body) = form(&[("model", None, b"stt"), ("temperature", None, b"warm")]);
        let e = run(STT, "/v1/audio/transcriptions", &ct, &body).await.unwrap_err();
        assert!(e.contains("temperature") && e.contains("not a number"), "{e}");
        let (ct, body) = form(&[("model", None, b"stt")]);
        let (_, v) = run(STT, "/v1/audio/transcriptions", &ct, &body).await.unwrap();
        assert!(v.get("input_audio").is_none(), "an object left empty is dropped: {v}");
        let e = run(STT, "/v1/audio/transcriptions", "text/plain", &Bytes::from_static(b"hi")).await.unwrap_err();
        assert!(e.contains("neither"), "{e}");
    }

    #[tokio::test]
    async fn json_requests_get_defaults_and_overrides() {
        let map = r#"{"chat": {
            "defaults": {"provider": {"order": ["akashml/fp8"], "allow_fallbacks": false}, "reasoning": {"effort": "medium"}},
            "override": {"provider": {"require_parameters": true}}
        }}"#;
        let body = Bytes::from_static(br#"{"model":"q","messages":[],"reasoning":{"effort":"high"}}"#);
        let (_, v) = run(map, "/v1/chat/completions", "application/json", &body).await.unwrap();
        assert_eq!(v["model"], "openai/whisper-large-v3-turbo", "the engine's name for the model");
        assert_eq!(v["reasoning"]["effort"], "high", "the caller's value wins over a default");
        assert_eq!(v["provider"]["order"][0], "akashml/fp8");
        assert_eq!(v["provider"]["require_parameters"], true);
        let body = Bytes::from_static(br#"{"provider":{"require_parameters":false,"order":["x"]}}"#);
        let (_, v) = run(map, "/v1/chat/completions", "application/json", &body).await.unwrap();
        assert_eq!(
            v["provider"],
            serde_json::json!({"require_parameters": true, "order": ["x"], "allow_fallbacks": false})
        );
    }

    #[tokio::test]
    async fn json_fields_convert_and_paths_move() {
        let map = r#"{"embeddings": {"path": "/v1/embed", "body": {"m": "$model", "texts": "$input", "dim": "$dimensions:int", "cfg": "$cfg:json"}}}"#;
        let body = Bytes::from_static(br#"{"input":["a","b"],"dimensions":"1024","cfg":"{\"x\":1}"}"#);
        let (r, v) = run(map, "/v1/embeddings", "application/json", &body).await.unwrap();
        assert_eq!(r.path, "/v1/embed");
        assert_eq!(
            v,
            serde_json::json!({"m": "openai/whisper-large-v3-turbo", "texts": ["a", "b"], "dim": 1024, "cfg": {"x": 1}})
        );
        let m = RequestMap::parse(map).unwrap();
        assert!(
            m.apply("/v1/chat/completions", "application/json", &body, "x").await.is_none(),
            "other endpoints pass"
        );
    }

    #[test]
    fn bad_maps_fail_when_loaded() {
        for (map, says) in [
            ("[]", "JSON object"),
            (r#"{"speech": {}}"#, "not an endpoint"),
            (r#"{"chat": {"bdy": {}}}"#, "not known"),
            (r#"{"chat": {"body": {"a": "$file.mp3"}}}"#, ".mp3"),
            (r#"{"chat": {"body": {"a": "$x:float"}}}"#, ":float"),
            (r#"{"chat": {"body": {"a": "$ x"}}}"#, "field name"),
            (r#"{"chat": {"path": "v1/x"}}"#, "path"),
            (r#"{"chat": {"defaults": []}}"#, "object"),
            (r#"{"transcriptions": {"defaults": {"a": 1}}}"#, "body template"),
        ] {
            let e = RequestMap::parse(map).unwrap_err();
            assert!(e.contains(says), "{map}: {e}");
        }
    }

    #[test]
    fn the_shipped_maps_load() {
        for map in [
            include_str!("../../../deploy/request-maps/openrouter-pinned-hosts.json"),
            include_str!("../../../deploy/request-maps/openrouter-transcriptions-base64.json"),
        ] {
            RequestMap::parse(map).unwrap();
        }
    }

    #[test]
    fn formats_come_from_the_name_or_the_type() {
        let f = |name: Option<&str>, ct: Option<&str>| {
            extension(&File {
                name: name.map(str::to_string),
                content_type: ct.map(str::to_string),
                data: Bytes::new(),
            })
        };
        assert_eq!(f(Some("a.MP3"), None).as_deref(), Some("mp3"));
        assert_eq!(f(Some("blob"), Some("audio/mpeg")).as_deref(), Some("mp3"));
        assert_eq!(f(None, Some("audio/x-wav")).as_deref(), Some("wav"));
        assert_eq!(f(None, None), None);
    }
}
