//! `request-map=PATH`: reshape a model's requests before they go to the engine, and its
//! replies before they go back, for a server whose API differs from OpenAI's for some endpoint
//! (OpenRouter's speech to text takes JSON with the audio in base64), or to make replies carry
//! fields another API has (`usage.cost` and `provider`, as OpenRouter's do).
//!
//! The file is JSON, keyed by endpoint name (`chat`, `transcriptions`, ...). Each entry has a
//! `request` section, a `response` section, or both; keys given directly on the entry are its
//! `request` section, as in maps written before responses could be reshaped. A section may say:
//!
//! - `body`: the body to send instead, as a template. A string that is a whole reference is
//!   replaced by what it names: `$field` is a field of the request or reply (a JSON field, or a
//!   form's text field), `$model` the model's name at the engine, and `$field.base64`, `.ext`,
//!   `.name`, `.type` or `.size` describe an uploaded file. `:number`, `:int`, `:bool`, `:json`
//!   or `:string` after a reference converts it (form fields are text). A reference to
//!   something the body does not have leaves its member out, and an object or array left
//!   with nothing in it is left out too. `$$` starts a string that begins with `$`.
//!   A field goes into a slot as a single value or a list of single values; an object needs
//!   `:json`, so a slot cannot carry more than the operator meant.
//! - `strip`: fields removed (`models`, or `provider.only` inside an object).
//! - `defaults`: fields added where the body does not have them. Advisory: a value already
//!   there wins.
//! - `override`: fields set whatever the body said. `"provider": {...}` replaces the whole
//!   value; a dotted key, `"usage.cost": 0`, sets one field inside an object, making the object
//!   if it is missing and keeping its other fields.
//! - `path` (requests only): another path to send it to, such as `/v1/audio/speech-to-text`.
//! - `max_bytes`: the largest body the section reshapes (default 25 MiB). A larger request is
//!   refused with a 413; a larger reply is answered with a 502, since reshaping (base64 above
//!   all) multiplies a body's memory.
//!
//! The steps run in that order: `body` (or the body as it came), `strip`, `defaults`,
//! `override`. Endpoints without an entry go through unchanged. A request the map changes is
//! sent as JSON. Only a `body` template, or `strip` and `override`, limit what a caller can
//! send: without them every field the caller sends reaches the engine.
//!
//! Replies: a `response` section changes successful JSON replies; errors and other content
//! (text, audio) pass as they are. In a stream each event is reshaped on its own, and a dotted
//! key only goes on the events that have its object: `usage.cost` on the event with the usage,
//! `provider` on every event. When a `response` section sets anything under `usage`, streamed
//! requests ask the engine for that usage event (`stream_options.include_usage`).
//!
//! The model line can say the same without a file: a `map.` key is a path into the file and its
//! value what goes there, as in `map.chat.response.override.usage.cost=0`. Leaving out the
//! endpoint, `map.response.override.usage.cost=0`, means every endpoint (for requests, those
//! whose requests are JSON or whose entry has a `body`). Values for `override`, `defaults` and
//! `max_bytes` that are JSON (`0`, `true`, `[1,2]`) are that value, anything else a string;
//! `strip` takes `models+plugins`. A `body` template needs the file: the model line drops
//! double quotes. With a file as well, the line's fields are added to it and win: `override`,
//! `defaults` and `strip` add fields, `path` and `max_bytes` replace the file's.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use clusfer_proto::registry::ENDPOINTS;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::Arc;

/// What a map does to one side (request or reply) of one endpoint.
#[derive(Debug, Clone)]
struct Section {
    path: Option<String>,
    body: Option<Value>,
    strip: Vec<Vec<String>>,
    defaults: Vec<(Vec<String>, Value)>,
    overrides: Vec<(Vec<String>, Value)>,
    max_bytes: usize,
}

impl Default for Section {
    fn default() -> Self {
        Section {
            path: None,
            body: None,
            strip: Vec::new(),
            defaults: Vec::new(),
            overrides: Vec::new(),
            max_bytes: DEFAULT_MAX_BYTES,
        }
    }
}

impl Section {
    /// Whether the section sets anything under the top-level field `field`.
    fn sets(&self, field: &str) -> bool {
        self.defaults.iter().chain(&self.overrides).any(|(p, _)| p[0] == field)
    }

    /// `strip`, `defaults` and `override`, in that order. `create`: whether a dotted key makes
    /// the objects on its path (not in a stream's events).
    fn edit(&self, o: &mut Map<String, Value>, create: bool) {
        for path in &self.strip {
            strip(o, path);
        }
        for (path, v) in &self.defaults {
            put(o, path, v, create, true);
        }
        for (path, v) in &self.overrides {
            put(o, path, v, create, false);
        }
    }
}

/// One endpoint's entry.
#[derive(Debug, Clone, Default)]
struct Entry {
    request: Option<Arc<Section>>,
    response: Option<Arc<Section>>,
}

/// What a section reshapes when it does not say `max_bytes`: OpenAI's own upload limit.
pub const DEFAULT_MAX_BYTES: usize = 25 * 1024 * 1024;
/// How much of a caller's value an error message repeats.
const ECHO: usize = 64;
const FORMS: &[&str] = &["transcriptions", "translations"];

/// A model's map, by API path.
#[derive(Debug, Clone, Default)]
pub struct RequestMap {
    entries: HashMap<String, Arc<Entry>>,
}

/// A reshaped request. `path` is `None` when the entry keeps the request's own path.
#[derive(Debug, PartialEq)]
pub struct Reshaped {
    pub path: Option<String>,
    pub content_type: String,
    pub body: Bytes,
}

/// Why a body could not be reshaped, answered with this status.
#[derive(Debug, PartialEq)]
pub struct Refused {
    pub status: u16,
    pub message: String,
}

impl From<String> for Refused {
    fn from(message: String) -> Self {
        Refused { status: 400, message }
    }
}

impl From<&str> for Refused {
    fn from(message: &str) -> Self {
        Refused { status: 400, message: message.to_string() }
    }
}

/// At most [`ECHO`] characters of a caller's value, for an error message.
fn short(s: &str) -> String {
    let mut out: String = s.chars().take(ECHO).collect();
    if out.len() < s.len() {
        out.push_str("...");
    }
    out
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

/// `provider.only` as `["provider", "only"]`.
fn dotted(field: &str) -> Option<Vec<String>> {
    let parts: Vec<String> = field.split('.').map(str::to_string).collect();
    (!field.is_empty() && parts.iter().all(|p| !p.is_empty())).then_some(parts)
}

const SECTION_KEYS: &str = "path, body, strip, defaults, override, max_bytes";

fn parse_section(at: &str, e: Map<String, Value>, response: bool) -> Result<Section, String> {
    let mut s = Section::default();
    for (k, v) in e {
        match (k.as_str(), v) {
            ("path", _) if response => return Err(format!("{at}: path is for requests only")),
            ("path", Value::String(p)) if p.starts_with('/') => s.path = Some(p),
            ("path", _) => return Err(format!("{at}: path must be a string starting with '/'")),
            ("body", v) => {
                check(&v).map_err(|e| format!("{at}: body: {e}"))?;
                s.body = Some(v);
            }
            ("defaults" | "override", Value::Object(o)) => {
                let mut fields = Vec::new();
                for (field, v) in o {
                    let path = dotted(&field)
                        .ok_or_else(|| format!("{at}: {k}: '{field}' is not a field name or a dotted path"))?;
                    fields.push((path, v));
                }
                if k == "defaults" { s.defaults = fields } else { s.overrides = fields }
            }
            ("defaults" | "override", _) => return Err(format!("{at}: {k} must be an object")),
            ("strip", Value::Array(items)) => {
                for item in items {
                    let path = item.as_str().and_then(dotted).ok_or_else(|| {
                        format!("{at}: strip takes field names such as \"models\" or \"provider.only\", not {item}")
                    })?;
                    s.strip.push(path);
                }
            }
            ("strip", _) => return Err(format!("{at}: strip must be a list of field names")),
            ("max_bytes", Value::Number(n)) if n.as_u64().is_some_and(|b| b > 0) => {
                s.max_bytes = n.as_u64().unwrap_or_default() as usize;
            }
            ("max_bytes", _) => return Err(format!("{at}: max_bytes must be a positive number of bytes")),
            (other, _) => return Err(format!("{at}: '{other}' is not known ({SECTION_KEYS})")),
        }
    }
    Ok(s)
}

/// A form request has no JSON to edit unless a template makes some.
fn form_check(endpoint: &str, s: &Section) -> Result<(), String> {
    if FORMS.contains(&endpoint)
        && s.body.is_none()
        && (!s.defaults.is_empty() || !s.overrides.is_empty() || !s.strip.is_empty())
    {
        return Err(format!(
            "{endpoint}: requests here are forms, so strip, defaults and override need a body template"
        ));
    }
    Ok(())
}

impl RequestMap {
    /// Read a map file.
    pub fn load(path: &str) -> Result<RequestMap, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("request-map {path}: {e}"))?;
        RequestMap::parse(&text).map_err(|e| format!("request-map {path}: {e}"))
    }

    /// A model's map: its `request-map=` file, if any, with the model line's `map.` keys added.
    /// `None` when it has neither.
    pub fn for_spec(spec: &crate::spec::ModelSpec) -> Result<Option<RequestMap>, String> {
        let mut map = match spec.get("request-map") {
            Some(path) => Some(RequestMap::load(path)?),
            None => None,
        };
        for (key, value) in &spec.options {
            let Some(rest) = key.strip_prefix("map.") else { continue };
            map.get_or_insert_with(RequestMap::default).add_line(rest, value).map_err(|e| format!("{key}=: {e}"))?;
        }
        Ok(map)
    }

    /// Add one model-line key, a path into the file (`chat.response.override.usage.cost`), or
    /// into every endpoint when it starts at the side (`response.override.usage.cost`).
    fn add_line(&mut self, key: &str, value: &str) -> Result<(), String> {
        let mut parts = key.splitn(2, '.');
        let first = parts.next().unwrap_or_default();
        let (endpoint, rest) = match ENDPOINTS.iter().find(|(n, _)| *n == first) {
            Some(e) => (Some(*e), parts.next().unwrap_or_default()),
            None => (None, key),
        };
        let (side, rest) = rest.split_once('.').unwrap_or((rest, ""));
        let response = match side {
            "request" => false,
            "response" => true,
            _ => {
                let known: Vec<_> = ENDPOINTS.iter().map(|(n, _)| *n).collect();
                return Err(format!(
                    "expected map.<endpoint>.request|response.<key> or map.request|response.<key>; endpoints: {}",
                    known.join(", ")
                ));
            }
        };
        let (what, field) = rest.split_once('.').unwrap_or((rest, ""));
        let json = || serde_json::from_str::<Value>(value).unwrap_or_else(|_| Value::String(value.to_string()));
        let v = match what {
            "override" | "defaults" => {
                if field.is_empty() {
                    return Err(format!("{what} needs a field: {what}.<field>"));
                }
                let mut o = Map::new();
                o.insert(field.to_string(), json());
                Value::Object(o)
            }
            _ if !field.is_empty() => return Err(format!("'{what}' takes no field after it")),
            "strip" => Value::Array(value.split('+').map(|f| Value::String(f.trim().to_string())).collect()),
            // The model line drops double quotes (they guard commas), so JSON with strings in it
            // cannot be written there.
            "body" => return Err("a body template goes in a request-map file, not on the model line".into()),
            "path" if endpoint.is_none() => return Err("path needs an endpoint: map.<endpoint>.request.path".into()),
            "path" => Value::String(value.to_string()),
            "max_bytes" => json(),
            other => return Err(format!("'{other}' is not known ({SECTION_KEYS})")),
        };
        let mut o = Map::new();
        o.insert(what.to_string(), v);
        let at = format!("map.{key}");
        let add = parse_section(&at, o, response)?;
        let targets: Vec<(&str, &str)> = match endpoint {
            Some(e) => vec![e],
            None => ENDPOINTS.to_vec(),
        };
        for (name, api) in targets {
            let entry = Arc::make_mut(self.entries.entry(api.to_string()).or_default());
            let slot = if response { &mut entry.response } else { &mut entry.request };
            // A form request has no JSON to set a field in unless a template makes some.
            if endpoint.is_none()
                && !response
                && FORMS.contains(&name)
                && slot.as_ref().is_none_or(|s| s.body.is_none())
            {
                continue;
            }
            let s = Arc::make_mut(slot.get_or_insert_with(Default::default));
            match what {
                "override" => s.overrides.extend(add.overrides.iter().cloned()),
                // Defaults fill in order, so the line's go first to win over the file's.
                "defaults" => drop(s.defaults.splice(0..0, add.defaults.iter().cloned())),
                "strip" => s.strip.extend(add.strip.iter().cloned()),
                "path" => s.path = add.path.clone(),
                "body" => s.body = add.body.clone(),
                _ => s.max_bytes = add.max_bytes,
            }
            if !response {
                form_check(name, s)?;
            }
        }
        self.entries.retain(|_, e| e.request.is_some() || e.response.is_some());
        Ok(())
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
            let Value::Object(mut e) = e else { return Err(format!("{endpoint}: must be an object")) };
            let mut entry = Entry::default();
            match e.remove("response") {
                Some(Value::Object(r)) => {
                    entry.response = Some(Arc::new(parse_section(&format!("{endpoint}.response"), r, true)?));
                }
                Some(_) => return Err(format!("{endpoint}: response must be an object")),
                None => {}
            }
            let request = match e.remove("request") {
                Some(Value::Object(r)) if e.is_empty() => Some(r),
                Some(Value::Object(_)) => {
                    return Err(format!(
                        "{endpoint}: put request keys in \"request\" or directly on the entry, not both"
                    ));
                }
                Some(_) => return Err(format!("{endpoint}: request must be an object")),
                None => (!e.is_empty()).then_some(e),
            };
            if let Some(r) = request {
                let s = parse_section(&endpoint, r, false)?;
                form_check(&endpoint, &s)?;
                entry.request = Some(Arc::new(s));
            }
            entries.insert(path.to_string(), Arc::new(entry));
        }
        Ok(RequestMap { entries })
    }

    /// Whether the map may change requests to `path`.
    pub fn covers(&self, path: &str) -> bool {
        self.entries.get(path).is_some_and(|e| e.request.is_some() || e.wants_usage())
    }

    /// Reshape a request to `path`, or `None` when the map leaves it as it is. `model` is the
    /// model's name at the engine, and `extra` fields the worker itself puts on every request
    /// (a LoRA selection, say), set last. An error is the caller's: the request does not fit.
    pub async fn apply(
        &self,
        path: &str,
        content_type: &str,
        body: &Bytes,
        model: &str,
        extra: Map<String, Value>,
    ) -> Option<Result<Reshaped, Refused>> {
        let entry = self.entries.get(path)?;
        let usage = entry.wants_usage() && streamed(body);
        let section = match &entry.request {
            Some(s) => s.clone(),
            None if usage => Arc::new(Section::default()),
            None => return None,
        };
        if body.len() > section.max_bytes {
            return Some(Err(Refused {
                status: 413,
                message: format!("the request is {} bytes; this model takes at most {}", body.len(), section.max_bytes),
            }));
        }
        let input = match read(content_type, body).await {
            Ok(i) => i,
            Err(e) => return Some(Err(e.into())),
        };
        let model = model.to_string();
        let target = section.path.clone();
        // Templating, base64 and serializing are CPU work proportional to the request: off the
        // async threads.
        let built = tokio::task::spawn_blocking(move || {
            let mut out = build(&section, input, &model, true, true)?;
            if let Value::Object(o) = &mut out {
                for (k, v) in extra {
                    o.insert(k, v);
                }
                if usage && o.get("stream") == Some(&Value::Bool(true)) {
                    put(o, &["stream_options".into(), "include_usage".into()], &Value::Bool(true), true, false);
                }
            }
            Ok(Bytes::from(serde_json::to_vec(&out).expect("JSON")))
        })
        .await;
        Some(match built {
            Ok(Ok(body)) => Ok(Reshaped { path: target, content_type: "application/json".into(), body }),
            Ok(Err(e)) => Err(e),
            Err(e) => Err(format!("reshaping failed: {e}").into()),
        })
    }

    fn response(&self, path: &str) -> Option<Arc<Section>> {
        self.entries.get(path)?.response.clone()
    }

    /// Whether the map changes successful replies from `path`.
    pub fn reshapes_replies(&self, path: &str) -> bool {
        self.response(path).is_some()
    }

    /// Reshape a whole successful JSON reply from `path`. A reply that is not a JSON object
    /// passes as it is. An error (the reply is too big, or does not fit the template) is the
    /// map's or the engine's, not the caller's: the worker answers it with a 502.
    pub async fn reply(&self, path: &str, body: Bytes, model: &str) -> Result<Bytes, Refused> {
        let Some(section) = self.response(path) else { return Ok(body) };
        if body.len() > section.max_bytes {
            return Err(Refused {
                status: 502,
                message: format!(
                    "the reply is {} bytes; this model reshapes at most {}",
                    body.len(),
                    section.max_bytes
                ),
            });
        }
        let model = model.to_string();
        tokio::task::spawn_blocking(move || {
            let Ok(Value::Object(fields)) = serde_json::from_slice::<Value>(&body) else { return Ok(body) };
            let input = Input { fields, files: HashMap::new(), json: true };
            let out = build(&section, input, &model, false, true)
                .map_err(|e| Refused { status: 502, message: format!("the reply: {}", e.message) })?;
            Ok(Bytes::from(serde_json::to_vec(&out).expect("JSON")))
        })
        .await
        .unwrap_or_else(|e| Err(Refused { status: 502, message: format!("reshaping failed: {e}") }))
    }

    /// Something that reshapes the events of a successful stream from `path`, if the map changes
    /// its replies.
    pub fn events(&self, path: &str, model: &str) -> Option<Events> {
        Some(Events { section: self.response(path)?, model: model.to_string(), buf: Vec::new() })
    }
}

impl Entry {
    /// Whether streams need the engine's usage event, for the reply section to set fields in.
    fn wants_usage(&self) -> bool {
        self.response.as_ref().is_some_and(|r| r.sets("usage"))
    }
}

/// Whether a request body asks for a stream (`"stream": true`).
fn streamed(body: &Bytes) -> bool {
    #[derive(serde::Deserialize)]
    struct Probe {
        #[serde(default)]
        stream: bool,
    }
    serde_json::from_slice::<Probe>(body).is_ok_and(|p| p.stream)
}

/// Reshapes server-sent events as they pass: each `data:` line that is a JSON object (not an
/// error) goes through the reply section. Chunks may split events; a part event waits for the
/// rest, up to `max_bytes`, after which it passes as it is.
pub struct Events {
    section: Arc<Section>,
    model: String,
    buf: Vec<u8>,
}

impl Events {
    /// Take a chunk from the engine; return what can be sent on.
    pub fn push(&mut self, chunk: &[u8]) -> Bytes {
        self.buf.extend_from_slice(chunk);
        let Some(end) = self.buf.windows(2).rposition(|w| w == b"\n\n") else {
            if self.buf.len() > self.section.max_bytes {
                return Bytes::from(std::mem::take(&mut self.buf));
            }
            return Bytes::new();
        };
        let rest = self.buf.split_off(end + 2);
        let done = std::mem::replace(&mut self.buf, rest);
        self.lines(&done)
    }

    /// The end of the stream: whatever is left.
    pub fn finish(&mut self) -> Bytes {
        let done = std::mem::take(&mut self.buf);
        self.lines(&done)
    }

    fn lines(&self, text: &[u8]) -> Bytes {
        let mut out = Vec::with_capacity(text.len() + 64);
        for (i, line) in text.split(|b| *b == b'\n').enumerate() {
            if i > 0 {
                out.push(b'\n');
            }
            match self.event(line) {
                Some(new) => out.extend_from_slice(&new),
                None => out.extend_from_slice(line),
            }
        }
        Bytes::from(out)
    }

    /// One `data:` line reshaped, or `None` to keep it as it is.
    fn event(&self, line: &[u8]) -> Option<Vec<u8>> {
        let (line, cr) = match line.strip_suffix(b"\r") {
            Some(l) => (l, true),
            None => (line, false),
        };
        let data = line.strip_prefix(b"data:")?;
        let Ok(Value::Object(fields)) = serde_json::from_slice::<Value>(data) else { return None };
        if fields.contains_key("error") {
            return None;
        }
        let input = Input { fields, files: HashMap::new(), json: true };
        let out = match build(&self.section, input, &self.model, false, false) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(error = %e.message, "request-map: a stream event did not fit the response section; sent as it was");
                return None;
            }
        };
        let mut new = b"data: ".to_vec();
        new.extend_from_slice(&serde_json::to_vec(&out).expect("JSON"));
        if cr {
            new.push(b'\r');
        }
        Some(new)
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

/// The body a section makes from `input`. `own_model`: a body sent as it came gets the
/// engine's name for the model (requests). `create`: dotted keys make the objects on their path.
fn build(section: &Section, input: Input, model: &str, own_model: bool, create: bool) -> Result<Value, Refused> {
    let mut out = match &section.body {
        Some(t) => {
            let out = eval(t, &input, model)?.unwrap_or_else(|| Value::Object(Map::new()));
            drop(input); // the uploaded files, now copied into the body
            out
        }
        None if input.json => {
            let mut fields = input.fields;
            if own_model {
                fields.insert("model".into(), Value::String(model.to_string()));
            }
            Value::Object(fields)
        }
        None => return Err("this endpoint's map needs a JSON request".into()),
    };
    if let Value::Object(o) = &mut out {
        section.edit(o, create);
    }
    Ok(out)
}

/// Remove the field at `path` (`["provider", "only"]`).
fn strip(o: &mut Map<String, Value>, path: &[String]) {
    match path {
        [] => {}
        [last] => {
            o.remove(last);
        }
        [first, rest @ ..] => {
            if let Some(Value::Object(inner)) = o.get_mut(first) {
                strip(inner, rest);
            }
        }
    }
}

/// Set `v` at `path`. `default`: only where nothing is there yet, looking inside objects both
/// have. `create`: make missing objects on the way; otherwise a path through a missing object
/// is left alone.
fn put(o: &mut Map<String, Value>, path: &[String], v: &Value, create: bool, default: bool) {
    match path {
        [] => {}
        [last] => match (o.get_mut(last), v) {
            (Some(Value::Object(t)), Value::Object(f)) if default => fill(t, f),
            (Some(_), _) if default => {}
            _ => {
                o.insert(last.clone(), v.clone());
            }
        },
        [first, rest @ ..] => {
            match o.get(first) {
                Some(Value::Object(_)) => {}
                Some(_) if default => return, // a value already there wins
                _ if !create => return,
                _ => {
                    o.insert(first.clone(), Value::Object(Map::new()));
                }
            }
            if let Some(Value::Object(inner)) = o.get_mut(first) {
                put(inner, rest, v, create, default);
            }
        }
    }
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
        None => match input.fields.get(r.name) {
            // A slot takes a value or a list of values; anything with structure needs :json.
            Some(v) if r.ty != Some("json") && !flat(v) => {
                return Err(format!(
                    "field '{}' must be a single value or a list of single values here, not an object",
                    r.name
                ));
            }
            v => v.cloned(),
        },
    };
    match (value, r.ty) {
        (Some(v), Some(ty)) => convert(v, ty, r.name).map(Some),
        (v, _) => Ok(v),
    }
}

/// A single value, or a list of single values.
fn flat(v: &Value) -> bool {
    match v {
        Value::Object(_) => false,
        Value::Array(items) => items.iter().all(|i| !matches!(i, Value::Object(_) | Value::Array(_))),
        _ => true,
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
    let bad = |what: &str| format!("field '{name}': '{}' is not {what}", short(s));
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
        run_with(map, path, ct, body, Map::new()).await.map_err(|e| e.message)
    }

    async fn run_with(
        map: &str,
        path: &str,
        ct: &str,
        body: &Bytes,
        extra: Map<String, Value>,
    ) -> Result<(Reshaped, Value), Refused> {
        let m = RequestMap::parse(map).unwrap();
        let r = m.apply(path, ct, body, "openai/whisper-large-v3-turbo", extra).await.expect("an entry")?;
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
        assert_eq!(r.path, None, "the request's own path");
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
        assert_eq!(v["provider"]["require_parameters"], true);
        assert!(v["provider"].get("order").is_none(), "an override replaces the whole value: {v}");
        let body = Bytes::from_static(br#"{"provider":{"require_parameters":false,"order":["x"],"only":["y"]}}"#);
        let (_, v) = run(map, "/v1/chat/completions", "application/json", &body).await.unwrap();
        assert_eq!(v["provider"], serde_json::json!({"require_parameters": true}), "nothing of the caller's survives");
    }

    #[tokio::test]
    async fn the_shipped_pinning_cannot_be_got_around() {
        let map = include_str!("../../../deploy/request-maps/openrouter-pinned-hosts.json");
        let body = Bytes::from_static(
            br#"{"model":"q","messages":[],"provider":{"order":["evil/x"],"allow_fallbacks":true,"only":["evil"],"data_collection":"allow"},
                "models":["openai/o1-pro"],"plugins":[{"id":"web"}],"route":"fallback","preset":"p","reasoning":{"effort":"low"}}"#,
        );
        let (_, v) = run(map, "/v1/chat/completions", "application/json", &body).await.unwrap();
        assert_eq!(
            v["provider"],
            serde_json::json!({"order": ["akashml/fp8", "featherless/bf16"], "allow_fallbacks": false, "require_parameters": true})
        );
        for gone in ["models", "plugins", "route", "preset"] {
            assert!(v.get(gone).is_none(), "{gone} is stripped: {v}");
        }
        assert_eq!(v["reasoning"]["effort"], "low", "reasoning stays the caller's choice");
        assert_eq!(v["messages"], serde_json::json!([]));
    }

    #[tokio::test]
    async fn strip_removes_fields_inside_objects_too() {
        let map = r#"{"chat": {"strip": ["models", "provider.only", "a.b.c"]}}"#;
        let body = Bytes::from_static(br#"{"models":[1],"provider":{"only":["x"],"order":["y"]},"a":"flat"}"#);
        let (_, v) = run(map, "/v1/chat/completions", "application/json", &body).await.unwrap();
        assert_eq!(v["provider"], serde_json::json!({"order": ["y"]}));
        assert!(v.get("models").is_none());
        assert_eq!(v["a"], "flat", "a path through a non-object is left alone");
    }

    #[tokio::test]
    async fn the_workers_own_fields_survive_a_template() {
        let map = r#"{"chat": {"body": {"model": "$model", "messages": "$messages:json"}}}"#;
        let body =
            Bytes::from_static(br#"{"model":"q","messages":[{"role":"user","content":"hi"}],"lora":[{"id":9}]}"#);
        let extra = serde_json::json!({"lora": [{"id": 0, "scale": 1.0}]}).as_object().unwrap().clone();
        let (_, v) = run_with(map, "/v1/chat/completions", "application/json", &body, extra).await.unwrap();
        assert_eq!(v["lora"], serde_json::json!([{"id": 0, "scale": 1.0}]), "the worker's selection, not the caller's");
        let map = r#"{"chat": {"body": {"model": "$model", "messages": "$messages"}}}"#;
        let e = run(map, "/v1/chat/completions", "application/json", &body).await;
        assert!(e.unwrap_err().contains("messages"), "an object in a slot needs :json");
    }

    #[tokio::test]
    async fn big_requests_and_long_values_are_refused_briefly() {
        let map = r#"{"chat": {"max_bytes": 100, "body": {"t": "$t:number"}}}"#;
        let big = Bytes::from(format!(r#"{{"t":"{}"}}"#, "x".repeat(200)));
        let e = run_with(map, "/v1/chat/completions", "application/json", &big, Map::new()).await.unwrap_err();
        assert_eq!(e.status, 413);
        let map = r#"{"chat": {"body": {"t": "$t:number"}}}"#;
        let long = Bytes::from(format!(r#"{{"t":"{}"}}"#, r"\u0001".repeat(100_000)));
        let e = run(map, "/v1/chat/completions", "application/json", &long).await.unwrap_err();
        assert!(e.len() < 512, "the value is cut short in the message: {} bytes", e.len());
        assert!(e.ends_with("is not a number") && e.contains("..."), "{e}");
    }

    #[tokio::test]
    async fn json_fields_convert_and_paths_move() {
        let map = r#"{"embeddings": {"path": "/v1/embed", "body": {"m": "$model", "texts": "$input", "dim": "$dimensions:int", "cfg": "$cfg:json"}}}"#;
        let body = Bytes::from_static(br#"{"input":["a","b"],"dimensions":"1024","cfg":{"x":1}}"#);
        let (r, v) = run(map, "/v1/embeddings", "application/json", &body).await.unwrap();
        assert_eq!(r.path.as_deref(), Some("/v1/embed"));
        assert_eq!(
            v,
            serde_json::json!({"m": "openai/whisper-large-v3-turbo", "texts": ["a", "b"], "dim": 1024, "cfg": {"x": 1}})
        );
        let m = RequestMap::parse(map).unwrap();
        assert!(
            m.apply("/v1/chat/completions", "application/json", &body, "x", Map::new()).await.is_none(),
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
            (r#"{"transcriptions": {"strip": ["a"]}}"#, "body template"),
            (r#"{"chat": {"strip": "models"}}"#, "list"),
            (r#"{"chat": {"strip": ["a..b"]}}"#, "field names"),
            (r#"{"chat": {"strip": [1]}}"#, "field names"),
            (r#"{"chat": {"max_bytes": 0}}"#, "max_bytes"),
            (r#"{"chat": {"response": {"path": "/x"}}}"#, "requests only"),
            (r#"{"chat": {"response": []}}"#, "object"),
            (r#"{"chat": {"request": {}, "strip": ["a"]}}"#, "not both"),
            (r#"{"chat": {"override": {"a..b": 1}}}"#, "dotted path"),
            (r#"{"chat": {"response": {"defaults": {".x": 1}}}}"#, "dotted path"),
        ] {
            let e = RequestMap::parse(map).unwrap_err();
            assert!(e.contains(says), "{map}: {e}");
        }
    }

    async fn reply(map: &RequestMap, body: &str) -> Value {
        let b = map.reply("/v1/chat/completions", Bytes::from(body.to_string()), "m").await.unwrap();
        serde_json::from_slice(&b).unwrap()
    }

    #[tokio::test]
    async fn replies_get_the_same_steps_as_requests() {
        let m = RequestMap::parse(
            r#"{"chat": {"response": {
                "strip": ["system_fingerprint"],
                "defaults": {"provider": "CCR-AI"},
                "override": {"usage.cost": 0, "object": "chat.completion"}
            }}}"#,
        )
        .unwrap();
        let v = reply(&m, r#"{"usage":{"prompt_tokens":3},"system_fingerprint":"x","object":"z"}"#).await;
        assert_eq!(
            v,
            serde_json::json!({"usage": {"prompt_tokens": 3, "cost": 0}, "provider": "CCR-AI", "object": "chat.completion"})
        );
        let v = reply(&m, r#"{"provider":"AkashML"}"#).await;
        assert_eq!(v["provider"], "AkashML", "a default does not replace the engine's value");
        assert_eq!(v["usage"], serde_json::json!({"cost": 0}), "an override makes the object it needs");
        let b = m.reply("/v1/chat/completions", Bytes::from_static(b"plain text"), "m").await.unwrap();
        assert_eq!(b, Bytes::from_static(b"plain text"), "not JSON: as it was");
        assert!(!m.reshapes_replies("/v1/embeddings"));
        let small = RequestMap::parse(r#"{"chat": {"response": {"max_bytes": 5, "override": {"a": 1}}}}"#).unwrap();
        let e = small.reply("/v1/chat/completions", Bytes::from_static(b"{\"b\":22}"), "m").await.unwrap_err();
        assert_eq!(e.status, 502);
        let t = RequestMap::parse(r#"{"chat": {"response": {"body": {"text": "$choices"}}}}"#).unwrap();
        let e = t.reply("/v1/chat/completions", Bytes::from_static(br#"{"choices":[{"a":1}]}"#), "m").await;
        assert_eq!(e.unwrap_err().status, 502, "a reply that does not fit the template is the map's fault");
    }

    #[tokio::test]
    async fn a_dotted_override_keeps_the_rest_of_the_object() {
        let map = r#"{"chat": {"override": {"provider.order": ["a"]}}}"#;
        let body = Bytes::from_static(br#"{"provider":{"order":["x"],"sort":"price"}}"#);
        let (_, v) = run(map, "/v1/chat/completions", "application/json", &body).await.unwrap();
        assert_eq!(v["provider"], serde_json::json!({"order": ["a"], "sort": "price"}));
        let map = r#"{"chat": {"request": {"defaults": {"reasoning.effort": "medium"}}}}"#;
        let body = Bytes::from_static(br#"{"reasoning":{"enabled":true}}"#);
        let (_, v) = run(map, "/v1/chat/completions", "application/json", &body).await.unwrap();
        assert_eq!(v["reasoning"], serde_json::json!({"enabled": true, "effort": "medium"}));
    }

    #[tokio::test]
    async fn streams_ask_for_usage_when_the_reply_section_sets_it() {
        let m = RequestMap::parse(r#"{"chat": {"response": {"override": {"usage.cost": 0}}}}"#).unwrap();
        assert!(m.covers("/v1/chat/completions"));
        let plain = Bytes::from_static(br#"{"model":"q","messages":[]}"#);
        assert!(m.apply("/v1/chat/completions", "application/json", &plain, "m", Map::new()).await.is_none());
        let streamed = Bytes::from_static(br#"{"model":"q","stream":true,"stream_options":{"x":1}}"#);
        let r = m.apply("/v1/chat/completions", "application/json", &streamed, "m", Map::new()).await.unwrap().unwrap();
        let v: Value = serde_json::from_slice(&r.body).unwrap();
        assert_eq!(v["stream_options"], serde_json::json!({"x": 1, "include_usage": true}));
        assert_eq!(v["model"], "m");
        let p = RequestMap::parse(r#"{"chat": {"response": {"override": {"provider": "CCR-AI"}}}}"#).unwrap();
        assert!(!p.covers("/v1/chat/completions"), "no usage to ask for");
    }

    #[test]
    fn stream_events_are_reshaped_across_chunks() {
        let m =
            RequestMap::parse(r#"{"chat": {"response": {"override": {"usage.cost": 0, "provider": "P"}}}}"#).unwrap();
        let mut ev = m.events("/v1/chat/completions", "m").unwrap();
        let stream = "data: {\"a\":1,\"usage\":null}\n\ndata: {\"error\":{\"message\":\"x\"}}\n\n: ping\n\ndata: {\"usage\":{\"total_tokens\":5}}\r\n\r\ndata: [DONE]\n\n";
        let mut out = Vec::new();
        for chunk in stream.as_bytes().chunks(7) {
            out.extend_from_slice(&ev.push(chunk));
        }
        out.extend_from_slice(&ev.finish());
        let out = String::from_utf8(out).unwrap();
        assert_eq!(
            out,
            "data: {\"a\":1,\"provider\":\"P\",\"usage\":null}\n\ndata: {\"error\":{\"message\":\"x\"}}\n\n: ping\n\ndata: {\"provider\":\"P\",\"usage\":{\"cost\":0,\"total_tokens\":5}}\r\n\r\ndata: [DONE]\n\n"
        );
    }

    fn spec_map(line: &str) -> Option<RequestMap> {
        RequestMap::for_spec(&crate::spec::parse(line).unwrap()).unwrap()
    }

    #[tokio::test]
    async fn map_keys_on_the_model_line_build_or_add_to_a_map() {
        assert!(spec_map("m=x,engine=external,url=http://h,slots=1").is_none());
        let m = spec_map(
            "m=x,map.response.override.usage.cost=0,map.response.override.provider=CCR-AI,\
             map.chat.request.override.reasoning.effort=low",
        )
        .unwrap();
        let v = reply(&m, r#"{"usage":{"prompt_tokens":1}}"#).await;
        assert_eq!(v, serde_json::json!({"usage": {"prompt_tokens": 1, "cost": 0}, "provider": "CCR-AI"}));
        assert!(m.reshapes_replies("/v1/embeddings"), "every endpoint");
        let body = Bytes::from_static(br#"{"reasoning":{"effort":"high"}}"#);
        let r = m.apply("/v1/completions", "application/json", &body, "m", Map::new()).await;
        assert!(r.is_none(), "the request override was for chat only");
        let (ct, body) = form(&[("model", None, b"stt")]);
        assert!(
            m.apply("/v1/audio/transcriptions", &ct, &body, "m", Map::new()).await.is_none(),
            "a form request has nothing to set a field in"
        );
        let body = Bytes::from_static(br#"{"reasoning":{"effort":"high","max_tokens":9}}"#);
        let r = m.apply("/v1/chat/completions", "application/json", &body, "m", Map::new()).await.unwrap().unwrap();
        let v: Value = serde_json::from_slice(&r.body).unwrap();
        assert_eq!(v["reasoning"], serde_json::json!({"effort": "low", "max_tokens": 9}));

        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("m.json");
        std::fs::write(
            &file,
            r#"{"chat": {"response": {"override": {"provider": "file", "x": 1}, "defaults": {"d": "file"}, "strip": ["s"]}}}"#,
        )
        .unwrap();
        let m = spec_map(&format!(
            "m=x,request-map={},map.chat.response.override.provider=line,map.chat.response.defaults.d=line,\
             map.chat.response.strip=t+u",
            file.display()
        ))
        .unwrap();
        let v = reply(&m, r#"{"s":1,"t":1,"u":1,"k":1}"#).await;
        assert_eq!(
            v,
            serde_json::json!({"provider": "line", "x": 1, "d": "line", "k": 1}),
            "the line adds to the file and wins"
        );
        let m = spec_map("m=x,map.embeddings.request.path=/v1/embed,map.embeddings.request.max_bytes=9").unwrap();
        let big = Bytes::from_static(br#"{"input":"0123456789"}"#);
        assert_eq!(
            m.apply("/v1/embeddings", "application/json", &big, "m", Map::new()).await.unwrap().unwrap_err().status,
            413
        );
        for (line, says) in [
            ("map.response.override.a..b=1", "dotted path"),
            ("map.chat.override.a=1", "expected map."),
            ("map.speech.request.strip=a", "expected map."),
            ("map.chat.response.path=/x", "requests only"),
            ("map.request.path=/x", "needs an endpoint"),
            ("map.chat.request.body={}", "request-map file"),
            ("map.chat.request.override=1", "needs a field"),
            ("map.chat.request.strip.x=a", "no field"),
            ("map.chat.request.bdy=1", "not known"),
            ("map.chat.request.max_bytes=big", "max_bytes"),
            ("map.transcriptions.request.override.a=1", "body template"),
        ] {
            let e = RequestMap::for_spec(&crate::spec::parse(&format!("m=x,{line}")).unwrap()).unwrap_err();
            assert!(e.contains(says) && e.contains(line.split('=').next().unwrap()), "{line}: {e}");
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
