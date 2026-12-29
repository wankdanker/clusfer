//! `--model` specs: `name[=source][,key=value...]`.
//!
//! `qwen=Qwen/Qwen4-35B-A3B-FP8,slots=48` serves the Hugging Face repo as
//! `qwen`; `tiny,engine=external,url=http://127.0.0.1:8080,slots=4` serves a
//! server someone else runs. A value with commas goes in double quotes:
//! `args="--max-num-seqs 64 --enforce-eager"`. A GPU list may use bare commas: `gpus=0,1`.
//! `lora=name=source` (repeatable) serves a LoRA adapter of the model as its own public
//! model name. `endpoints=systemone` (several joined by `+`) says what the model answers
//! instead of probing for it, for a server that rejects the probe requests.
//! `alias=name` (repeatable, or several joined by `+`) serves the model under more names, so
//! some workers can be addressed apart from the rest: `qwen=...,alias=ccr.qwen`.
//! `engine=remote` forwards to an OpenAI-compatible API elsewhere (OpenRouter, Vertex AI,
//! LiteLLM): its source is the model's name there, and `header=Name=value` (repeatable) adds
//! request headers. Secrets never go in a spec: `key-env=VAR` and `key-file=PATH` name where
//! the key is, and `auth=google` uses Google's application default credentials.

use std::collections::BTreeMap;

/// Keys a spec may carry.
pub const KEYS: &[&str] = &[
    "engine",
    "url",
    "health",
    "slots",
    "gpus",
    "tp",
    "replicas",
    "mem",
    "max-len",
    "args",
    "lora",
    "alias",
    "endpoints",
    "threads",
    "header",
    "key-env",
    "key-file",
    "auth",
    "allow-env",
    "tier",
    "overflow-after",
    "request-map",
];

/// A LoRA adapter served on top of a model, under its own public name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lora {
    pub name: String,
    /// vLLM: a Hugging Face repo or a directory. llama.cpp: a GGUF adapter, as a path, a URL,
    /// or `org/repo/file.gguf` on Hugging Face.
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSpec {
    /// Public model name (the queue it serves).
    pub name: String,
    /// What to load: a Hugging Face repo (`org/name`, `org/name:quant` for GGUF) or a local path.
    pub source: Option<String>,
    pub options: BTreeMap<String, String>,
    pub loras: Vec<Lora>,
    /// More public names for the model itself (not its adapters).
    pub aliases: Vec<String>,
    /// `engine=remote`: request headers, `(name, value template)`.
    pub headers: Vec<(String, String)>,
}

impl ModelSpec {
    pub fn get(&self, key: &str) -> Option<&str> {
        self.options.get(key).map(String::as_str)
    }

    /// The endpoints the spec declares (`endpoints=chat+embeddings`), if any.
    pub fn endpoints(&self) -> Result<Option<std::collections::BTreeSet<String>>, String> {
        let Some(v) = self.get("endpoints") else { return Ok(None) };
        let known: Vec<&str> = clusfer_proto::registry::ENDPOINTS.iter().map(|(n, _)| *n).collect();
        v.split(['+', ','])
            .map(str::trim)
            .filter(|e| !e.is_empty())
            .map(|e| {
                if known.contains(&e) {
                    Ok(e.to_string())
                } else {
                    Err(format!("model '{}': endpoint '{e}' is not one of {}", self.name, known.join(", ")))
                }
            })
            .collect::<Result<std::collections::BTreeSet<_>, _>>()
            .and_then(|set| {
                if set.is_empty() { Err(format!("model '{}': endpoints= is empty", self.name)) } else { Ok(Some(set)) }
            })
    }

    /// A positive integer option.
    pub fn count(&self, key: &str) -> Result<Option<usize>, String> {
        self.get(key)
            .map(|v| match v.parse::<usize>() {
                Ok(n) if n > 0 => Ok(n),
                _ => Err(format!("model '{}': {key} must be a positive integer, not '{v}'", self.name)),
            })
            .transpose()
    }
}

/// Parse one spec.
pub fn parse(spec: &str) -> Result<ModelSpec, String> {
    let parts = split(spec)?;
    let mut parts = parts.into_iter();
    let head = parts.next().unwrap_or_default();
    let (name, source) = match head.split_once('=') {
        Some((n, s)) => (n.trim().to_string(), Some(s.trim().to_string()).filter(|s| !s.is_empty())),
        None => (head.trim().to_string(), None),
    };
    clusfer_proto::validate_model(&name).map_err(|e| format!("--model '{spec}': {e}"))?;
    let mut options: BTreeMap<String, String> = BTreeMap::new();
    let mut loras: Vec<Lora> = Vec::new();
    let mut aliases: Vec<String> = Vec::new();
    let mut headers: Vec<(String, String)> = Vec::new();
    let mut last = String::new();
    for part in parts {
        // `gpus=0,1`: a bare number after gpus= continues its list.
        if last == "gpus" && !part.is_empty() && part.trim().chars().all(|c| c.is_ascii_digit()) {
            let list = options.get_mut("gpus").expect("gpus set");
            list.push(',');
            list.push_str(part.trim());
            continue;
        }
        let (k, v) =
            part.split_once('=').ok_or_else(|| format!("--model '{spec}': expected key=value, got '{part}'"))?;
        let k = k.trim();
        // `request.<field>=` and `response.<field>=`: request-map overrides on the model line.
        let shorthand = k.split_once('.').is_some_and(|(s, f)| (s == "request" || s == "response") && !f.is_empty());
        if !KEYS.contains(&k) && !shorthand {
            return Err(format!(
                "--model '{spec}': unknown key '{k}' (known: {}, request.<field>, response.<field>)",
                KEYS.join(", ")
            ));
        }
        if k == "lora" {
            let (n, src) = v
                .split_once('=')
                .map(|(n, s)| (n.trim(), s.trim()))
                .filter(|(_, s)| !s.is_empty())
                .ok_or_else(|| format!("--model '{spec}': lora= takes name=source, got '{v}'"))?;
            clusfer_proto::validate_model(n).map_err(|e| format!("--model '{spec}': lora {e}"))?;
            if n == name || loras.iter().any(|l| l.name == n) || aliases.iter().any(|a| a == n) {
                return Err(format!("--model '{spec}': the name '{n}' is used twice"));
            }
            loras.push(Lora { name: n.to_string(), source: src.to_string() });
            last = k.to_string();
            continue;
        }
        if k == "header" {
            let (n, val) = v
                .split_once('=')
                .map(|(n, v)| (n.trim(), v.trim()))
                .filter(|(n, _)| !n.is_empty())
                .ok_or_else(|| format!("--model '{spec}': header= takes Name=value, got '{v}'"))?;
            if !n.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
                return Err(format!("--model '{spec}': '{n}' is not a header name"));
            }
            if n.eq_ignore_ascii_case("authorization") {
                return Err(format!(
                    "--model '{spec}': the key goes in key-env= or key-file=, not in a header= on the command line"
                ));
            }
            headers.push((n.to_string(), val.to_string()));
            last = k.to_string();
            continue;
        }
        if k == "alias" {
            for a in v.split('+').map(str::trim) {
                clusfer_proto::validate_model(a).map_err(|e| format!("--model '{spec}': alias {e}"))?;
                if a == name || aliases.iter().any(|x| x == a) || loras.iter().any(|l| l.name == a) {
                    return Err(format!("--model '{spec}': the name '{a}' is used twice"));
                }
                aliases.push(a.to_string());
            }
            last = k.to_string();
            continue;
        }
        if options.insert(k.to_string(), v.trim().to_string()).is_some() {
            return Err(format!("--model '{spec}': '{k}' given twice"));
        }
        last = k.to_string();
    }
    Ok(ModelSpec { name, source, options, loras, aliases, headers })
}

/// Split on commas outside double quotes, removing the quotes.
fn split(s: &str) -> Result<Vec<String>, String> {
    let mut out = vec![String::new()];
    let mut quoted = false;
    for c in s.chars() {
        match c {
            '"' => quoted = !quoted,
            ',' if !quoted => out.push(String::new()),
            c => out.last_mut().expect("non-empty").push(c),
        }
    }
    if quoted {
        return Err(format!("--model '{s}': unclosed quote"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declared_endpoints() {
        let s = parse("jev,engine=external,url=http://127.0.0.1:8091,slots=2,endpoints=systemone").unwrap();
        assert_eq!(s.endpoints().unwrap().unwrap().into_iter().collect::<Vec<_>>(), ["systemone"]);
        let s = parse("e,engine=external,url=http://h:1,slots=1,endpoints=embeddings+rerank").unwrap();
        assert_eq!(s.endpoints().unwrap().unwrap().len(), 2);
        assert!(parse("x,endpoints=talk").unwrap().endpoints().unwrap_err().contains("not one of"));
        assert_eq!(parse("x").unwrap().endpoints().unwrap(), None);
    }

    #[test]
    fn remote_headers() {
        let s =
            parse("q=qwen/qwen3,engine=remote,url=https://x/v1,header=X-Title=VidX,header=HTTP-Referer=https://vidx")
                .unwrap();
        assert_eq!(s.headers, [("X-Title".into(), "VidX".into()), ("HTTP-Referer".into(), "https://vidx".into())]);
        assert!(parse("q,header=Authorization=Bearer x").unwrap_err().contains("key-env"));
        assert!(parse("q,header=bad name=x").is_err());
        assert!(parse("q,header==x").is_err());
    }

    #[test]
    fn request_map_overrides_on_the_model_line() {
        let s =
            parse(r#"q=x,response.usage.cost=0,response.provider="CCR-AI,box",request.reasoning.effort=low"#).unwrap();
        assert_eq!(s.get("response.provider"), Some("CCR-AI,box"));
        assert_eq!(s.get("request.reasoning.effort"), Some("low"));
        assert!(parse("q,responses.x=1").unwrap_err().contains("unknown key"));
        assert!(parse("q,response.=1").unwrap_err().contains("unknown key"));
    }

    #[test]
    fn aliases() {
        let s = parse("qwen=org/q-GGUF:Q8_0,alias=ccr.qwen,alias=a+b,slots=2").unwrap();
        assert_eq!(s.aliases, ["ccr.qwen", "a", "b"]);
        assert!(parse("qwen=x,alias=qwen").is_err());
        assert!(parse("qwen=x,alias=a,alias=a").is_err());
        assert!(parse("qwen=x,alias=a,lora=a=y").is_err());
        assert!(parse("qwen=x,lora=a=y,alias=a").is_err());
        assert!(parse("qwen=x,alias=a b").is_err());
    }

    #[test]
    fn loras() {
        let s =
            parse("base=org/base-GGUF:Q4_K_M,lora=sql=org/sql-lora/f16.gguf,lora=chat=./chat.gguf,slots=4").unwrap();
        assert_eq!(
            s.loras,
            vec![
                Lora { name: "sql".into(), source: "org/sql-lora/f16.gguf".into() },
                Lora { name: "chat".into(), source: "./chat.gguf".into() },
            ]
        );
        assert_eq!(s.get("slots"), Some("4"));
        assert!(parse("base=x,lora=sql").is_err());
        assert!(parse("base=x,lora=base=y").is_err());
        assert!(parse("base=x,lora=a=y,lora=a=z").is_err());
        assert!(parse("base=x,lora=a b=y").is_err());
    }

    #[test]
    fn name_and_source() {
        let s = parse("qwen=Qwen/Qwen4-35B-A3B-FP8,slots=48").unwrap();
        assert_eq!(s.name, "qwen");
        assert_eq!(s.source.as_deref(), Some("Qwen/Qwen4-35B-A3B-FP8"));
        assert_eq!(s.count("slots").unwrap(), Some(48));
        let s = parse("tiny=Qwen/Qwen3-0.6B-GGUF:Q8_0").unwrap();
        assert_eq!(s.source.as_deref(), Some("Qwen/Qwen3-0.6B-GGUF:Q8_0"));
    }

    #[test]
    fn external_without_source() {
        let s = parse("tiny,engine=external,url=http://127.0.0.1:8080,slots=4").unwrap();
        assert_eq!(s.source, None);
        assert_eq!(s.get("engine"), Some("external"));
        assert_eq!(s.get("url"), Some("http://127.0.0.1:8080"));
    }

    #[test]
    fn quoted_values() {
        let s = parse(r#"q=r,args="--a 1,--b 2",mem=0.5"#).unwrap();
        assert_eq!(s.get("args"), Some("--a 1,--b 2"));
        assert_eq!(s.get("mem"), Some("0.5"));
    }

    #[test]
    fn gpu_lists_take_commas() {
        let s = parse("q=a/b,gpus=0,1,3,tp=1").unwrap();
        assert_eq!(s.get("gpus"), Some("0,1,3"));
        assert_eq!(s.get("tp"), Some("1"));
        assert!(parse("q=a/b,slots=2,3").is_err());
    }

    #[test]
    fn a_name_may_be_a_slug() {
        let s = parse("qwen/qwen3-8b,engine=remote,url=https://openrouter.ai/api/v1,key-env=K").unwrap();
        assert_eq!(s.name, "qwen/qwen3-8b");
        assert_eq!(s.source, None);
        assert!(parse("/qwen=x").is_err());
    }

    #[test]
    fn errors() {
        assert!(parse("bad name=x").is_err());
        assert!(parse("q=r,colour=blue").is_err());
        assert!(parse("q=r,slots").is_err());
        assert!(parse("q=r,slots=1,slots=2").is_err());
        assert!(parse(r#"q=r,args="open"#).is_err());
        assert!(parse("q=r,slots=0").unwrap().count("slots").is_err());
    }
}
