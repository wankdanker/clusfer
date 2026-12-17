//! `engine=remote`: an OpenAI-compatible API run by someone else (OpenRouter, Vertex AI,
//! LiteLLM), reached over HTTPS. Nothing is installed or started; the worker forwards each
//! job to `url` with the model's name there, the credentials and any extra headers.
//!
//! Secrets never appear in a spec, a log or the registry: `key-env=VAR` reads the key from
//! an environment variable at start, `key-file=PATH` from a file (read again when it
//! changes, so a mounted secret can be rotated), and `auth=google` gets Google access tokens
//! ([`crate::google`]). `url` and `header=` values may name environment variables as
//! `${NAME}`, for settings such as a project id, but only variables named `CLUSFER_VAR_*`
//! or listed in `allow-env=`: a spec cannot copy any other variable to a remote host.

use crate::executor::{ExecError, Executor, HttpEngine, Response};
use crate::google::TokenSource;
use crate::spec::ModelSpec;
use clusfer_proto::Job;
use futures::future::BoxFuture;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};
use tokio::sync::watch;

/// Requests in flight at once when `slots=` is not given.
pub const DEFAULT_SLOTS: usize = 16;
/// How long a remote that refused the credentials is left alone before it is tried again.
pub const AUTH_PAUSE: Duration = Duration::from_secs(60);
/// The prefix of the environment variables `${...}` may always name.
pub const VAR_PREFIX: &str = "CLUSFER_VAR_";

/// Fill in `${NAME}` from the environment. Only `CLUSFER_VAR_*` and the names in `allow`
/// may be used, and each must be set.
pub fn expand(template: &str, allow: &[String]) -> Result<String, String> {
    let mut out = String::new();
    let mut rest = template;
    while let Some(i) = rest.find("${") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 2..];
        let end = after.find('}').ok_or_else(|| format!("'{template}': '${{' without its '}}'"))?;
        let name = &after[..end];
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return Err(format!("'{template}': '{name}' is not a variable name"));
        }
        if !name.starts_with(VAR_PREFIX) && !allow.iter().any(|a| a == name) {
            return Err(format!(
                "'{template}': ${{{name}}} is not allowed; name it {VAR_PREFIX}..., or list it in allow-env="
            ));
        }
        let value = std::env::var(name).map_err(|_| format!("'{template}': ${{{name}}} is not set"))?;
        out.push_str(&value);
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// What the registry and logs may show of a URL: its scheme, host and port.
pub fn origin(url: &str) -> String {
    let (scheme, rest) = url.split_once("://").unwrap_or(("https", url));
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    // Drop any user:password@.
    let host = host.rsplit('@').next().unwrap_or(host);
    format!("{scheme}://{host}")
}

/// A remote's settings from its spec, with templates filled in and credentials loaded.
pub struct Setup {
    /// The API root, version included (`https://openrouter.ai/api/v1`).
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub credential: Arc<Credential>,
    /// The model's name at the remote: the spec's source, else its name.
    pub upstream: String,
}

impl Setup {
    pub fn from_spec(spec: &ModelSpec) -> Result<Setup, String> {
        let name = &spec.name;
        let allow: Vec<String> = spec
            .get("allow-env")
            .map(|a| a.split(['+', ':']).map(str::trim).filter(|v| !v.is_empty()).map(str::to_string).collect())
            .unwrap_or_default();
        let url = spec.get("url").ok_or_else(|| format!("model '{name}': engine=remote needs url="))?;
        let url =
            expand(url, &allow).map_err(|e| format!("model '{name}': url {e}"))?.trim_end_matches('/').to_string();
        if !(url.starts_with("https://") || url.starts_with("http://")) {
            return Err(format!("model '{name}': url must start with https:// (or http://), not '{}'", origin(&url)));
        }
        let mut headers = Vec::new();
        for (h, v) in &spec.headers {
            headers.push((h.clone(), expand(v, &allow).map_err(|e| format!("model '{name}': header {h}: {e}"))?));
        }
        let credential = Arc::new(Credential::from_spec(spec)?);
        let host = origin(&url);
        if url.starts_with("http://") && !matches!(credential.as_ref(), Credential::None) && !is_loopback(&host) {
            tracing::warn!(model = %name, remote = %host, "credentials go to this remote over plain http: anyone on the path can read them");
        }
        let upstream = spec.source.clone().unwrap_or_else(|| name.clone());
        tracing::info!(model = %name, upstream = %upstream, remote = %host, auth = %credential.describe(), "remote API");
        Ok(Setup { url, headers, credential, upstream })
    }
}

fn is_loopback(origin: &str) -> bool {
    let host = origin.split_once("://").map_or(origin, |(_, h)| h);
    let host = host
        .strip_prefix('[')
        .map_or_else(|| host.rsplit_once(':').map_or(host, |(h, _)| h), |h| h.split(']').next().unwrap_or(h));
    host == "localhost" || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// The `Authorization` header for each request.
pub enum Credential {
    None,
    /// A key read once at start (`key-env=`).
    Key(String),
    /// A key in a file (`key-file=`), read again when the file changes.
    File {
        path: PathBuf,
        cached: std::sync::Mutex<Option<(SystemTime, String)>>,
    },
    /// Google access tokens (`auth=google`).
    Google(TokenSource),
}

impl std::fmt::Debug for Credential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never the key.
        f.write_str(&self.describe())
    }
}

impl Credential {
    /// From a spec's `key-env=`, `key-file=` and `auth=`.
    pub fn from_spec(spec: &ModelSpec) -> Result<Credential, String> {
        let name = &spec.name;
        let given = [spec.get("key-env"), spec.get("key-file"), spec.get("auth").filter(|a| *a != "none")];
        if given.iter().flatten().count() > 1 {
            return Err(format!("model '{name}': give one of key-env=, key-file= and auth=google"));
        }
        if let Some(var) = spec.get("key-env") {
            let key = std::env::var(var).map_err(|_| format!("model '{name}': key-env={var}, but {var} is not set"))?;
            let key = key.trim().to_string();
            if key.is_empty() {
                return Err(format!("model '{name}': {var} is empty"));
            }
            return Ok(Credential::Key(key));
        }
        if let Some(path) = spec.get("key-file") {
            let c = Credential::File { path: PathBuf::from(path), cached: Default::default() };
            c.file_key().map_err(|e| format!("model '{name}': {e}"))?;
            return Ok(c);
        }
        match spec.get("auth") {
            None | Some("none") => Ok(Credential::None),
            Some("google") => Ok(Credential::Google(TokenSource::from_env()?)),
            Some(other) => Err(format!("model '{name}': auth={other} is not known (google, none)")),
        }
    }

    pub fn describe(&self) -> String {
        match self {
            Credential::None => "no credentials".into(),
            Credential::Key(_) => "a key from the environment".into(),
            Credential::File { path, .. } => format!("a key from {}", path.display()),
            Credential::Google(t) => format!("Google: {}", t.describe()),
        }
    }

    fn file_key(&self) -> Result<String, String> {
        let Credential::File { path, cached } = self else { return Err("not a key file".into()) };
        let modified =
            std::fs::metadata(path).and_then(|m| m.modified()).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut cached = cached.lock().expect("key file");
        if let Some((at, key)) = cached.as_ref()
            && *at == modified
        {
            return Ok(key.clone());
        }
        let key = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?.trim().to_string();
        if key.is_empty() {
            return Err(format!("{} is empty", path.display()));
        }
        *cached = Some((modified, key.clone()));
        Ok(key)
    }

    /// The header value, or `None` to send none.
    pub async fn header(&self) -> Result<Option<String>, String> {
        Ok(match self {
            Credential::None => None,
            Credential::Key(k) => Some(format!("Bearer {k}")),
            Credential::File { .. } => Some(format!("Bearer {}", self.file_key()?)),
            Credential::Google(t) => Some(format!("Bearer {}", t.token().await?)),
        })
    }
}

/// Health of a remote, as the pull loop and the registry follow it: it turns unhealthy when
/// the remote refuses the credentials, and healthy again after [`AUTH_PAUSE`] to try again.
#[derive(Clone)]
pub struct Health {
    tx: Arc<watch::Sender<bool>>,
    resting: Arc<AtomicBool>,
    pause: Duration,
}

impl Health {
    pub fn new(pause: Duration) -> Self {
        let (tx, _) = watch::channel(true);
        Health { tx: Arc::new(tx), resting: Arc::default(), pause }
    }

    pub fn subscribe(&self) -> watch::Receiver<bool> {
        self.tx.subscribe()
    }

    /// The remote refused the credentials: stop taking jobs for a while.
    pub fn refused(&self, why: &str) {
        if self.resting.swap(true, Ordering::SeqCst) {
            return;
        }
        tracing::error!(error = %why, pause_s = self.pause.as_secs(), "the remote refused the credentials; not taking jobs for a while");
        self.tx.send_replace(false);
        let me = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(me.pause).await;
            me.resting.store(false, Ordering::SeqCst);
            me.tx.send_replace(true);
        });
    }
}

/// Forwards jobs to a remote OpenAI-compatible API.
pub struct RemoteEngine {
    http: HttpEngine,
    credential: Arc<Credential>,
    health: Health,
}

impl RemoteEngine {
    pub fn new(http: HttpEngine, credential: Arc<Credential>, health: Health) -> Self {
        RemoteEngine { http, credential, health }
    }
}

impl Executor for RemoteEngine {
    fn run<'a>(&'a self, job: &'a Job) -> BoxFuture<'a, Result<Response, ExecError>> {
        Box::pin(async move {
            let auth = self.credential.header().await.map_err(|e| {
                // Not the remote's fault: the next attempt may go elsewhere.
                ExecError::Retryable(format!("credentials: {e}"))
            })?;
            let started = Instant::now();
            let resp = self.http.run_with(job, auth.as_deref()).await?;
            match resp.status {
                401 | 403 => {
                    let why = format!("HTTP {} after {} ms", resp.status, started.elapsed().as_millis());
                    self.health.refused(&why);
                    Err(ExecError::Retryable(format!("the remote refused the credentials ({why})")))
                }
                // Its rate limit: let another worker (or this one, after the retry delay) try.
                429 => Err(ExecError::Retryable("the remote's rate limit (HTTP 429)".into())),
                _ => Ok(resp),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::parse;

    #[test]
    fn templates_fill_in_only_allowed_variables() {
        // SAFETY: test-only variables with unique names, set before any thread reads them.
        unsafe {
            std::env::set_var("CLUSFER_VAR_T1_PROJECT", "proj-1");
            std::env::set_var("T1_REGION", "us-east5");
            std::env::set_var("T1_SECRET", "hunter2");
        }
        let allow = vec!["T1_REGION".to_string()];
        assert_eq!(
            expand("https://${T1_REGION}-x.example/p/${CLUSFER_VAR_T1_PROJECT}/v1", &allow).unwrap(),
            "https://us-east5-x.example/p/proj-1/v1"
        );
        assert_eq!(expand("no variables", &[]).unwrap(), "no variables");
        let e = expand("https://x/${T1_SECRET}", &allow).unwrap_err();
        assert!(e.contains("not allowed") && !e.contains("hunter2"), "{e}");
        assert!(expand("${CLUSFER_VAR_T1_UNSET}", &[]).unwrap_err().contains("not set"));
        assert!(expand("${T1_REGION", &allow).is_err());
        assert!(expand("${A-B}", &allow).is_err());
    }

    #[test]
    fn the_registry_sees_only_the_origin() {
        assert_eq!(origin("https://openrouter.ai/api/v1"), "https://openrouter.ai");
        assert_eq!(
            origin("https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi"),
            "https://aiplatform.googleapis.com"
        );
        assert_eq!(origin("http://user:pw@litellm:4000/v1?x=1"), "http://litellm:4000");
    }

    #[test]
    fn loopback_hosts() {
        assert!(is_loopback("http://127.0.0.1:4000"));
        assert!(is_loopback("http://localhost:4000"));
        assert!(is_loopback("http://[::1]:4000"));
        assert!(!is_loopback("http://litellm:4000"));
        assert!(!is_loopback("http://10.0.0.5"));
    }

    #[tokio::test]
    async fn credentials_come_from_the_environment_or_a_file() {
        unsafe { std::env::set_var("T2_KEY", " sk-test \n") };
        let c = Credential::from_spec(&parse("m,engine=remote,url=https://x,key-env=T2_KEY").unwrap()).unwrap();
        assert_eq!(c.header().await.unwrap().as_deref(), Some("Bearer sk-test"));
        assert!(!format!("{c:?}").contains("sk-test"), "the key never shows in debug output");
        let e = Credential::from_spec(&parse("m,engine=remote,url=https://x,key-env=T2_UNSET").unwrap()).unwrap_err();
        assert!(e.contains("T2_UNSET is not set"), "{e}");

        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("key");
        std::fs::write(&f, "k1\n").unwrap();
        let spec = parse(&format!("m,engine=remote,url=https://x,key-file={}", f.display())).unwrap();
        let c = Credential::from_spec(&spec).unwrap();
        assert_eq!(c.header().await.unwrap().as_deref(), Some("Bearer k1"));
        // A rotated secret is picked up without a restart.
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(&f, "k2-longer").unwrap();
        assert_eq!(c.header().await.unwrap().as_deref(), Some("Bearer k2-longer"));

        assert!(Credential::from_spec(&parse("m,key-env=T2_KEY,auth=google").unwrap()).is_err());
        assert!(Credential::from_spec(&parse("m,auth=aws").unwrap()).is_err());
        assert!(matches!(Credential::from_spec(&parse("m,engine=remote").unwrap()).unwrap(), Credential::None));
    }

    #[tokio::test]
    async fn a_refusal_rests_the_remote_then_lets_it_try_again() {
        let h = Health::new(Duration::from_millis(200));
        let mut rx = h.subscribe();
        assert!(*rx.borrow_and_update());
        h.refused("HTTP 401");
        h.refused("HTTP 401");
        assert!(!*rx.borrow_and_update());
        tokio::time::timeout(Duration::from_secs(2), rx.wait_for(|ok| *ok)).await.unwrap().unwrap();
    }
}
