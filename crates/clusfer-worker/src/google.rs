//! Google access tokens, from application default credentials: what `auth=google` sends to
//! Vertex AI. Tokens last about an hour; each is reused until five minutes before it expires.
//!
//! Where the credentials come from, in Google's order:
//! 1. the file `GOOGLE_APPLICATION_CREDENTIALS` names: a service account key (a JWT signed
//!    with its key is traded for a token) or a user's credentials (`gcloud auth
//!    application-default login`, traded with their refresh token);
//! 2. that user file in its usual place (`~/.config/gcloud/application_default_credentials.json`);
//! 3. the metadata server of the GCE VM, GKE pod (workload identity) or Cloud Run service it
//!    runs on, which needs no key at all.

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use ring::signature::RsaKeyPair;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// What the tokens may be used for.
pub const SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";
const TOKEN_URI: &str = "https://oauth2.googleapis.com/token";
/// A token is replaced this long before it expires.
const EARLY: Duration = Duration::from_secs(300);

enum Source {
    ServiceAccount { email: String, key: Arc<RsaKeyPair>, token_uri: String },
    User { client_id: String, client_secret: String, refresh_token: String, token_uri: String },
    Metadata { url: String },
}

/// Hands out access tokens, fetching a new one when the last is about to expire.
pub struct TokenSource {
    source: Source,
    client: reqwest::Client,
    cached: tokio::sync::Mutex<Option<(String, Instant)>>,
}

impl std::fmt::Debug for TokenSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.describe())
    }
}

impl TokenSource {
    /// Application default credentials, found as the module documentation says.
    pub fn from_env() -> Result<Self, String> {
        if let Some(path) = std::env::var_os("GOOGLE_APPLICATION_CREDENTIALS").filter(|p| !p.is_empty()) {
            return Self::from_file(Path::new(&path));
        }
        let config = std::env::var_os("CLOUDSDK_CONFIG")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config").join("gcloud")));
        if let Some(file) = config.map(|c| c.join("application_default_credentials.json"))
            && file.is_file()
        {
            return Self::from_file(&file);
        }
        let host = std::env::var("GCE_METADATA_HOST").unwrap_or_else(|_| "metadata.google.internal".into());
        Ok(Self::metadata(&format!("http://{host}/computeMetadata/v1/instance/service-accounts/default/token")))
    }

    /// The token URL of a GCE, GKE or Cloud Run metadata server.
    pub fn metadata(url: &str) -> Self {
        Self::new(Source::Metadata { url: url.to_string() })
    }

    /// A service account key or user credentials file.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let v: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: not a credentials file: {e}", path.display()))?;
        let field = |k: &str| {
            v[k].as_str()
                .map(str::to_string)
                .ok_or_else(|| format!("{}: no '{k}' in the credentials file", path.display()))
        };
        let token_uri = v["token_uri"].as_str().unwrap_or(TOKEN_URI).to_string();
        let source = match v["type"].as_str() {
            Some("service_account") => {
                let key = parse_key(&field("private_key")?).map_err(|e| format!("{}: {e}", path.display()))?;
                Source::ServiceAccount { email: field("client_email")?, key: Arc::new(key), token_uri }
            }
            Some("authorized_user") => Source::User {
                client_id: field("client_id")?,
                client_secret: field("client_secret")?,
                refresh_token: field("refresh_token")?,
                token_uri,
            },
            other => {
                return Err(format!(
                    "{}: credentials of type {other:?} are not supported (use a service account key, \
                     gcloud's application default credentials, or the metadata server)",
                    path.display()
                ));
            }
        };
        Ok(Self::new(source))
    }

    fn new(source: Source) -> Self {
        let client = reqwest::Client::builder().timeout(Duration::from_secs(20)).build().expect("HTTP client");
        TokenSource { source, client, cached: tokio::sync::Mutex::new(None) }
    }

    /// Where its tokens come from, for logs (no secrets).
    pub fn describe(&self) -> String {
        match &self.source {
            Source::ServiceAccount { email, .. } => format!("service account {email}"),
            Source::User { .. } => "user credentials (gcloud application-default login)".into(),
            Source::Metadata { url } => format!("metadata server ({url})"),
        }
    }

    /// A valid access token.
    pub async fn token(&self) -> Result<String, String> {
        let mut cached = self.cached.lock().await;
        if let Some((t, until)) = cached.as_ref()
            && Instant::now() < *until
        {
            return Ok(t.clone());
        }
        let (token, lifetime) = self.fetch().await?;
        let keep = lifetime.saturating_sub(EARLY).max(Duration::from_secs(30));
        *cached = Some((token.clone(), Instant::now() + keep));
        Ok(token)
    }

    async fn fetch(&self) -> Result<(String, Duration), String> {
        let req = match &self.source {
            Source::Metadata { url } => self.client.get(url).header("Metadata-Flavor", "Google"),
            Source::ServiceAccount { email, key, token_uri } => {
                let assertion = jwt(email, key, token_uri)?;
                let body =
                    form(&[("grant_type", "urn:ietf:params:oauth:grant-type:jwt-bearer"), ("assertion", &assertion)]);
                self.client.post(token_uri).header("content-type", "application/x-www-form-urlencoded").body(body)
            }
            Source::User { client_id, client_secret, refresh_token, token_uri } => {
                let body = form(&[
                    ("grant_type", "refresh_token"),
                    ("client_id", client_id),
                    ("client_secret", client_secret),
                    ("refresh_token", refresh_token),
                ]);
                self.client.post(token_uri).header("content-type", "application/x-www-form-urlencoded").body(body)
            }
        };
        let resp = req.send().await.map_err(|e| format!("Google token ({}): {e}", self.describe()))?;
        let status = resp.status();
        let text = resp.text().await.map_err(|e| format!("Google token: {e}"))?;
        if !status.is_success() {
            // The error body names the problem (invalid_grant, ...) and holds no secret.
            let short: String = text.chars().take(300).collect();
            return Err(format!("Google token ({}): HTTP {status}: {short}", self.describe()));
        }
        let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("Google token: {e}"))?;
        let token = v["access_token"].as_str().ok_or("Google token: no access_token in the answer")?.to_string();
        let lifetime = Duration::from_secs(v["expires_in"].as_u64().unwrap_or(3600));
        Ok((token, lifetime))
    }
}

/// An RSA key from a PEM PKCS#8 block, as service account files hold it.
fn parse_key(pem: &str) -> Result<RsaKeyPair, String> {
    let b64: String = pem.lines().filter(|l| !l.starts_with("-----")).collect::<Vec<_>>().concat();
    let der = STANDARD.decode(b64.trim()).map_err(|e| format!("private_key is not PEM: {e}"))?;
    RsaKeyPair::from_pkcs8(&der).map_err(|e| format!("private_key is not an RSA PKCS#8 key: {e}"))
}

/// The signed assertion a service account trades for a token.
fn jwt(email: &str, key: &RsaKeyPair, token_uri: &str) -> Result<String, String> {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let header = URL_SAFE_NO_PAD.encode(br#"{"alg":"RS256","typ":"JWT"}"#);
    let claims = serde_json::json!({ "iss": email, "scope": SCOPE, "aud": token_uri, "iat": now, "exp": now + 3600 });
    let claims = URL_SAFE_NO_PAD.encode(claims.to_string());
    let signed = format!("{header}.{claims}");
    let mut sig = vec![0u8; key.public().modulus_len()];
    key.sign(&ring::signature::RSA_PKCS1_SHA256, &ring::rand::SystemRandom::new(), signed.as_bytes(), &mut sig)
        .map_err(|_| "signing the token request failed".to_string())?;
    Ok(format!("{signed}.{}", URL_SAFE_NO_PAD.encode(sig)))
}

/// `application/x-www-form-urlencoded`.
fn form(pairs: &[(&str, &str)]) -> String {
    let enc = |s: &str| {
        s.bytes()
            .map(|b| match b {
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
                _ => format!("%{b:02X}"),
            })
            .collect::<String>()
    };
    pairs.iter().map(|(k, v)| format!("{}={}", enc(k), enc(v))).collect::<Vec<_>>().join("&")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A token endpoint: checks what it is sent, answers with a numbered token.
    async fn token_server(check: fn(&axum::http::HeaderMap, &str)) -> (String, Arc<AtomicUsize>) {
        let count = Arc::new(AtomicUsize::new(0));
        let n = count.clone();
        let app = axum::Router::new().fallback(move |headers: axum::http::HeaderMap, body: String| {
            let n = n.clone();
            async move {
                check(&headers, &body);
                let i = n.fetch_add(1, Ordering::SeqCst);
                // Short-lived, so the second request needs a new one.
                axum::Json(
                    serde_json::json!({"access_token": format!("tok-{i}"), "expires_in": 3599, "token_type": "Bearer"}),
                )
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/token", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (url, count)
    }

    #[tokio::test]
    async fn the_metadata_server_needs_its_header_and_tokens_are_reused() {
        crate::install_crypto();
        let (url, count) = token_server(|h, _| assert_eq!(h["metadata-flavor"], "Google")).await;
        let src = TokenSource::metadata(&url);
        assert_eq!(src.token().await.unwrap(), "tok-0");
        assert_eq!(src.token().await.unwrap(), "tok-0", "reused until near its expiry");
        assert_eq!(count.load(Ordering::SeqCst), 1);
        assert!(src.describe().contains("metadata server"));
    }

    #[tokio::test]
    async fn user_credentials_trade_their_refresh_token() {
        crate::install_crypto();
        let (url, _) = token_server(|_, body| {
            assert!(body.contains("grant_type=refresh_token"), "{body}");
            assert!(body.contains("refresh_token=1%2F%2Fabc"), "{body}");
        })
        .await;
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("adc.json");
        std::fs::write(
            &f,
            serde_json::json!({"type": "authorized_user", "client_id": "id", "client_secret": "s",
                "refresh_token": "1//abc", "token_uri": url})
            .to_string(),
        )
        .unwrap();
        let src = TokenSource::from_file(&f).unwrap();
        assert_eq!(src.token().await.unwrap(), "tok-0");
    }

    #[tokio::test]
    async fn a_service_account_signs_its_request() {
        crate::install_crypto();
        let dir = tempfile::tempdir().unwrap();
        let pem = dir.path().join("key.pem");
        // A throwaway key, made here so no key lives in the repository.
        let made = std::process::Command::new("openssl")
            .args(["genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048", "-out"])
            .arg(&pem)
            .output();
        if !made.is_ok_and(|o| o.status.success()) {
            eprintln!("skipping: openssl is needed to make a test key");
            return;
        }
        let key_pem = std::fs::read_to_string(&pem).unwrap();
        let (url, _) = token_server(|_, body| {
            assert!(
                body.starts_with("grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer&assertion="),
                "{body}"
            );
        })
        .await;
        let f = dir.path().join("sa.json");
        std::fs::write(
            &f,
            serde_json::json!({"type": "service_account", "client_email": "svc@test.invalid",
                "private_key": key_pem, "token_uri": url})
            .to_string(),
        )
        .unwrap();
        let src = TokenSource::from_file(&f).unwrap();
        assert_eq!(src.describe(), "service account svc@test.invalid");
        assert_eq!(src.token().await.unwrap(), "tok-0");

        // The assertion is a JWT for the token URL, signed with the key.
        let key = parse_key(&key_pem).unwrap();
        let assertion = jwt("svc@test.invalid", &key, &url).unwrap();
        let parts: Vec<&str> = assertion.split('.').collect();
        assert_eq!(parts.len(), 3);
        let claims: serde_json::Value = serde_json::from_slice(&URL_SAFE_NO_PAD.decode(parts[1]).unwrap()).unwrap();
        assert_eq!((claims["iss"].as_str(), claims["aud"].as_str()), (Some("svc@test.invalid"), Some(url.as_str())));
        assert_eq!(claims["scope"], SCOPE);
        let public = ring::signature::UnparsedPublicKey::new(
            &ring::signature::RSA_PKCS1_2048_8192_SHA256,
            ring::signature::KeyPair::public_key(&key).as_ref().to_vec(),
        );
        let sig = URL_SAFE_NO_PAD.decode(parts[2]).unwrap();
        public.verify(format!("{}.{}", parts[0], parts[1]).as_bytes(), &sig).expect("a valid signature");
    }

    #[test]
    fn bad_files_say_what_is_wrong() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("x.json");
        std::fs::write(&f, r#"{"type": "external_account"}"#).unwrap();
        assert!(TokenSource::from_file(&f).unwrap_err().contains("not supported"));
        std::fs::write(&f, r#"{"type": "service_account", "client_email": "a", "private_key": "nope"}"#).unwrap();
        assert!(TokenSource::from_file(&f).unwrap_err().contains("RSA"));
        std::fs::write(&f, "not json").unwrap();
        assert!(TokenSource::from_file(&f).unwrap_err().contains("not a credentials file"));
        assert!(TokenSource::from_file(&dir.path().join("missing")).is_err());
        assert_eq!(form(&[("a b", "c&d/é")]), "a%20b=c%26d%2F%C3%A9");
    }
}
