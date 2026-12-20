//! Who may call the gateway, and for what.
//!
//! A caller presents `Authorization: Bearer <token>`. The token is an API key from the keys
//! file (stored as its SHA-256), or a JWT signed by a key the gateway trusts. Either way it
//! carries **scopes**: `inference` for the model API, `deploy` for the deployments API.
//! A key with no scopes listed may run inference only.

use axum::http::{HeaderMap, header};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD as B64;
use ring::signature::{self, UnparsedPublicKey};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::Arc;

/// What a token may do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// The model API: completions, embeddings, `/v1/models`...
    Inference,
    /// The deployments API: tell managed workers what to run.
    Deploy,
}

impl Scope {
    pub fn name(self) -> &'static str {
        match self {
            Scope::Inference => "inference",
            Scope::Deploy => "deploy",
        }
    }

    fn bit(self) -> u8 {
        match self {
            Scope::Inference => 1,
            Scope::Deploy => 2,
        }
    }

    pub fn parse(s: &str) -> Option<Scope> {
        match s {
            "inference" => Some(Scope::Inference),
            "deploy" => Some(Scope::Deploy),
            _ => None,
        }
    }
}

/// A set of scopes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Scopes(u8);

impl Scopes {
    pub const ALL: Scopes = Scopes(3);
    pub const INFERENCE: Scopes = Scopes(1);

    pub fn of(list: &[Scope]) -> Scopes {
        Scopes(list.iter().fold(0, |a, s| a | s.bit()))
    }

    pub fn has(self, s: Scope) -> bool {
        self.0 & s.bit() != 0
    }
}

/// An authenticated caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Caller {
    /// The key id (or `jwt:<sub>`), for metering, limits and logs.
    pub id: String,
    pub scopes: Scopes,
}

/// Why a request was turned away.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Denied {
    /// No token, or one the gateway does not accept: 401.
    Unauthenticated(String),
    /// A good token without the scope: 403.
    Forbidden(Scope),
}

/// Who may call the gateway.
#[derive(Debug, Clone)]
pub enum Auth {
    /// No key needed (development only). Inference only: deployments always need a token.
    Open,
    Tokens(Tokens),
}

#[derive(Debug, Clone, Default)]
pub struct Tokens {
    /// SHA-256 of each key (hex) → its id and scopes.
    keys: HashMap<String, (String, Scopes)>,
    jwt: Option<Arc<Jwt>>,
}

impl Auth {
    /// One key, named `default`, with every scope (a single-operator setup).
    pub fn single(key: &str) -> Auth {
        let mut t = Tokens::default();
        t.keys.insert(hash_key(key), ("default".to_string(), Scopes::ALL));
        Auth::Tokens(t)
    }

    /// A keys file: one `key_id = sha256-hex [scope ...]` per line (scopes `inference`,
    /// `deploy`; none: `inference`); `#` starts a comment.
    pub fn from_keys_file(text: &str) -> Result<Auth, String> {
        let mut t = Tokens::default();
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let (id, rest) = line.split_once('=').ok_or_else(|| format!("line {}: expected key_id = sha256", n + 1))?;
            let mut words = rest.split_whitespace();
            let (id, hash) = (id.trim(), words.next().unwrap_or("").to_ascii_lowercase());
            if id.is_empty() || hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!("line {}: expected key_id = 64 hex digits", n + 1));
            }
            let mut scopes = Vec::new();
            for w in words.flat_map(|w| w.split(',')).filter(|w| !w.is_empty()) {
                scopes.push(
                    Scope::parse(w)
                        .ok_or_else(|| format!("line {}: unknown scope '{w}' (inference, deploy)", n + 1))?,
                );
            }
            let scopes = if scopes.is_empty() { Scopes::INFERENCE } else { Scopes::of(&scopes) };
            t.keys.insert(hash, (id.to_string(), scopes));
        }
        if t.keys.is_empty() {
            return Err("no keys in the keys file".into());
        }
        Ok(Auth::Tokens(t))
    }

    /// Also accept JWTs this verifier accepts. Turns open access into token access.
    pub fn with_jwt(self, jwt: Jwt) -> Auth {
        let mut t = match self {
            Auth::Open => Tokens::default(),
            Auth::Tokens(t) => t,
        };
        t.jwt = Some(Arc::new(jwt));
        Auth::Tokens(t)
    }

    /// The caller, if its token is good and has `scope`.
    pub async fn check(&self, headers: &HeaderMap, scope: Scope) -> Result<Caller, Denied> {
        let caller = match self {
            Auth::Open => Caller { id: String::new(), scopes: Scopes::INFERENCE },
            Auth::Tokens(t) => {
                let token = headers
                    .get(header::AUTHORIZATION)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
                    .map(str::trim)
                    .ok_or_else(|| Denied::Unauthenticated("missing API key".into()))?;
                if let Some((id, scopes)) = t.keys.get(&hash_key(token)) {
                    Caller { id: id.clone(), scopes: *scopes }
                } else if let (Some(jwt), true) = (&t.jwt, token.matches('.').count() == 2) {
                    jwt.verify(token, now_s()).await.map_err(Denied::Unauthenticated)?
                } else {
                    return Err(Denied::Unauthenticated("unknown API key".into()));
                }
            }
        };
        if caller.scopes.has(scope) { Ok(caller) } else { Err(Denied::Forbidden(scope)) }
    }
}

fn now_s() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// SHA-256 of a key, as lowercase hex.
pub fn hash_key(key: &str) -> String {
    Sha256::digest(key.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

/// A key that checks a JWT's signature.
#[derive(Clone)]
enum JwtKey {
    Hs256(ring::hmac::Key),
    /// DER RSAPublicKey (from a PEM file).
    Rs256(Vec<u8>),
    /// Modulus and exponent, big-endian (from a JWK).
    Rs256Parts {
        n: Vec<u8>,
        e: Vec<u8>,
    },
    Es256(Vec<u8>),
    EdDsa(Vec<u8>),
}

impl JwtKey {
    fn alg(&self) -> &'static str {
        match self {
            JwtKey::Hs256(_) => "HS256",
            JwtKey::Rs256(_) | JwtKey::Rs256Parts { .. } => "RS256",
            JwtKey::Es256(_) => "ES256",
            JwtKey::EdDsa(_) => "EdDSA",
        }
    }

    fn verify(&self, signed: &[u8], sig: &[u8]) -> bool {
        match self {
            JwtKey::Hs256(k) => ring::hmac::verify(k, signed, sig).is_ok(),
            JwtKey::Rs256(k) => {
                UnparsedPublicKey::new(&signature::RSA_PKCS1_2048_8192_SHA256, k).verify(signed, sig).is_ok()
            }
            JwtKey::Rs256Parts { n, e } => signature::RsaPublicKeyComponents { n, e }
                .verify(&signature::RSA_PKCS1_2048_8192_SHA256, signed, sig)
                .is_ok(),
            JwtKey::Es256(k) => {
                UnparsedPublicKey::new(&signature::ECDSA_P256_SHA256_FIXED, k).verify(signed, sig).is_ok()
            }
            JwtKey::EdDsa(k) => UnparsedPublicKey::new(&signature::ED25519, k).verify(signed, sig).is_ok(),
        }
    }

    /// One key of a JWKS. `None` for keys this gateway cannot use (encryption keys, other
    /// algorithms or curves).
    fn from_jwk(jwk: &serde_json::Value) -> Option<(Option<String>, JwtKey)> {
        if jwk["use"].as_str().is_some_and(|u| u != "sig") {
            return None;
        }
        let b = |field: &str| jwk[field].as_str().and_then(|v| B64.decode(v.trim_end_matches('=')).ok());
        let key = match (jwk["kty"].as_str()?, jwk["crv"].as_str()) {
            ("RSA", _) => JwtKey::Rs256Parts { n: b("n")?, e: b("e")? },
            ("EC", Some("P-256")) => {
                let (x, y) = (b("x")?, b("y")?);
                if x.len() != 32 || y.len() != 32 {
                    return None;
                }
                JwtKey::Es256([&[4u8][..], &x, &y].concat())
            }
            ("OKP", Some("Ed25519")) => JwtKey::EdDsa(b("x")?),
            _ => return None,
        };
        // A key published for another algorithm (PS256, RS384...) is not used for this one.
        if jwk["alg"].as_str().is_some_and(|a| a != key.alg()) {
            return None;
        }
        Some((jwk["kid"].as_str().map(str::to_string), key))
    }
}

/// A key set's keys, each with its `kid` if it has one.
type KeySet = Vec<(Option<String>, JwtKey)>;

/// The keys of a JWKS URL, refetched hourly and when a token names a key not in the set.
struct Jwks {
    url: String,
    client: reqwest::Client,
    /// (kid or None, key), from the last good fetch.
    keys: std::sync::RwLock<Arc<KeySet>>,
    /// When the last fetch was tried; one fetch at a time.
    fetched: tokio::sync::Mutex<Option<std::time::Instant>>,
    min_refetch: std::time::Duration,
}

/// How often the key set is fetched again without a reason.
const JWKS_REFRESH: std::time::Duration = std::time::Duration::from_secs(3600);
/// How soon an unknown `kid` (or a failed fetch) may fetch again.
const JWKS_MIN_REFETCH: std::time::Duration = std::time::Duration::from_secs(30);
/// A key set larger than this is refused.
const JWKS_MAX_BYTES: usize = 1 << 20;

impl Jwks {
    /// Fetch the set now unless the last try was under `min_refetch` ago (or `force`).
    async fn refresh(&self, force: bool) {
        let mut last = self.fetched.lock().await;
        if !force && last.is_some_and(|t| t.elapsed() < self.min_refetch) {
            return;
        }
        *last = Some(std::time::Instant::now());
        match self.fetch().await {
            Ok(keys) => {
                tracing::info!(url = %self.url, keys = keys.len(), "JWT keys loaded");
                *self.keys.write().unwrap() = Arc::new(keys);
            }
            Err(e) => tracing::warn!(url = %self.url, error = %e, "cannot fetch JWT keys; keeping the last ones"),
        }
    }

    async fn fetch(&self) -> Result<KeySet, String> {
        let resp = self.client.get(&self.url).send().await.map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {}", resp.status()));
        }
        if resp.content_length().is_some_and(|l| l as usize > JWKS_MAX_BYTES) {
            return Err("the key set is too large".into());
        }
        let body = resp.bytes().await.map_err(|e| e.to_string())?;
        if body.len() > JWKS_MAX_BYTES {
            return Err("the key set is too large".into());
        }
        let set: serde_json::Value = serde_json::from_slice(&body).map_err(|e| format!("not JSON: {e}"))?;
        let list = set["keys"].as_array().ok_or("no 'keys' list")?;
        let keys: Vec<_> = list.iter().filter_map(JwtKey::from_jwk).collect();
        if keys.is_empty() {
            return Err(format!("none of its {} keys is a signing key for RS256, ES256 or EdDSA", list.len()));
        }
        Ok(keys)
    }

    fn find(&self, kid: Option<&str>, alg: &str) -> Option<JwtKey> {
        let keys = self.keys.read().unwrap().clone();
        let mut fits = keys.iter().filter(|(_, k)| k.alg() == alg);
        match kid {
            Some(kid) => fits.find(|(id, _)| id.as_deref() == Some(kid)).map(|(_, k)| k.clone()),
            // Without a kid, only an unambiguous key will do.
            None => match (fits.next(), fits.next()) {
                (Some((_, k)), None) => Some(k.clone()),
                _ => None,
            },
        }
    }
}

enum KeySource {
    One(JwtKey),
    Jwks(Arc<Jwks>),
}

/// Verifies JWTs from an identity provider (or `clusfer jwt sign`).
///
/// Accepted: `exp` in the future (required), `nbf` passed, `iss` and `aud` matching when
/// configured. Scopes come from `scope` (space-separated, as OAuth issues them) or `scp`;
/// names other than `inference` and `deploy` are ignored. The caller's id is `jwt:<sub>`
/// (or another claim, see [`Jwt::caller_claim`]).
pub struct Jwt {
    keys: KeySource,
    issuer: Option<String>,
    audience: Option<String>,
    caller_claim: String,
}

impl std::fmt::Debug for Jwt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let source = match &self.keys {
            KeySource::One(k) => k.alg().to_string(),
            KeySource::Jwks(j) => j.url.clone(),
        };
        f.debug_struct("Jwt").field("keys", &source).field("issuer", &self.issuer).finish()
    }
}

/// Clock skew allowed on `exp` and `nbf`.
const LEEWAY_S: u64 = 30;

impl Jwt {
    fn with(key: JwtKey) -> Jwt {
        Jwt { keys: KeySource::One(key), issuer: None, audience: None, caller_claim: "sub".into() }
    }

    /// A public key in PEM (`-----BEGIN PUBLIC KEY-----`): RSA (RS256), P-256 (ES256) or
    /// Ed25519 (EdDSA).
    pub fn public_key(pem: &str) -> Result<Jwt, String> {
        let der = pem_body(pem, "PUBLIC KEY").ok_or("expected a PEM public key (-----BEGIN PUBLIC KEY-----)")?;
        let (alg_oid, curve, key) = spki(&der).ok_or("cannot read the public key")?;
        const RSA: &[u8] = &[0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x01];
        const EC: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01];
        const P256: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07];
        const ED25519: &[u8] = &[0x2b, 0x65, 0x70];
        let key = match alg_oid {
            RSA => JwtKey::Rs256(key),
            EC if curve == Some(P256) => JwtKey::Es256(key),
            EC => return Err("only P-256 EC keys are supported (ES256)".into()),
            ED25519 => JwtKey::EdDsa(key),
            _ => return Err("unsupported key type (RSA, P-256 or Ed25519)".into()),
        };
        Ok(Jwt::with(key))
    }

    /// A shared secret (HS256), at least 32 bytes.
    pub fn secret(secret: &[u8]) -> Result<Jwt, String> {
        if secret.len() < 32 {
            return Err("an HS256 secret needs at least 32 bytes".into());
        }
        Ok(Jwt::with(JwtKey::Hs256(ring::hmac::Key::new(ring::hmac::HMAC_SHA256, secret))))
    }

    /// The keys an identity provider publishes as a JWKS (Keycloak:
    /// `https://<host>/realms/<realm>/protocol/openid-connect/certs`). Fetched now, again
    /// every hour, and when a token names a key not in the set (at most every 30 s), so key
    /// rotation needs nothing from the gateway. A failed fetch keeps the keys it had; with
    /// none yet, JWTs are refused until a fetch works. Plain `http://` only to localhost.
    pub async fn jwks(url: &str) -> Result<Jwt, String> {
        Jwt::jwks_with(url, JWKS_MIN_REFETCH, JWKS_REFRESH).await
    }

    async fn jwks_with(url: &str, min_refetch: std::time::Duration, every: std::time::Duration) -> Result<Jwt, String> {
        let parsed = reqwest::Url::parse(url).map_err(|e| format!("JWKS URL {url}: {e}"))?;
        let local = matches!(parsed.host_str(), Some("localhost" | "127.0.0.1" | "[::1]" | "::1"));
        match parsed.scheme() {
            "https" => {}
            "http" if local => {}
            _ => return Err(format!("JWKS URL {url}: use https (keys over plain http could be swapped in transit)")),
        }
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| format!("HTTP client: {e}"))?;
        let jwks = Arc::new(Jwks {
            url: url.to_string(),
            client,
            keys: Default::default(),
            fetched: Default::default(),
            min_refetch,
        });
        jwks.refresh(true).await;
        let weak = Arc::downgrade(&jwks);
        tokio::spawn(async move {
            loop {
                // Without keys yet, try again soon.
                let empty = weak.upgrade().map(|j| j.keys.read().unwrap().is_empty());
                let wait = match empty {
                    None => return,
                    Some(true) => min_refetch.max(std::time::Duration::from_secs(1)),
                    Some(false) => every,
                };
                tokio::time::sleep(wait).await;
                match weak.upgrade() {
                    Some(j) => j.refresh(false).await,
                    None => return,
                }
            }
        });
        Ok(Jwt { keys: KeySource::Jwks(jwks), issuer: None, audience: None, caller_claim: "sub".into() })
    }

    pub fn issuer(mut self, iss: Option<String>) -> Jwt {
        self.issuer = iss.filter(|s| !s.is_empty());
        self
    }

    pub fn audience(mut self, aud: Option<String>) -> Jwt {
        self.audience = aud.filter(|s| !s.is_empty());
        self
    }

    /// The claim naming the caller in logs, metrics and `updated_by` (default `sub`; with
    /// Keycloak, `preferred_username` reads better than a user's UUID).
    pub fn caller_claim(mut self, claim: Option<String>) -> Jwt {
        if let Some(c) = claim.filter(|s| !s.is_empty()) {
            self.caller_claim = c;
        }
        self
    }

    pub async fn verify(&self, token: &str, now: u64) -> Result<Caller, String> {
        let mut parts = token.split('.');
        let (Some(h), Some(p), Some(s), None) = (parts.next(), parts.next(), parts.next(), parts.next()) else {
            return Err("malformed token".into());
        };
        let decode = |x: &str| B64.decode(x).map_err(|_| "malformed token".to_string());
        let header: serde_json::Value = serde_json::from_slice(&decode(h)?).map_err(|_| "malformed token")?;
        let alg = header["alg"].as_str().unwrap_or("");
        let key = match &self.keys {
            KeySource::One(k) if k.alg() == alg => k.clone(),
            KeySource::One(k) => return Err(format!("the token must be signed with {}", k.alg())),
            KeySource::Jwks(j) => {
                if !matches!(alg, "RS256" | "ES256" | "EdDSA") {
                    return Err("the token must be signed with RS256, ES256 or EdDSA".into());
                }
                let kid = header["kid"].as_str();
                match j.find(kid, alg) {
                    Some(k) => k,
                    None => {
                        // A key rotated in since the last fetch?
                        j.refresh(false).await;
                        j.find(kid, alg).ok_or_else(|| match kid {
                            Some(kid) => format!("no {alg} key '{kid}' in the identity provider's key set"),
                            None => format!("the token names no key (kid) and the key set has no single {alg} key"),
                        })?
                    }
                }
            }
        };
        let signed = &token.as_bytes()[..h.len() + 1 + p.len()];
        if !key.verify(signed, &decode(s)?) {
            return Err("bad token signature".into());
        }
        let c: serde_json::Value = serde_json::from_slice(&decode(p)?).map_err(|_| "malformed token")?;
        let exp = c["exp"].as_u64().ok_or("the token has no expiry (exp)")?;
        if exp + LEEWAY_S < now {
            return Err("the token has expired".into());
        }
        if c["nbf"].as_u64().is_some_and(|nbf| nbf > now + LEEWAY_S) {
            return Err("the token is not valid yet".into());
        }
        if let Some(iss) = &self.issuer
            && c["iss"].as_str() != Some(iss)
        {
            return Err("the token is from another issuer".into());
        }
        if let Some(aud) = &self.audience {
            let ok = match &c["aud"] {
                serde_json::Value::String(a) => a == aud,
                serde_json::Value::Array(list) => list.iter().any(|a| a.as_str() == Some(aud)),
                _ => false,
            };
            if !ok {
                return Err("the token is for another audience".into());
            }
        }
        let names: Vec<String> = match (&c["scope"], &c["scp"]) {
            (serde_json::Value::String(s), _) | (_, serde_json::Value::String(s)) => {
                s.split_whitespace().map(str::to_string).collect()
            }
            (_, serde_json::Value::Array(list)) => list.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
            _ => Vec::new(),
        };
        let scopes: Vec<Scope> = names.iter().filter_map(|n| Scope::parse(n)).collect();
        let who = c[self.caller_claim.as_str()].as_str().unwrap_or("").chars().take(128).collect::<String>();
        Ok(Caller { id: format!("jwt:{who}"), scopes: Scopes::of(&scopes) })
    }
}

/// Signs JWTs the gateway accepts: `clusfer jwt sign`, for setups without an identity
/// provider. Holds a private key (Ed25519, P-256 or RSA, PKCS#8 PEM) or an HS256 secret.
pub struct JwtSigner {
    key: SignKey,
}

enum SignKey {
    Hs256(ring::hmac::Key),
    Rs256(signature::RsaKeyPair),
    Es256(signature::EcdsaKeyPair),
    EdDsa(signature::Ed25519KeyPair),
}

/// What goes in a token.
#[derive(Debug, Clone, Default)]
pub struct Claims {
    pub sub: String,
    pub scopes: Vec<Scope>,
    pub ttl_s: u64,
    pub issuer: Option<String>,
    pub audience: Option<String>,
}

impl JwtSigner {
    /// A private key in PEM (`-----BEGIN PRIVATE KEY-----`, PKCS#8), as `clusfer jwt keygen`
    /// or `openssl genpkey` write it.
    pub fn private_key(pem: &str) -> Result<JwtSigner, String> {
        let der =
            pem_body(pem, "PRIVATE KEY").ok_or("expected a PKCS#8 PEM private key (-----BEGIN PRIVATE KEY-----)")?;
        let key = if let Ok(k) = signature::Ed25519KeyPair::from_pkcs8_maybe_unchecked(&der) {
            SignKey::EdDsa(k)
        } else if let Ok(k) = signature::EcdsaKeyPair::from_pkcs8(
            &signature::ECDSA_P256_SHA256_FIXED_SIGNING,
            &der,
            &ring::rand::SystemRandom::new(),
        ) {
            SignKey::Es256(k)
        } else if let Ok(k) = signature::RsaKeyPair::from_pkcs8(&der) {
            SignKey::Rs256(k)
        } else {
            return Err("unsupported private key (Ed25519, P-256 or RSA of at least 2048 bits, in PKCS#8)".into());
        };
        Ok(JwtSigner { key })
    }

    /// A shared secret (HS256), at least 32 bytes: the gateway's `--jwt-secret-file`.
    pub fn secret(secret: &[u8]) -> Result<JwtSigner, String> {
        if secret.len() < 32 {
            return Err("an HS256 secret needs at least 32 bytes".into());
        }
        Ok(JwtSigner { key: SignKey::Hs256(ring::hmac::Key::new(ring::hmac::HMAC_SHA256, secret)) })
    }

    pub fn alg(&self) -> &'static str {
        match self.key {
            SignKey::Hs256(_) => "HS256",
            SignKey::Rs256(_) => "RS256",
            SignKey::Es256(_) => "ES256",
            SignKey::EdDsa(_) => "EdDSA",
        }
    }

    /// A signed token valid from `now` for `claims.ttl_s` seconds.
    pub fn sign(&self, claims: &Claims, now: u64) -> Result<String, String> {
        let mut c = serde_json::json!({
            "sub": claims.sub,
            "iat": now,
            "nbf": now,
            "exp": now + claims.ttl_s,
            "scope": claims.scopes.iter().map(|s| s.name()).collect::<Vec<_>>().join(" "),
        });
        if let Some(iss) = &claims.issuer {
            c["iss"] = iss.clone().into();
        }
        if let Some(aud) = &claims.audience {
            c["aud"] = aud.clone().into();
        }
        let h = B64.encode(serde_json::json!({"alg": self.alg(), "typ": "JWT"}).to_string());
        let signed = format!("{h}.{}", B64.encode(c.to_string()));
        let rng = ring::rand::SystemRandom::new();
        let sig = match &self.key {
            SignKey::Hs256(k) => ring::hmac::sign(k, signed.as_bytes()).as_ref().to_vec(),
            SignKey::EdDsa(k) => k.sign(signed.as_bytes()).as_ref().to_vec(),
            SignKey::Es256(k) => k.sign(&rng, signed.as_bytes()).map_err(|_| "signing failed")?.as_ref().to_vec(),
            SignKey::Rs256(k) => {
                let mut sig = vec![0; k.public().modulus_len()];
                k.sign(&signature::RSA_PKCS1_SHA256, &rng, signed.as_bytes(), &mut sig)
                    .map_err(|_| "signing failed")?;
                sig
            }
        };
        Ok(format!("{signed}.{}", B64.encode(sig)))
    }
}

/// A new Ed25519 key pair as PEM: (private PKCS#8, public SPKI for `--jwt-public-key`).
pub fn jwt_keygen() -> Result<(String, String), String> {
    use signature::KeyPair;
    let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new())
        .map_err(|_| "cannot generate a key")?;
    let kp = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).map_err(|_| "cannot generate a key")?;
    // SubjectPublicKeyInfo for Ed25519: the fixed prefix, then the 32-byte key.
    let mut spki = vec![0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00];
    spki.extend_from_slice(kp.public_key().as_ref());
    Ok((pem_encode("PRIVATE KEY", pkcs8.as_ref()), pem_encode("PUBLIC KEY", &spki)))
}

fn pem_encode(label: &str, der: &[u8]) -> String {
    let b64 = base64::engine::general_purpose::STANDARD.encode(der);
    let lines: Vec<&str> = b64.as_bytes().chunks(64).map(|c| std::str::from_utf8(c).unwrap_or("")).collect();
    format!("-----BEGIN {label}-----\n{}\n-----END {label}-----\n", lines.join("\n"))
}

/// The DER inside the first PEM block labelled `label`.
fn pem_body(pem: &str, label: &str) -> Option<Vec<u8>> {
    let begin = format!("-----BEGIN {label}-----");
    let end = format!("-----END {label}-----");
    let start = pem.find(&begin)? + begin.len();
    let stop = start + pem[start..].find(&end)?;
    let b64: String = pem[start..stop].chars().filter(|c| !c.is_whitespace()).collect();
    base64::engine::general_purpose::STANDARD.decode(b64).ok()
}

/// One DER element: (tag, contents, rest).
fn tlv(input: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    let (&tag, rest) = input.split_first()?;
    let (&first, rest) = rest.split_first()?;
    let (len, rest) = if first < 0x80 {
        (first as usize, rest)
    } else {
        let n = (first & 0x7f) as usize;
        if n == 0 || n > 4 || rest.len() < n {
            return None;
        }
        (rest[..n].iter().fold(0usize, |a, b| (a << 8) | *b as usize), &rest[n..])
    };
    (rest.len() >= len).then(|| (tag, &rest[..len], &rest[len..]))
}

/// A SubjectPublicKeyInfo's parts: algorithm OID, curve OID if any, the key's bytes.
type Spki<'a> = (&'a [u8], Option<&'a [u8]>, Vec<u8>);

fn spki(der: &[u8]) -> Option<Spki<'_>> {
    let (0x30, body, _) = tlv(der)? else { return None };
    let (0x30, alg, rest) = tlv(body)? else { return None };
    let (0x06, oid, params) = tlv(alg)? else { return None };
    let curve = match tlv(params) {
        Some((0x06, c, _)) => Some(c),
        _ => None,
    };
    let (0x03, bits, _) = tlv(rest)? else { return None };
    // A BIT STRING starts with the count of unused bits, always 0 here.
    let (&0, key) = bits.split_first()? else { return None };
    Some((oid, curve, key.to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;
    use ring::rand::SystemRandom;
    use ring::signature::KeyPair;

    fn block_on<F: std::future::Future>(f: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(f)
    }

    /// Static keys never wait on anything, so the tests can check synchronously.
    trait Now {
        fn verify_now(&self, token: &str, now: u64) -> Result<Caller, String>;
    }
    impl Now for Jwt {
        fn verify_now(&self, token: &str, now: u64) -> Result<Caller, String> {
            block_on(self.verify(token, now))
        }
    }
    impl Auth {
        fn check_now(&self, headers: &HeaderMap, scope: Scope) -> Result<Caller, Denied> {
            block_on(self.check(headers, scope))
        }
    }

    fn bearer(token: &str) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(header::AUTHORIZATION, HeaderValue::from_str(&format!("Bearer {token}")).unwrap());
        h
    }

    #[test]
    fn keys_carry_scopes() {
        let (a, b, c) = (hash_key("app"), hash_key("ops"), hash_key("both"));
        let auth =
            Auth::from_keys_file(&format!("# keys\nvidx = {a}\nops = {b} deploy\nadmin = {c} inference,deploy\n"))
                .unwrap();
        let ok = |k: &str, s| auth.check_now(&bearer(k), s).map(|c| c.id);
        assert_eq!(ok("app", Scope::Inference), Ok("vidx".into()));
        assert_eq!(ok("app", Scope::Deploy), Err(Denied::Forbidden(Scope::Deploy)));
        assert_eq!(ok("ops", Scope::Deploy), Ok("ops".into()));
        assert_eq!(ok("ops", Scope::Inference), Err(Denied::Forbidden(Scope::Inference)));
        assert_eq!(ok("both", Scope::Deploy), Ok("admin".into()));
        assert!(matches!(ok("nope", Scope::Inference), Err(Denied::Unauthenticated(_))));
        assert!(matches!(auth.check_now(&HeaderMap::new(), Scope::Inference), Err(Denied::Unauthenticated(_))));
        assert!(Auth::from_keys_file(&format!("x = {a} admin")).unwrap_err().contains("unknown scope"));
        assert!(Auth::from_keys_file("x = short").is_err());
        assert!(Auth::from_keys_file("# nothing").is_err());
        assert_eq!(Auth::single("k").check_now(&bearer("k"), Scope::Deploy).unwrap().id, "default");
    }

    #[test]
    fn open_access_never_deploys() {
        assert_eq!(Auth::Open.check_now(&HeaderMap::new(), Scope::Inference).unwrap().id, "");
        assert_eq!(Auth::Open.check_now(&HeaderMap::new(), Scope::Deploy), Err(Denied::Forbidden(Scope::Deploy)));
    }

    fn token(alg: &str, claims: serde_json::Value, sign: impl Fn(&[u8]) -> Vec<u8>) -> String {
        let h = B64.encode(serde_json::json!({"alg": alg, "typ": "JWT"}).to_string());
        let p = B64.encode(claims.to_string());
        let signed = format!("{h}.{p}");
        format!("{signed}.{}", B64.encode(sign(signed.as_bytes())))
    }

    fn pem(der: &[u8]) -> String {
        let b = base64::engine::general_purpose::STANDARD.encode(der);
        format!("-----BEGIN PUBLIC KEY-----\n{b}\n-----END PUBLIC KEY-----\n")
    }

    #[test]
    fn hs256_tokens_and_their_claims() {
        let secret = b"0123456789abcdef0123456789abcdef";
        let key = ring::hmac::Key::new(ring::hmac::HMAC_SHA256, secret);
        let sign = |m: &[u8]| ring::hmac::sign(&key, m).as_ref().to_vec();
        let jwt = Jwt::secret(secret).unwrap().issuer(Some("idp".into())).audience(Some("clusfer".into()));
        let now = 1_800_000_000;
        let good = serde_json::json!({"sub": "ci", "iss": "idp", "aud": ["x", "clusfer"], "exp": now + 60,
            "scope": "openid deploy"});
        let c = jwt.verify_now(&token("HS256", good.clone(), sign), now).unwrap();
        assert_eq!(c.id, "jwt:ci");
        assert!(c.scopes.has(Scope::Deploy) && !c.scopes.has(Scope::Inference));
        let with = |k: &str, v: serde_json::Value| {
            let mut c = good.clone();
            c[k] = v;
            jwt.verify_now(&token("HS256", c, sign), now)
        };
        assert!(with("exp", (now - 100).into()).unwrap_err().contains("expired"));
        assert!(with("nbf", (now + 100).into()).unwrap_err().contains("not valid yet"));
        assert!(with("iss", "other".into()).unwrap_err().contains("issuer"));
        assert!(with("aud", "other".into()).unwrap_err().contains("audience"));
        assert!(with("scp", serde_json::json!(["inference"])).unwrap().scopes.has(Scope::Deploy), "scope wins");
        let mut no_exp = good.clone();
        no_exp.as_object_mut().unwrap().remove("exp");
        assert!(jwt.verify_now(&token("HS256", no_exp, sign), now).unwrap_err().contains("expiry"));
        let forged = token("HS256", good.clone(), |m| {
            ring::hmac::sign(&ring::hmac::Key::new(ring::hmac::HMAC_SHA256, b"another secret, 32 bytes long!!!"), m)
                .as_ref()
                .to_vec()
        });
        assert!(jwt.verify_now(&forged, now).unwrap_err().contains("signature"));
        assert!(jwt.verify_now(&token("none", good, |_| vec![]), now).unwrap_err().contains("HS256"));
        assert!(Jwt::secret(b"short").is_err());

        // Through Auth: a JWT next to keys.
        let auth = Auth::Open.with_jwt(Jwt::secret(secret).unwrap());
        let t = token("HS256", serde_json::json!({"sub": "app", "exp": now_s() + 60, "scope": "inference"}), sign);
        assert_eq!(auth.check_now(&bearer(&t), Scope::Inference).unwrap().id, "jwt:app");
        assert_eq!(auth.check_now(&bearer(&t), Scope::Deploy), Err(Denied::Forbidden(Scope::Deploy)));
        assert!(matches!(auth.check_now(&HeaderMap::new(), Scope::Inference), Err(Denied::Unauthenticated(_))));
    }

    #[test]
    fn es256_and_ed25519_public_keys() {
        let rng = SystemRandom::new();
        let now = 1_800_000_000;
        let claims = serde_json::json!({"sub": "ops", "exp": now + 60, "scp": ["deploy"]});

        let pkcs8 = signature::EcdsaKeyPair::generate_pkcs8(&signature::ECDSA_P256_SHA256_FIXED_SIGNING, &rng).unwrap();
        let kp = signature::EcdsaKeyPair::from_pkcs8(&signature::ECDSA_P256_SHA256_FIXED_SIGNING, pkcs8.as_ref(), &rng)
            .unwrap();
        let mut der = hex("3059301306072a8648ce3d020106082a8648ce3d030107034200");
        der.extend_from_slice(kp.public_key().as_ref());
        let jwt = Jwt::public_key(&pem(&der)).unwrap();
        let t = token("ES256", claims.clone(), |m| kp.sign(&rng, m).unwrap().as_ref().to_vec());
        assert!(jwt.verify_now(&t, now).unwrap().scopes.has(Scope::Deploy));

        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let kp = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let mut der = hex("302a300506032b6570032100");
        der.extend_from_slice(kp.public_key().as_ref());
        let jwt = Jwt::public_key(&pem(&der)).unwrap();
        let t = token("EdDSA", claims.clone(), |m| kp.sign(m).as_ref().to_vec());
        assert_eq!(jwt.verify_now(&t, now).unwrap().id, "jwt:ops");
        let mut bad = t.clone();
        bad.pop();
        bad.push(if t.ends_with('A') { 'B' } else { 'A' });
        assert!(jwt.verify_now(&bad, now).is_err());
        assert!(Jwt::public_key("not a key").is_err());
    }

    #[test]
    fn rs256_with_an_openssl_key() {
        let dir = tempfile::tempdir().unwrap();
        let key = dir.path().join("k.pem");
        let run = |args: &[&str]| std::process::Command::new("openssl").args(args).output();
        let Ok(out) =
            run(&["genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048", "-out", key.to_str().unwrap()])
        else {
            eprintln!("skipping: no openssl");
            return;
        };
        assert!(out.status.success());
        let public = run(&["pkey", "-in", key.to_str().unwrap(), "-pubout"]).unwrap().stdout;
        let der =
            run(&["pkcs8", "-topk8", "-nocrypt", "-in", key.to_str().unwrap(), "-outform", "DER"]).unwrap().stdout;
        let kp = signature::RsaKeyPair::from_pkcs8(&der).unwrap();
        let jwt = Jwt::public_key(&String::from_utf8(public).unwrap()).unwrap();
        let now = 1_800_000_000;
        let t = token("RS256", serde_json::json!({"sub": "idp-user", "exp": now + 60, "scope": "inference"}), |m| {
            let mut sig = vec![0; kp.public().modulus_len()];
            kp.sign(&signature::RSA_PKCS1_SHA256, &SystemRandom::new(), m, &mut sig).unwrap();
            sig
        });
        assert!(jwt.verify_now(&t, now).unwrap().scopes.has(Scope::Inference));
    }

    #[test]
    fn signed_tokens_verify() {
        let now = 1_800_000_000;
        let claims = Claims {
            sub: "ci".into(),
            scopes: vec![Scope::Deploy],
            ttl_s: 3600,
            issuer: Some("ops".into()),
            audience: Some("clusfer".into()),
        };
        // keygen's pair.
        let (private, public) = jwt_keygen().unwrap();
        let signer = JwtSigner::private_key(&private).unwrap();
        assert_eq!(signer.alg(), "EdDSA");
        let t = signer.sign(&claims, now).unwrap();
        let jwt = Jwt::public_key(&public).unwrap().issuer(Some("ops".into())).audience(Some("clusfer".into()));
        let c = jwt.verify_now(&t, now + 10).unwrap();
        assert_eq!(c.id, "jwt:ci");
        assert!(c.scopes.has(Scope::Deploy) && !c.scopes.has(Scope::Inference));
        assert!(jwt.verify_now(&t, now + 3600 + 31).unwrap_err().contains("expired"));
        let other = Jwt::public_key(&jwt_keygen().unwrap().1).unwrap();
        assert!(other.verify_now(&t, now).unwrap_err().contains("signature"), "another key pair");

        // HS256 with the gateway's secret.
        let secret = b"0123456789abcdef0123456789abcdef";
        let t = JwtSigner::secret(secret).unwrap().sign(&Claims { scopes: vec![], ..claims.clone() }, now).unwrap();
        let c = Jwt::secret(secret).unwrap().verify_now(&t, now).unwrap();
        assert!(!c.scopes.has(Scope::Inference) && !c.scopes.has(Scope::Deploy), "no scopes, no access");
        assert!(JwtSigner::secret(b"short").is_err());
        assert!(JwtSigner::private_key(&public).is_err(), "a public key cannot sign");
    }

    #[test]
    fn openssl_private_keys_sign() {
        let dir = tempfile::tempdir().unwrap();
        let run = |args: &[&str]| std::process::Command::new("openssl").args(args).output();
        for (alg, args) in [
            ("EdDSA", &["-algorithm", "ED25519"][..]),
            ("ES256", &["-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-256"][..]),
            ("RS256", &["-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048"][..]),
        ] {
            let key = dir.path().join(format!("{alg}.pem"));
            let mut a = vec!["genpkey"];
            a.extend_from_slice(args);
            a.extend(["-out", key.to_str().unwrap()]);
            let Ok(out) = run(&a) else {
                eprintln!("skipping: no openssl");
                return;
            };
            assert!(out.status.success(), "{alg}: {}", String::from_utf8_lossy(&out.stderr));
            let public =
                String::from_utf8(run(&["pkey", "-in", key.to_str().unwrap(), "-pubout"]).unwrap().stdout).unwrap();
            let signer = JwtSigner::private_key(&std::fs::read_to_string(&key).unwrap()).unwrap();
            assert_eq!(signer.alg(), alg);
            let claims = Claims { sub: "x".into(), scopes: vec![Scope::Inference], ttl_s: 60, ..Default::default() };
            let t = signer.sign(&claims, now_s()).unwrap();
            assert!(
                Jwt::public_key(&public).unwrap().verify_now(&t, now_s()).unwrap().scopes.has(Scope::Inference),
                "{alg}"
            );
        }
    }

    // As clusfer_worker::install_crypto (rustls marks the ring provider deprecated).
    #[allow(deprecated)]
    fn crypto() {
        let _ = rustls::crypto::ring::default_provider().install_default();
    }

    fn token_kid(alg: &str, kid: Option<&str>, claims: serde_json::Value, sign: impl Fn(&[u8]) -> Vec<u8>) -> String {
        let mut header = serde_json::json!({"alg": alg, "typ": "JWT"});
        if let Some(k) = kid {
            header["kid"] = k.into();
        }
        let signed = format!("{}.{}", B64.encode(header.to_string()), B64.encode(claims.to_string()));
        format!("{signed}.{}", B64.encode(sign(signed.as_bytes())))
    }

    /// A stub identity provider: serves `set` at /certs (or 500 while `fail`), counting fetches.
    async fn idp(
        set: Arc<std::sync::Mutex<serde_json::Value>>,
        fail: Arc<std::sync::atomic::AtomicBool>,
        fetches: Arc<std::sync::atomic::AtomicUsize>,
    ) -> String {
        use std::sync::atomic::Ordering;
        let app = axum::Router::new().route(
            "/certs",
            axum::routing::get(move || {
                let (set, fail, fetches) = (set.clone(), fail.clone(), fetches.clone());
                async move {
                    fetches.fetch_add(1, Ordering::SeqCst);
                    if fail.load(Ordering::SeqCst) {
                        return (axum::http::StatusCode::INTERNAL_SERVER_ERROR, String::new());
                    }
                    (axum::http::StatusCode::OK, set.lock().unwrap().to_string())
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/certs", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        url
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn jwks_keys_are_found_by_kid_and_follow_rotation() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        crypto();
        let rng = SystemRandom::new();
        let ed = || {
            let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
            signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap()
        };
        let (a, b) = (ed(), ed());
        let ed_jwk = |kid: &str, kp: &signature::Ed25519KeyPair| {
            serde_json::json!({"kty": "OKP", "crv": "Ed25519", "kid": kid, "use": "sig", "alg": "EdDSA",
                "x": B64.encode(kp.public_key().as_ref())})
        };
        let pkcs8 = signature::EcdsaKeyPair::generate_pkcs8(&signature::ECDSA_P256_SHA256_FIXED_SIGNING, &rng).unwrap();
        let ec = signature::EcdsaKeyPair::from_pkcs8(&signature::ECDSA_P256_SHA256_FIXED_SIGNING, pkcs8.as_ref(), &rng)
            .unwrap();
        let point = ec.public_key().as_ref();
        let ec_jwk = serde_json::json!({"kty": "EC", "crv": "P-256", "kid": "c",
            "x": B64.encode(&point[1..33]), "y": B64.encode(&point[33..65])});
        // Keycloak also lists an encryption key, and some providers keys for other algorithms.
        let enc =
            serde_json::json!({"kty": "RSA", "kid": "enc", "use": "enc", "alg": "RSA-OAEP", "n": "AQAB", "e": "AQAB"});
        let ps = serde_json::json!({"kty": "RSA", "kid": "ps", "alg": "PS256", "n": "AQAB", "e": "AQAB"});

        let set = Arc::new(std::sync::Mutex::new(serde_json::json!({"keys": [ed_jwk("a", &a), enc, ps]})));
        let (fail, fetches) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
        let url = idp(set.clone(), fail.clone(), fetches.clone()).await;
        let jwt = Jwt::jwks_with(&url, std::time::Duration::ZERO, std::time::Duration::from_secs(3600))
            .await
            .unwrap()
            .caller_claim(Some("preferred_username".into()));
        let now = now_s();
        let claims = serde_json::json!({"sub": "1b2c-uuid", "preferred_username": "dan", "exp": now + 60,
            "scope": "openid profile deploy"});
        let signed_by = |kp: &signature::Ed25519KeyPair, kid: Option<&str>| {
            token_kid("EdDSA", kid, claims.clone(), |m| kp.sign(m).as_ref().to_vec())
        };

        let c = jwt.verify(&signed_by(&a, Some("a")), now).await.unwrap();
        assert_eq!(c.id, "jwt:dan", "the configured caller claim");
        assert!(c.scopes.has(Scope::Deploy));
        assert!(jwt.verify(&signed_by(&a, None), now).await.is_ok(), "no kid, one EdDSA key");
        assert!(jwt.verify(&signed_by(&b, Some("a")), now).await.unwrap_err().contains("signature"));
        assert!(jwt.verify(&signed_by(&b, Some("b")), now).await.unwrap_err().contains("'b'"));
        let alg_none = token_kid("none", None, claims.clone(), |_| vec![]);
        assert!(jwt.verify(&alg_none, now).await.unwrap_err().contains("RS256, ES256 or EdDSA"));

        // Rotation: b and an ES256 key replace a. A token naming b fetches the set again.
        *set.lock().unwrap() = serde_json::json!({"keys": [ed_jwk("b", &b), ec_jwk]});
        assert!(jwt.verify(&signed_by(&b, Some("b")), now).await.is_ok(), "picked up by the unknown kid");
        assert!(jwt.verify(&signed_by(&a, Some("a")), now).await.is_err(), "a was rotated out");
        let t = token_kid("ES256", Some("c"), claims.clone(), |m| ec.sign(&rng, m).unwrap().as_ref().to_vec());
        assert!(jwt.verify(&t, now).await.is_ok());

        // The provider failing keeps the keys the gateway has.
        fail.store(true, Ordering::SeqCst);
        let KeySource::Jwks(j) = &jwt.keys else { unreachable!() };
        j.refresh(true).await;
        assert!(jwt.verify(&signed_by(&b, Some("b")), now).await.is_ok());
        fail.store(false, Ordering::SeqCst);

        // With the usual 30 s limit, a flood of unknown kids fetches once.
        let limited = Jwt::jwks(&url).await.unwrap();
        let before = fetches.load(Ordering::SeqCst);
        for _ in 0..5 {
            assert!(limited.verify(&signed_by(&a, Some("nope")), now).await.is_err());
        }
        assert_eq!(fetches.load(Ordering::SeqCst), before, "the start-up fetch was under 30 s ago");

        // RSA keys from a JWK's n and e.
        let dir = tempfile::tempdir().unwrap();
        let key = dir.path().join("rsa.pem");
        let ok = std::process::Command::new("openssl")
            .args(["genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048", "-out", key.to_str().unwrap()])
            .output()
            .is_ok_and(|o| o.status.success());
        if ok {
            let signer = JwtSigner::private_key(&std::fs::read_to_string(&key).unwrap()).unwrap();
            let SignKey::Rs256(kp) = &signer.key else { panic!("RSA") };
            let parts = signature::RsaPublicKeyComponents::<Vec<u8>>::from(kp.public());
            let (n, e) = (parts.n, parts.e);
            *set.lock().unwrap() = serde_json::json!({"keys": [{"kty": "RSA", "kid": "r", "alg": "RS256", "use": "sig",
                "n": B64.encode(&n), "e": B64.encode(&e)}]});
            let mut t = signer
                .sign(&Claims { sub: "r".into(), scopes: vec![Scope::Inference], ttl_s: 60, ..Default::default() }, now)
                .unwrap();
            // Put a kid in the header: re-sign by hand.
            let payload = t.split('.').nth(1).unwrap().to_string();
            let h = B64.encode(serde_json::json!({"alg": "RS256", "kid": "r"}).to_string());
            let signed = format!("{h}.{payload}");
            let mut sig = vec![0; kp.public().modulus_len()];
            kp.sign(&signature::RSA_PKCS1_SHA256, &rng, signed.as_bytes(), &mut sig).unwrap();
            t = format!("{signed}.{}", B64.encode(sig));
            assert_eq!(jwt.verify(&t, now).await.unwrap().id, "jwt:", "no preferred_username in this one");
        }
    }

    #[tokio::test]
    async fn jwks_urls() {
        crypto();
        assert!(Jwt::jwks("http://idp.example.com/certs").await.unwrap_err().contains("https"));
        assert!(Jwt::jwks("ftp://idp/certs").await.is_err());
        assert!(Jwt::jwks("not a url").await.is_err());
        // Unreachable at start: the gateway still starts, and refuses JWTs until a fetch works.
        let jwt = Jwt::jwks("http://127.0.0.1:1/certs").await.unwrap();
        let t = token_kid("EdDSA", Some("a"), serde_json::json!({"exp": now_s() + 60}), |_| vec![0; 64]);
        assert!(jwt.verify(&t, now_s()).await.is_err());
    }

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }
}
