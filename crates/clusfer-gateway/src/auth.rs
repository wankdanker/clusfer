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
    pub fn check(&self, headers: &HeaderMap, scope: Scope) -> Result<Caller, Denied> {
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
                    jwt.verify(token, now_s()).map_err(Denied::Unauthenticated)?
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

/// How the gateway checks a JWT's signature.
enum JwtKey {
    Hs256(ring::hmac::Key),
    Rs256(Vec<u8>),
    Es256(Vec<u8>),
    EdDsa(Vec<u8>),
}

/// Verifies JWTs from an identity provider (or a script holding the secret).
///
/// Accepted: `exp` in the future (required), `nbf` passed, `iss` and `aud` matching when
/// configured. Scopes come from `scope` (space-separated, as OAuth issues them) or `scp`;
/// names other than `inference` and `deploy` are ignored. The caller's id is `jwt:<sub>`.
pub struct Jwt {
    key: JwtKey,
    issuer: Option<String>,
    audience: Option<String>,
}

impl std::fmt::Debug for Jwt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Jwt").field("alg", &self.alg()).field("issuer", &self.issuer).finish()
    }
}

/// Clock skew allowed on `exp` and `nbf`.
const LEEWAY_S: u64 = 30;

impl Jwt {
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
        Ok(Jwt { key, issuer: None, audience: None })
    }

    /// A shared secret (HS256), at least 32 bytes.
    pub fn secret(secret: &[u8]) -> Result<Jwt, String> {
        if secret.len() < 32 {
            return Err("an HS256 secret needs at least 32 bytes".into());
        }
        Ok(Jwt {
            key: JwtKey::Hs256(ring::hmac::Key::new(ring::hmac::HMAC_SHA256, secret)),
            issuer: None,
            audience: None,
        })
    }

    pub fn issuer(mut self, iss: Option<String>) -> Jwt {
        self.issuer = iss.filter(|s| !s.is_empty());
        self
    }

    pub fn audience(mut self, aud: Option<String>) -> Jwt {
        self.audience = aud.filter(|s| !s.is_empty());
        self
    }

    fn alg(&self) -> &'static str {
        match self.key {
            JwtKey::Hs256(_) => "HS256",
            JwtKey::Rs256(_) => "RS256",
            JwtKey::Es256(_) => "ES256",
            JwtKey::EdDsa(_) => "EdDSA",
        }
    }

    pub fn verify(&self, token: &str, now: u64) -> Result<Caller, String> {
        let mut parts = token.split('.');
        let (Some(h), Some(p), Some(s), None) = (parts.next(), parts.next(), parts.next(), parts.next()) else {
            return Err("malformed token".into());
        };
        let decode = |x: &str| B64.decode(x).map_err(|_| "malformed token".to_string());
        let header: serde_json::Value = serde_json::from_slice(&decode(h)?).map_err(|_| "malformed token")?;
        if header["alg"].as_str() != Some(self.alg()) {
            return Err(format!("the token must be signed with {}", self.alg()));
        }
        let signed = &token.as_bytes()[..h.len() + 1 + p.len()];
        let sig = decode(s)?;
        let ok = match &self.key {
            JwtKey::Hs256(k) => ring::hmac::verify(k, signed, &sig).is_ok(),
            JwtKey::Rs256(k) => {
                UnparsedPublicKey::new(&signature::RSA_PKCS1_2048_8192_SHA256, k).verify(signed, &sig).is_ok()
            }
            JwtKey::Es256(k) => {
                UnparsedPublicKey::new(&signature::ECDSA_P256_SHA256_FIXED, k).verify(signed, &sig).is_ok()
            }
            JwtKey::EdDsa(k) => UnparsedPublicKey::new(&signature::ED25519, k).verify(signed, &sig).is_ok(),
        };
        if !ok {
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
        let sub = c["sub"].as_str().unwrap_or("").chars().take(128).collect::<String>();
        Ok(Caller { id: format!("jwt:{sub}"), scopes: Scopes::of(&scopes) })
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
        let ok = |k: &str, s| auth.check(&bearer(k), s).map(|c| c.id);
        assert_eq!(ok("app", Scope::Inference), Ok("vidx".into()));
        assert_eq!(ok("app", Scope::Deploy), Err(Denied::Forbidden(Scope::Deploy)));
        assert_eq!(ok("ops", Scope::Deploy), Ok("ops".into()));
        assert_eq!(ok("ops", Scope::Inference), Err(Denied::Forbidden(Scope::Inference)));
        assert_eq!(ok("both", Scope::Deploy), Ok("admin".into()));
        assert!(matches!(ok("nope", Scope::Inference), Err(Denied::Unauthenticated(_))));
        assert!(matches!(auth.check(&HeaderMap::new(), Scope::Inference), Err(Denied::Unauthenticated(_))));
        assert!(Auth::from_keys_file(&format!("x = {a} admin")).unwrap_err().contains("unknown scope"));
        assert!(Auth::from_keys_file("x = short").is_err());
        assert!(Auth::from_keys_file("# nothing").is_err());
        assert_eq!(Auth::single("k").check(&bearer("k"), Scope::Deploy).unwrap().id, "default");
    }

    #[test]
    fn open_access_never_deploys() {
        assert_eq!(Auth::Open.check(&HeaderMap::new(), Scope::Inference).unwrap().id, "");
        assert_eq!(Auth::Open.check(&HeaderMap::new(), Scope::Deploy), Err(Denied::Forbidden(Scope::Deploy)));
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
        let c = jwt.verify(&token("HS256", good.clone(), sign), now).unwrap();
        assert_eq!(c.id, "jwt:ci");
        assert!(c.scopes.has(Scope::Deploy) && !c.scopes.has(Scope::Inference));
        let with = |k: &str, v: serde_json::Value| {
            let mut c = good.clone();
            c[k] = v;
            jwt.verify(&token("HS256", c, sign), now)
        };
        assert!(with("exp", (now - 100).into()).unwrap_err().contains("expired"));
        assert!(with("nbf", (now + 100).into()).unwrap_err().contains("not valid yet"));
        assert!(with("iss", "other".into()).unwrap_err().contains("issuer"));
        assert!(with("aud", "other".into()).unwrap_err().contains("audience"));
        assert!(with("scp", serde_json::json!(["inference"])).unwrap().scopes.has(Scope::Deploy), "scope wins");
        let mut no_exp = good.clone();
        no_exp.as_object_mut().unwrap().remove("exp");
        assert!(jwt.verify(&token("HS256", no_exp, sign), now).unwrap_err().contains("expiry"));
        let forged = token("HS256", good.clone(), |m| {
            ring::hmac::sign(&ring::hmac::Key::new(ring::hmac::HMAC_SHA256, b"another secret, 32 bytes long!!!"), m)
                .as_ref()
                .to_vec()
        });
        assert!(jwt.verify(&forged, now).unwrap_err().contains("signature"));
        assert!(jwt.verify(&token("none", good, |_| vec![]), now).unwrap_err().contains("HS256"));
        assert!(Jwt::secret(b"short").is_err());

        // Through Auth: a JWT next to keys.
        let auth = Auth::Open.with_jwt(Jwt::secret(secret).unwrap());
        let t = token("HS256", serde_json::json!({"sub": "app", "exp": now_s() + 60, "scope": "inference"}), sign);
        assert_eq!(auth.check(&bearer(&t), Scope::Inference).unwrap().id, "jwt:app");
        assert_eq!(auth.check(&bearer(&t), Scope::Deploy), Err(Denied::Forbidden(Scope::Deploy)));
        assert!(matches!(auth.check(&HeaderMap::new(), Scope::Inference), Err(Denied::Unauthenticated(_))));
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
        assert!(jwt.verify(&t, now).unwrap().scopes.has(Scope::Deploy));

        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let kp = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let mut der = hex("302a300506032b6570032100");
        der.extend_from_slice(kp.public_key().as_ref());
        let jwt = Jwt::public_key(&pem(&der)).unwrap();
        let t = token("EdDSA", claims.clone(), |m| kp.sign(m).as_ref().to_vec());
        assert_eq!(jwt.verify(&t, now).unwrap().id, "jwt:ops");
        let mut bad = t.clone();
        bad.pop();
        bad.push(if t.ends_with('A') { 'B' } else { 'A' });
        assert!(jwt.verify(&bad, now).is_err());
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
        assert!(jwt.verify(&t, now).unwrap().scopes.has(Scope::Inference));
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
        let c = jwt.verify(&t, now + 10).unwrap();
        assert_eq!(c.id, "jwt:ci");
        assert!(c.scopes.has(Scope::Deploy) && !c.scopes.has(Scope::Inference));
        assert!(jwt.verify(&t, now + 3600 + 31).unwrap_err().contains("expired"));
        let other = Jwt::public_key(&jwt_keygen().unwrap().1).unwrap();
        assert!(other.verify(&t, now).unwrap_err().contains("signature"), "another key pair");

        // HS256 with the gateway's secret.
        let secret = b"0123456789abcdef0123456789abcdef";
        let t = JwtSigner::secret(secret).unwrap().sign(&Claims { scopes: vec![], ..claims.clone() }, now).unwrap();
        let c = Jwt::secret(secret).unwrap().verify(&t, now).unwrap();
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
                Jwt::public_key(&public).unwrap().verify(&t, now_s()).unwrap().scopes.has(Scope::Inference),
                "{alg}"
            );
        }
    }

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }
}
