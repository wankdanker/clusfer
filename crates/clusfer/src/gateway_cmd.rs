//! `clusfer gateway`.

use clusfer_gateway::{Auth, Config, Gateway, Jwt};
use clyops::Values;

pub async fn run(v: &Values) -> Result<(), String> {
    let auth = if !v.str("CLUSFER_KEYS_FILE").is_empty() {
        let path = v.str("CLUSFER_KEYS_FILE");
        let text = std::fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
        Auth::from_keys_file(&text).map_err(|e| format!("{path}: {e}"))?
    } else if !v.str("CLUSFER_API_KEY").is_empty() {
        Auth::single(v.str("CLUSFER_API_KEY"))
    } else if v.bool("CLUSFER_INSECURE_NO_AUTH") {
        tracing::warn!("accepting requests without an API key (--insecure-no-auth); deployments still need a key");
        Auth::Open
    } else if ["CLUSFER_JWT_PUBLIC_KEY", "CLUSFER_JWT_SECRET_FILE", "CLUSFER_JWT_JWKS_URL"]
        .iter()
        .all(|k| v.str(k).is_empty())
    {
        return Err("set --api-key, --keys-file, a JWT key, or --insecure-no-auth for development".into());
    } else {
        Auth::Open
    };
    let auth = match jwt(v).await? {
        Some(j) => auth.with_jwt(j),
        None => auth,
    };
    let id = match v.str("CLUSFER_GATEWAY_ID") {
        "" => format!("gw-{}", ulid::Ulid::new().to_string().to_lowercase()),
        s => s.to_string(),
    };
    // One subject token (replies.<id>.>) and part of a consumer name.
    if id.is_empty() || id.len() > 128 || !id.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')) {
        return Err(format!("--gateway-id '{id}': use letters, digits, '-' or '_'"));
    }
    let mut cfg = Config::new(id, auth);
    cfg.request_timeout = crate::duration(v, "CLUSFER_REQUEST_TIMEOUT")?;
    cfg.max_queue_age = crate::duration(v, "CLUSFER_MAX_QUEUE_AGE")?;
    cfg.max_body = v.int("CLUSFER_MAX_BODY") as usize;
    cfg.key_max_in_flight = v.int("CLUSFER_KEY_MAX_IN_FLIGHT") as usize;
    cfg.stream_replicas = v.int("CLUSFER_STREAM_REPLICAS") as usize;
    cfg.registry_namespace = v.str("CLUSFER_REGISTRY_NAMESPACE").to_string();
    cfg.registry_buckets = v.str("CLUSFER_REGISTRY_BUCKETS").to_string();
    cfg.affinity = v.str("CLUSFER_AFFINITY") == "on";
    cfg.affinity_wait = crate::duration(v, "CLUSFER_AFFINITY_WAIT")?;
    let metrics_listen = v.str("CLUSFER_METRICS_LISTEN").to_string();
    cfg.metrics_on_api = metrics_listen.is_empty();
    cfg.metrics_token = Some(v.str("CLUSFER_METRICS_TOKEN").to_string()).filter(|t| !t.is_empty());

    let client = crate::connect(v, "gateway").await?;
    let gw = Gateway::start(client, cfg).await.map_err(|e| e.to_string())?;
    let listen = v.str("CLUSFER_LISTEN");
    let listener = tokio::net::TcpListener::bind(listen).await.map_err(|e| format!("listening on {listen}: {e}"))?;
    tracing::info!(%listen, "serving the OpenAI API");
    if !metrics_listen.is_empty() {
        let ml = tokio::net::TcpListener::bind(&metrics_listen)
            .await
            .map_err(|e| format!("metrics listener on {metrics_listen}: {e}"))?;
        tracing::info!(listen = %metrics_listen, "serving metrics");
        let router = gw.metrics_router();
        tokio::spawn(async move {
            if let Err(e) = axum::serve(ml, router).await {
                tracing::warn!(error = %e, "metrics listener stopped");
            }
        });
    }
    axum::serve(listener, gw.router())
        .with_graceful_shutdown(crate::shutdown_signal())
        .await
        .map_err(|e| format!("HTTP server: {e}"))
}

/// The JWT verifier the options ask for, if any.
async fn jwt(v: &Values) -> Result<Option<Jwt>, String> {
    let (public, secret, jwks) =
        (v.str("CLUSFER_JWT_PUBLIC_KEY"), v.str("CLUSFER_JWT_SECRET_FILE"), v.str("CLUSFER_JWT_JWKS_URL"));
    let jwt = match (public, secret, jwks) {
        ("", "", "") => return Ok(None),
        (p, "", "") => {
            let pem = std::fs::read_to_string(p).map_err(|e| format!("reading {p}: {e}"))?;
            Jwt::public_key(&pem).map_err(|e| format!("{p}: {e}"))?
        }
        ("", f, "") => {
            let secret = std::fs::read(f).map_err(|e| format!("reading {f}: {e}"))?;
            Jwt::secret(secret.trim_ascii()).map_err(|e| format!("{f}: {e}"))?
        }
        ("", "", url) => Jwt::jwks(url).await?,
        _ => return Err("give one of --jwt-public-key, --jwt-secret-file and --jwt-jwks-url".into()),
    };
    let opt = |k: &str| Some(v.str(k).to_string()).filter(|s| !s.is_empty());
    Ok(Some(
        jwt.issuer(opt("CLUSFER_JWT_ISSUER"))
            .audience(opt("CLUSFER_JWT_AUDIENCE"))
            .caller_claim(opt("CLUSFER_JWT_CALLER_CLAIM")),
    ))
}
