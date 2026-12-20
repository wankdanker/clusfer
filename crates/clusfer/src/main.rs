//! `clusfer`: worker and gateway in one binary.

mod cli;
mod deploy_cmd;
mod gateway_cmd;
mod status_cmd;
mod worker_cmd;

use clyops::Values;
use std::process::ExitCode;
use std::time::Duration;

fn init_logging(level: &str, format: &str) {
    use tracing_subscriber::EnvFilter;
    let filter = std::env::var("RUST_LOG")
        .ok()
        .and_then(|f| EnvFilter::try_new(f).ok())
        .or_else(|| EnvFilter::try_new(level).ok())
        .unwrap_or_else(|| EnvFilter::new("info"));
    let color = std::io::IsTerminal::is_terminal(&std::io::stderr()) && std::env::var_os("NO_COLOR").is_none();
    let builder = tracing_subscriber::fmt().with_env_filter(filter).with_writer(std::io::stderr).with_ansi(color);
    if format == "json" {
        builder.json().init();
    } else {
        builder.with_target(false).init();
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if matches!(args.as_slice(), [a] if a == "--version" || a == "-V") {
        println!("clusfer {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    let mut cli = cli::build();
    let values = cli.run_with(&args);
    let path = cli.command_path();
    let path: Vec<&str> = path.iter().map(String::as_str).collect();

    match path.as_slice() {
        ["version"] => {
            println!("clusfer {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        ["keys", "add"] => return keys_add(values.str("CLUSFER_KEY_ID"), values.str("CLUSFER_KEY_SCOPES")),
        ["jwt", "keygen"] => return report(jwt_keygen(values.str("CLUSFER_JWT_OUT"))),
        ["jwt", "sign"] => return report(jwt_sign(&values)),
        _ => {}
    }

    // `status` prints for people: only warnings unless a level was asked for.
    let level = match (path.as_slice(), values.str("CLUSFER_LOG_LEVEL")) {
        (["status" | "deploy" | "undeploy" | "deployments" | "workers"], "info") => "warn",
        (_, l) => l,
    };
    init_logging(level, values.str("CLUSFER_LOG_FORMAT"));
    clusfer_worker::install_crypto();
    let runtime = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("Error: cannot start the async runtime: {e}");
            return ExitCode::FAILURE;
        }
    };
    let result = runtime.block_on(async {
        match path.as_slice() {
            ["worker"] => worker_cmd::run(&values).await,
            ["gateway"] => gateway_cmd::run(&values).await,
            ["status"] => status_cmd::run(&values).await,
            ["deploy"] => deploy_cmd::deploy(&values).await,
            ["undeploy"] => deploy_cmd::undeploy(&values).await,
            ["deployments"] => deploy_cmd::list(&values).await,
            ["workers"] => deploy_cmd::workers(&values).await,
            _ => Err(format!("unknown command '{}'; see clusfer --help", path.join(" "))),
        }
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn report(r: Result<(), String>) -> ExitCode {
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `clusfer jwt keygen <out>`: `<out>.key` (mode 600, never overwritten) and `<out>.pub`.
fn jwt_keygen(out: &str) -> Result<(), String> {
    let (private, public) = clusfer_gateway::jwt_keygen()?;
    let (key, pubf) = (format!("{out}.key"), format!("{out}.pub"));
    for f in [&key, &pubf] {
        if std::path::Path::new(f).exists() {
            return Err(format!("{f} exists; not overwriting it"));
        }
    }
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    std::io::Write::write_all(&mut o.open(&key).map_err(|e| format!("{key}: {e}"))?, private.as_bytes())
        .map_err(|e| format!("{key}: {e}"))?;
    std::fs::write(&pubf, public).map_err(|e| format!("{pubf}: {e}"))?;
    println!("private key: {key}  (signs tokens: keep it secret, off the gateway)");
    println!("public key:  {pubf}  (the gateway's --jwt-public-key / CLUSFER_JWT_PUBLIC_KEY)");
    println!("Make a token: clusfer jwt sign --key {key} --sub <who> --scopes inference");
    Ok(())
}

/// `clusfer jwt sign`: print a token for the gateway.
fn jwt_sign(v: &clyops::Values) -> Result<(), String> {
    let signer = match (v.str("CLUSFER_JWT_SIGNING_KEY"), v.str("CLUSFER_JWT_SECRET_FILE")) {
        ("", "") => return Err("give --key (a private key) or --secret-file (HS256)".into()),
        (k, "") => {
            let pem = std::fs::read_to_string(k).map_err(|e| format!("reading {k}: {e}"))?;
            clusfer_gateway::JwtSigner::private_key(&pem).map_err(|e| format!("{k}: {e}"))?
        }
        ("", f) => {
            let secret = std::fs::read(f).map_err(|e| format!("reading {f}: {e}"))?;
            clusfer_gateway::JwtSigner::secret(secret.trim_ascii()).map_err(|e| format!("{f}: {e}"))?
        }
        _ => return Err("give --key or --secret-file, not both".into()),
    };
    let sub = v.str("CLUSFER_JWT_SUBJECT").trim();
    if sub.is_empty() {
        return Err("give --sub: who the token is for".into());
    }
    let mut scopes = Vec::new();
    for name in v.str("CLUSFER_JWT_SCOPES").split([',', ' ']).filter(|s| !s.is_empty()) {
        scopes.push(clusfer_gateway::Scope::parse(name).ok_or(format!("unknown scope '{name}' (inference, deploy)"))?);
    }
    if scopes.is_empty() {
        return Err("give --scopes: inference, deploy, or both".into());
    }
    let ttl = duration(v, "CLUSFER_JWT_TTL")?.as_secs();
    if ttl == 0 {
        return Err("--ttl must be at least a second".into());
    }
    let opt = |k: &str| Some(v.str(k).to_string()).filter(|s| !s.is_empty());
    let claims = clusfer_gateway::Claims {
        sub: sub.to_string(),
        scopes,
        ttl_s: ttl,
        issuer: opt("CLUSFER_JWT_ISSUER"),
        audience: opt("CLUSFER_JWT_AUDIENCE"),
    };
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?.as_secs();
    println!("{}", signer.sign(&claims, now)?);
    Ok(())
}

fn keys_add(id: &str, scopes: &str) -> ExitCode {
    use rand::RngExt;
    let list: Vec<&str> = scopes.split([',', ' ']).filter(|s| !s.is_empty()).collect();
    if let Some(bad) = list.iter().find(|s| clusfer_gateway::Scope::parse(s).is_none()) {
        eprintln!("Error: unknown scope '{bad}' (inference, deploy)");
        return ExitCode::FAILURE;
    }
    let scopes = match list.as_slice() {
        [] | ["inference"] => String::new(),
        l => format!(" {}", l.join(",")),
    };
    let mut bytes = [0u8; 24];
    rand::rng().fill(&mut bytes);
    let key = format!("clusfer-{}", bytes.iter().map(|b| format!("{b:02x}")).collect::<String>());
    println!("key:  {key}");
    println!("line: {id} = {}{scopes}", clusfer_gateway::hash_key(&key));
    println!("Add the line to the gateway's keys file; give the key to the consumer. It is not stored anywhere.");
    ExitCode::SUCCESS
}

/// Connect to NATS with the shared options.
pub async fn connect(v: &Values, role: &str) -> Result<async_nats::Client, String> {
    let mut options = lictor_store_nats::cli::options(v, "CLUSFER", Some(format!("clusfer {role} {}", hostname())));
    options.retry_on_initial_connect = role == "worker";
    let store = lictor_store_nats::NatsStore::connect(&options)
        .await
        .map_err(|e| format!("connecting to NATS ({}): {e}", options.servers.join(",")))?;
    Ok(store.client().clone())
}

pub fn hostname() -> String {
    gethostname::gethostname().to_string_lossy().trim().to_string()
}

/// The registry settings shared by every command.
pub fn registry_settings(v: &Values) -> clusfer_worker::announce::RegistrySettings {
    clusfer_worker::announce::RegistrySettings {
        namespace: v.str("CLUSFER_REGISTRY_NAMESPACE").to_string(),
        region: match v.str("CLUSFER_REGION") {
            "" => "dc1".to_string(),
            r => r.to_string(),
        },
        bucket_prefix: v.str("CLUSFER_REGISTRY_BUCKETS").to_string(),
        replicas: v.int("CLUSFER_STREAM_REPLICAS") as usize,
    }
}

/// `300s`, `5m`, `1h`, `250ms`, or plain seconds.
pub fn duration(v: &Values, var: &str) -> Result<Duration, String> {
    let s = v.str(var).trim();
    let (num, mult_ms) = if let Some(n) = s.strip_suffix("ms") {
        (n, 1)
    } else if let Some(n) = s.strip_suffix('s') {
        (n, 1000)
    } else if let Some(n) = s.strip_suffix('m') {
        (n, 60_000)
    } else if let Some(n) = s.strip_suffix('h') {
        (n, 3_600_000)
    } else {
        (s, 1000)
    };
    num.trim()
        .parse::<u64>()
        .map(|n| Duration::from_millis(n * mult_ms))
        .map_err(|_| format!("{var}: bad duration '{s}'"))
}

/// Resolves on SIGINT or SIGTERM.
pub async fn shutdown_signal() {
    let ctrl_c = tokio::signal::ctrl_c();
    #[cfg(unix)]
    {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("signal");
        tokio::select! {
            _ = ctrl_c => {}
            _ = term.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = ctrl_c.await;
    }
}
