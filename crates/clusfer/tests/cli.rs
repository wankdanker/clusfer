//! The `clusfer` binary as people run it: arguments, configuration sources, NATS
//! authentication and TLS, and a gateway and worker serving a request together.
//!
//! Tests that need `nats-server` skip when it is missing, unless `CLUSFER_REQUIRE_NATS=1`.
//! TLS tests also need `openssl`.

use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_clusfer");

/// `clusfer <args>` with no `CLUSFER_*` variables from the test's environment.
fn cmd(args: &[&str]) -> Command {
    let mut c = Command::new(BIN);
    c.args(args);
    for (k, _) in std::env::vars() {
        if k.starts_with("CLUSFER_") {
            c.env_remove(k);
        }
    }
    c.env("RUST_LOG", "warn").stdin(Stdio::null());
    c
}

fn run(args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut c = cmd(args);
    c.envs(env.iter().copied());
    c.output().expect("run clusfer")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

/// Fails with `want` in stderr (or stdout, where CLYOPS prints usage errors).
#[track_caller]
fn fails_with(o: &Output, want: &str) {
    let all = format!("{}{}", stdout(o), stderr(o));
    assert!(!o.status.success(), "expected failure, got success: {all}");
    assert!(all.contains(want), "expected '{want}' in:\n{all}");
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn nats_bin() -> Option<PathBuf> {
    let found = std::env::var_os("NATS_SERVER_BIN").map(PathBuf::from).or_else(|| {
        std::env::split_paths(&std::env::var_os("PATH")?).map(|d| d.join("nats-server")).find(|p| p.is_file())
    });
    if found.is_none() {
        assert!(
            std::env::var("CLUSFER_REQUIRE_NATS").is_err(),
            "nats-server is required (CLUSFER_REQUIRE_NATS is set)"
        );
        eprintln!("skipping: nats-server not on PATH");
    }
    found
}

/// A `nats-server` started from a config file, killed on drop. Its log goes to a file.
struct Nats {
    child: Child,
    port: u16,
    dir: tempfile::TempDir,
}

impl Nats {
    /// Start with `extra` config (auth, TLS) added to a JetStream config on a free port.
    fn start(bin: &Path, extra: &str) -> Nats {
        Nats::with_config(bin, &[], |port, dir| {
            format!("listen: 127.0.0.1:{port}\njetstream {{ store_dir: \"{}\" }}\n{extra}\n", dir.join("js").display())
        })
    }

    /// Start with the config `make(port, dir)` returns, and `env` for its `$VARIABLES`.
    fn with_config(bin: &Path, env: &[(&str, &str)], make: impl FnOnce(u16, &Path) -> String) -> Nats {
        let dir = tempfile::tempdir().unwrap();
        let port = free_port();
        let conf = dir.path().join("nats.conf");
        std::fs::write(&conf, make(port, dir.path())).unwrap();
        let log = std::fs::File::create(dir.path().join("nats.log")).unwrap();
        let child = Command::new(bin)
            .arg("-c")
            .arg(&conf)
            .envs(env.iter().copied())
            .stdout(Stdio::null())
            .stderr(log)
            .spawn()
            .expect("spawn nats-server");
        let deadline = Instant::now() + Duration::from_secs(10);
        while std::net::TcpStream::connect(("127.0.0.1", port)).is_err() {
            assert!(Instant::now() < deadline, "nats-server did not start");
            std::thread::sleep(Duration::from_millis(20));
        }
        Nats { child, port, dir }
    }

    fn log(&self) -> String {
        std::fs::read_to_string(self.dir.path().join("nats.log")).unwrap_or_default()
    }

    fn url(&self) -> String {
        format!("nats://127.0.0.1:{}", self.port)
    }
}

impl Drop for Nats {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A long-running `clusfer` process, killed on drop unless stopped.
struct Proc(Option<Child>);

impl Proc {
    fn spawn(args: &[&str], env: &[(&str, &str)]) -> Proc {
        let mut c = cmd(args);
        c.envs(env.iter().copied()).env("RUST_LOG", "info").stdout(Stdio::null()).stderr(Stdio::piped());
        Proc(Some(c.spawn().expect("spawn clusfer")))
    }

    /// SIGTERM, then the exit status and stderr.
    #[cfg(unix)]
    fn terminate(mut self) -> (std::process::ExitStatus, String) {
        let child = self.0.take().unwrap();
        // SAFETY: kill(2) on our own child's pid.
        unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
        let out = child.wait_with_output().unwrap();
        (out.status, String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

impl Drop for Proc {
    fn drop(&mut self) {
        if let Some(c) = &mut self.0 {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

#[test]
fn version_and_keys() {
    let v = format!("clusfer {}\n", env!("CARGO_PKG_VERSION"));
    assert_eq!(stdout(&run(&["--version"], &[])), v);
    assert_eq!(stdout(&run(&["version"], &[])), v);

    let o = run(&["keys", "add", "vidx-prod"], &[]);
    assert!(o.status.success());
    let out = stdout(&o);
    let key = out.lines().find_map(|l| l.strip_prefix("key:  ")).expect("key line");
    let line = out.lines().find_map(|l| l.strip_prefix("line: ")).expect("keys-file line");
    assert!(key.starts_with("clusfer-") && key.len() == "clusfer-".len() + 48, "{key}");
    let (id, hash) = line.split_once(" = ").unwrap();
    assert_eq!(id, "vidx-prod");
    assert_eq!(hash, clusfer_gateway::hash_key(key));
    // Every key is new.
    assert_ne!(stdout(&run(&["keys", "add", "x"], &[])), stdout(&run(&["keys", "add", "x"], &[])));
}

#[test]
fn bad_arguments_are_refused_before_anything_starts() {
    fails_with(&run(&["--no-such-flag"], &[]), "no-such-flag");
    fails_with(&run(&["worker", "--accel", "tpu"], &[]), "tpu");
    fails_with(&run(&["gateway", "--max-body", "12"], &[]), "max-body");
    fails_with(&run(&["gateway", "--log-format", "xml"], &[]), "xml");
    fails_with(&run(&["gateway", "--config", "/nonexistent/clusfer.conf"], &[]), "clusfer.conf");
    fails_with(&run(&["gateway", "--keys-file", "/nonexistent/keys.txt"], &[]), "keys.txt");
    fails_with(&run(&["status", "--nats-tls-cert", "/etc/hostname"], &[]), "nats-tls-key");
}

#[test]
fn gateway_configuration_errors() {
    fails_with(&run(&["gateway"], &[]), "set --api-key, --keys-file, a JWT key, or --insecure-no-auth");
    fails_with(&run(&["gateway", "--jwt-public-key", "/etc/hostname"], &[]), "PEM public key");
    fails_with(&run(&["gateway", "--jwt-jwks-url", "http://idp.example.com/certs"], &[]), "use https");
    fails_with(
        &run(&["gateway", "--jwt-jwks-url", "https://idp/certs", "--jwt-secret-file", "/etc/hostname"], &[]),
        "give one of",
    );
    let dir = tempfile::tempdir().unwrap();
    let keys = dir.path().join("keys.txt");
    std::fs::write(&keys, "not a keys line\n").unwrap();
    fails_with(&run(&["gateway", "--keys-file", keys.to_str().unwrap()], &[]), "keys.txt");
    let key = [("CLUSFER_API_KEY", "k")];
    fails_with(&run(&["gateway", "--gateway-id", "gw one"], &key), "--gateway-id 'gw one'");
    fails_with(&run(&["gateway", "--request-timeout", "soon"], &key), "CLUSFER_REQUEST_TIMEOUT: bad duration 'soon'");
    fails_with(&run(&["gateway", "--affinity-wait", "1d"], &key), "CLUSFER_AFFINITY_WAIT");
}

#[test]
fn worker_configuration_errors() {
    fails_with(&run(&["worker"], &[]), "no model to serve");
    fails_with(&run(&["worker", "--managed"], &[]), "--managed-sources");
    fails_with(&run(&["worker", "--managed", "--managed-sources", "*", "--managed-engines", "remote"], &[]), "remote");
    fails_with(&run(&["worker", "--managed", "--managed-sources", "*", "--label", "bad label"], &[]), "bad label");
    fails_with(&run(&["worker", "--model", "tiny=x,engine=bogus"], &[]), "bogus");
    // CLUSFER_MODEL holds several models separated by ';', each checked.
    fails_with(
        &run(&["worker"], &[("CLUSFER_MODEL", "a=org/a-GGUF:Q4_0; b=org/b-GGUF:Q4_0,replicas=lots")]),
        "replicas",
    );
    fails_with(&run(&["worker", "--accel", "cpu", "--model", "big=org/big,engine=vllm,url=http://x"], &[]), "big");
}

/// `--install-only` installs what the models need and exits: nothing for an external engine.
#[test]
fn install_only_exits_after_installing() {
    let dir = tempfile::tempdir().unwrap();
    let o = run(
        &[
            "worker",
            "--install-only",
            "--accel",
            "cpu",
            "--data-dir",
            dir.path().to_str().unwrap(),
            "--model",
            "ext,engine=external,url=http://127.0.0.1:9,slots=1",
        ],
        &[("RUST_LOG", "info")],
    );
    assert!(o.status.success(), "{}", stderr(&o));
    assert!(stderr(&o).contains("engines installed"), "{}", stderr(&o));
}

/// Flags win over the config file, which wins over the environment (the CLYOPS rule).
#[test]
fn configuration_precedence() {
    let dir = tempfile::tempdir().unwrap();
    let conf = dir.path().join("clusfer.conf");
    std::fs::write(&conf, "# comment\napi-key = k\ngateway-id = from config\n").unwrap();
    let c = conf.to_str().unwrap();
    let env = [("CLUSFER_GATEWAY_ID", "from env"), ("CLUSFER_API_KEY", "k")];
    fails_with(&run(&["gateway"], &env), "'from env'");
    fails_with(&run(&["gateway", "--config", c], &env), "'from config'");
    fails_with(&run(&["gateway", "--config", c, "--gateway-id", "from flag"], &env), "'from flag'");
    // CLUSFER_CONFIG names the file too.
    fails_with(&run(&["gateway"], &[("CLUSFER_CONFIG", c)]), "'from config'");
}

#[test]
fn status_needs_a_reachable_nats() {
    let url = format!("nats://127.0.0.1:{}", free_port());
    fails_with(&run(&["status", "--nats-url", &url], &[]), "connecting to NATS");
}

/// Connected: whatever happens next is not a connection failure.
#[track_caller]
fn connected(o: &Output) {
    assert!(!stderr(o).contains("connecting to NATS"), "{}", stderr(o));
}

#[test]
fn nats_user_and_password() {
    let Some(bin) = nats_bin() else { return };
    let nats = Nats::start(&bin, r#"authorization { users = [ { user: ops, password: s3cret } ] }"#);
    let url = nats.url();
    fails_with(&run(&["status", "--nats-url", &url], &[]), "connecting to NATS");
    fails_with(
        &run(&["status", "--nats-url", &url, "--nats-user", "ops", "--nats-password", "wrong"], &[]),
        "connecting to NATS",
    );
    connected(&run(&["status", "--nats-url", &url, "--nats-user", "ops", "--nats-password", "s3cret"], &[]));
    // From the environment, as a container would set it.
    connected(&run(
        &["status"],
        &[("CLUSFER_NATS_URL", &url), ("CLUSFER_NATS_USER", "ops"), ("CLUSFER_NATS_PASSWORD", "s3cret")],
    ));
    // The password is a secret: help never prints a value for it.
    let help = run(&["status", "--help"], &[("CLUSFER_NATS_PASSWORD", "s3cret")]);
    assert!(!stdout(&help).contains("s3cret") && !stderr(&help).contains("s3cret"));
}

#[test]
fn nats_token() {
    let Some(bin) = nats_bin() else { return };
    let nats = Nats::start(&bin, "authorization { token: t0ken }");
    let url = nats.url();
    fails_with(&run(&["status", "--nats-url", &url, "--nats-token", "nope"], &[]), "connecting to NATS");
    connected(&run(&["status", "--nats-url", &url, "--nats-token", "t0ken"], &[]));
}

/// A CA, a server certificate for 127.0.0.1 and a client certificate, made with openssl.
struct Certs {
    dir: tempfile::TempDir,
}

impl Certs {
    fn make() -> Option<Certs> {
        if Command::new("openssl").arg("version").output().is_err() {
            eprintln!("skipping: openssl not found");
            return None;
        }
        let dir = tempfile::tempdir().unwrap();
        let ssl = |args: &[&str]| {
            let o = Command::new("openssl").args(args).current_dir(dir.path()).output().unwrap();
            assert!(o.status.success(), "openssl {args:?}: {}", String::from_utf8_lossy(&o.stderr));
        };
        ssl(&[
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=test-ca",
            "-keyout",
            "ca.key",
            "-out",
            "ca.crt",
        ]);
        std::fs::write(dir.path().join("server.ext"), "subjectAltName=IP:127.0.0.1,DNS:localhost\n").unwrap();
        std::fs::write(dir.path().join("client.ext"), "extendedKeyUsage=clientAuth\n").unwrap();
        for who in ["server", "client"] {
            let (key, csr, crt, ext) =
                (format!("{who}.key"), format!("{who}.csr"), format!("{who}.crt"), format!("{who}.ext"));
            ssl(&[
                "req",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-subj",
                &format!("/CN={who}"),
                "-keyout",
                &key,
                "-out",
                &csr,
            ]);
            ssl(&[
                "x509",
                "-req",
                "-in",
                &csr,
                "-CA",
                "ca.crt",
                "-CAkey",
                "ca.key",
                "-CAcreateserial",
                "-days",
                "1",
                "-extfile",
                &ext,
                "-out",
                &crt,
            ]);
        }
        // A second CA the server doesn't trust.
        ssl(&[
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=other-ca",
            "-keyout",
            "other.key",
            "-out",
            "other.crt",
        ]);
        Some(Certs { dir })
    }

    fn path(&self, f: &str) -> String {
        self.dir.path().join(f).display().to_string()
    }

    fn server_tls(&self, verify: bool) -> String {
        format!(
            "tls {{ cert_file: \"{}\", key_file: \"{}\", ca_file: \"{}\", verify: {verify} }}",
            self.path("server.crt"),
            self.path("server.key"),
            self.path("ca.crt")
        )
    }
}

#[test]
fn nats_tls() {
    let Some(bin) = nats_bin() else { return };
    let Some(certs) = Certs::make() else { return };
    let nats = Nats::start(&bin, &certs.server_tls(false));
    let url = format!("tls://127.0.0.1:{}", nats.port);
    let (ca, other) = (certs.path("ca.crt"), certs.path("other.crt"));
    // The server's certificate is checked against the CA given.
    fails_with(&run(&["status", "--nats-url", &url], &[]), "connecting to NATS");
    fails_with(&run(&["status", "--nats-url", &url, "--nats-tls-ca", &other], &[]), "connecting to NATS");
    connected(&run(&["status", "--nats-url", &url, "--nats-tls-ca", &ca], &[]));
    connected(&run(&["status", "--nats-url", &nats.url(), "--nats-tls-required", "--nats-tls-ca", &ca], &[]));
}

#[test]
fn nats_mutual_tls() {
    let Some(bin) = nats_bin() else { return };
    let Some(certs) = Certs::make() else { return };
    let nats = Nats::start(&bin, &certs.server_tls(true));
    let url = format!("tls://127.0.0.1:{}", nats.port);
    let ca = certs.path("ca.crt");
    // No client certificate, or one from a CA the server doesn't trust: refused.
    fails_with(&run(&["status", "--nats-url", &url, "--nats-tls-ca", &ca], &[]), "connecting to NATS");
    let (cert, key) = (certs.path("other.crt"), certs.path("other.key"));
    fails_with(
        &run(
            &["status", "--nats-url", &url, "--nats-tls-ca", &ca, "--nats-tls-cert", &cert, "--nats-tls-key", &key],
            &[],
        ),
        "connecting to NATS",
    );
    let (cert, key) = (certs.path("client.crt"), certs.path("client.key"));
    connected(&run(
        &["status", "--nats-url", &url, "--nats-tls-ca", &ca, "--nats-tls-cert", &cert, "--nats-tls-key", &key],
        &[],
    ));
}

/// A tiny OpenAI-style engine for the worker to run as `engine=external`, taking `delay`
/// per answer.
async fn engine(delay: Duration) -> String {
    use axum::routing::{get, post};
    async fn chat(
        axum::extract::State(delay): axum::extract::State<Duration>,
        body: axum::body::Bytes,
    ) -> axum::Json<Value> {
        tokio::time::sleep(delay).await;
        let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        axum::Json(json!({
            "object": "chat.completion",
            "model": req["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
        }))
    }
    let app = axum::Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/health", get(|| async { "ok" }))
        .layer(axum::extract::DefaultBodyLimit::disable())
        .with_state(delay);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    url
}

async fn wait_until<F: std::future::Future<Output = bool>>(what: &str, mut f: impl FnMut() -> F) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !f().await {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

async fn get_text(url: &str, token: Option<&str>) -> (u16, String) {
    let mut req = reqwest::Client::new().get(url);
    if let Some(t) = token {
        req = req.bearer_auth(t);
    }
    match req.send().await {
        Ok(r) => (r.status().as_u16(), r.text().await.unwrap_or_default()),
        Err(_) => (0, String::new()),
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_gateway_and_a_worker_serve_a_request() {
    clusfer_worker::install_crypto();
    let Some(bin) = nats_bin() else { return };
    let nats = Nats::start(&bin, "");
    let url = nats.url();
    let engine = engine(Duration::ZERO).await;
    let data = tempfile::tempdir().unwrap();
    let (api, gw_metrics, w_metrics) = (free_port(), free_port(), free_port());
    let (api_addr, gm_addr, wm_addr) =
        (format!("127.0.0.1:{api}"), format!("127.0.0.1:{gw_metrics}"), format!("127.0.0.1:{w_metrics}"));

    // Status before any worker has registered.
    let o = run(&["status", "--nats-url", &url], &[]);
    connected(&o);

    let model = format!("echo,engine=external,url={engine},slots=2,endpoints=chat");
    let worker = Proc::spawn(
        &[
            "worker",
            "--nats-url",
            &url,
            "--model",
            &model,
            "--name",
            "box-1",
            "--region",
            "home",
            "--data-dir",
            data.path().to_str().unwrap(),
            "--accel",
            "cpu",
            "--metrics-listen",
            &wm_addr,
            "--metrics-token",
            "wt",
            "--drain-timeout",
            "5s",
        ],
        &[],
    );
    let gateway = Proc::spawn(
        &[
            "gateway",
            "--nats-url",
            &url,
            "--api-key",
            "k",
            "--listen",
            &api_addr,
            "--gateway-id",
            "gw-cli",
            "--metrics-listen",
            &gm_addr,
            "--metrics-token",
            "gt",
            "--log-format",
            "json",
        ],
        &[],
    );
    let base = format!("http://{api_addr}");
    let http = reqwest::Client::new();
    wait_until("the model to be listed", || {
        let http = http.clone();
        let base = base.clone();
        async move {
            let Ok(r) = http.get(format!("{base}/v1/models")).bearer_auth("k").send().await else { return false };
            r.json::<Value>()
                .await
                .is_ok_and(|v| v["data"].as_array().is_some_and(|d| d.iter().any(|m| m["id"] == "echo")))
        }
    })
    .await;

    // The worker may still be starting its pull loop: retry until it answers.
    let deadline = Instant::now() + Duration::from_secs(30);
    let (by, body) = loop {
        let r = http
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth("k")
            .json(&json!({"model": "echo", "messages": [{"role": "user", "content": "ping"}]}))
            .send()
            .await
            .unwrap();
        if r.status() == 200 {
            break (r.headers()["x-clusfer-worker"].to_str().unwrap().to_string(), r.json::<Value>().await.unwrap());
        }
        assert!(Instant::now() < deadline, "no answer: {}", r.status());
        tokio::time::sleep(Duration::from_millis(200)).await;
    };
    assert_eq!(by, "box-1/echo/0");
    assert_eq!(body["choices"][0]["message"]["content"], "pong");

    // Metrics: on their own listeners only, behind their tokens.
    assert_eq!(get_text(&format!("{base}/metrics"), None).await.0, 404);
    assert_eq!(get_text(&format!("http://{gm_addr}/metrics"), None).await.0, 401);
    let (code, text) = get_text(&format!("http://{gm_addr}/metrics"), Some("gt")).await;
    assert_eq!(code, 200);
    assert!(text.contains("clusfer_request_duration_seconds_count{model=\"echo\""), "{text}");
    assert_eq!(get_text(&format!("http://{wm_addr}/metrics"), Some("gt")).await.0, 401);
    let (code, text) = get_text(&format!("http://{wm_addr}/metrics"), Some("wt")).await;
    assert_eq!(code, 200);
    assert!(
        text.contains("clusfer_worker_jobs_total{instance=\"box-1/echo/0\",model=\"echo\",result=\"2xx\"} 1"),
        "{text}"
    );

    // Status, as tables and as JSON.
    let o = run(&["status", "--nats-url", &url], &[]);
    assert!(o.status.success(), "{}", stderr(&o));
    let out = stdout(&o);
    assert!(out.lines().any(|l| l.starts_with("echo") && l.contains("1/1")), "{out}");
    assert!(out.lines().any(|l| l.starts_with("box-1/echo/0") && l.contains("passing") && l.contains("home")), "{out}");
    let o = run(&["status", "--json"], &[("CLUSFER_NATS_URL", &url)]);
    let j: Value = serde_json::from_slice(&o.stdout).expect("status --json");
    assert_eq!(j["models"][0]["model"], "echo");
    assert_eq!(j["models"][0]["queue"]["waiting"], 0);
    assert_eq!(j["instances"][0]["metadata"]["worker"], "box-1/echo/0");

    // SIGTERM: both stop cleanly, and the worker leaves the registry.
    let (status, log) = worker.terminate();
    assert!(status.success(), "worker exit {status}: {log}");
    assert!(log.contains("shutting down"), "{log}");
    wait_until("the model to leave the catalog", || {
        let url = url.clone();
        async move { !stdout(&run(&["status", "--nats-url", &url], &[])).contains("box-1/echo/0") }
    })
    .await;
    let (status, log) = gateway.terminate();
    assert!(status.success(), "gateway exit {status}: {log}");
    assert!(log.contains("\"serving the OpenAI API\""), "JSON logs: {log}");
}

/// `deploy/docker/production/nats.conf` as shipped (TLS, a user per role, narrow
/// permissions), with only its paths and port changed: a worker, a gateway and
/// `clusfer status` work under their users, the queue-age 429 works, large bodies go through
/// the object store, and NATS logs no permission violation.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn production_nats_permissions() {
    // Shaped like `openssl rand -hex`, starting like a number: NATS 2.11 can't read such a value from a
    // variable in nats.conf and exits, so this keeps the shipped config on a NATS that can.
    const WORKER_PW: &str = "46e8a1b2c3d4e5f60718293a4b5c6d7e";
    clusfer_worker::install_crypto();
    let Some(bin) = nats_bin() else { return };
    let Some(certs) = Certs::make() else { return };
    let shipped = include_str!("../../../deploy/docker/production/nats.conf");
    let tls_dir = format!("{}/", certs.dir.path().display());
    let nats = Nats::with_config(
        &bin,
        &[("GATEWAY_PASSWORD", "gpw"), ("WORKER_PASSWORD", WORKER_PW), ("OBSERVER_PASSWORD", "opw")],
        |port, dir| {
            let mut conf = shipped.to_string();
            for (from, to) in [
                ("port: 4222", format!("port: {port}\nhost: 127.0.0.1")),
                ("http: 127.0.0.1:8222", String::new()),
                ("store_dir: /data", format!("store_dir: \"{}\"", dir.join("js").display())),
                ("/etc/nats/tls/", tls_dir.clone()),
            ] {
                assert!(conf.contains(from), "nats.conf no longer has '{from}'");
                conf = conf.replace(from, &to);
            }
            conf
        },
    );
    let url = format!("tls://127.0.0.1:{}", nats.port);
    let ca = certs.path("ca.crt");
    let as_user = |user: &'static str, pw: &'static str| {
        vec![
            "--nats-url".to_string(),
            url.clone(),
            "--nats-user".into(),
            user.into(),
            "--nats-password".into(),
            pw.into(),
            "--nats-tls-ca".into(),
            ca.clone(),
        ]
    };

    // Each answer takes 3 s and the worker has one slot, so requests queue up.
    let engine = engine(Duration::from_secs(3)).await;
    let data = tempfile::tempdir().unwrap();
    let model = format!("slow,engine=external,url={engine},slots=1,endpoints=chat");
    let mut args: Vec<String> = [
        "worker",
        "--model",
        &model,
        "--name",
        "w",
        "--accel",
        "cpu",
        "--drain-timeout",
        "1s",
        "--managed",
        "--label",
        "cuda96gb",
        "--managed-sources",
        "ggml-org/*",
    ]
    .map(String::from)
    .to_vec();
    args.extend(["--data-dir".into(), data.path().display().to_string()]);
    args.extend(as_user("worker", WORKER_PW));
    let worker = Proc::spawn(&args.iter().map(String::as_str).collect::<Vec<_>>(), &[]);

    let api = format!("127.0.0.1:{}", free_port());
    let mut args: Vec<String> =
        ["gateway", "--api-key", "k", "--max-queue-age", "1s", "--affinity", "off", "--listen", &api]
            .map(String::from)
            .to_vec();
    args.extend(as_user("gateway", "gpw"));
    let gateway = Proc::spawn(&args.iter().map(String::as_str).collect::<Vec<_>>(), &[]);

    let base = format!("http://{api}");
    let http = reqwest::Client::new();
    wait_until("the model to be listed", || {
        let (http, base) = (http.clone(), base.clone());
        async move {
            let Ok(r) = http.get(format!("{base}/v1/models")).bearer_auth("k").send().await else { return false };
            r.json::<Value>()
                .await
                .is_ok_and(|v| v["data"].as_array().is_some_and(|d| d.iter().any(|m| m["id"] == "slow")))
        }
    })
    .await;
    let send = |content: String| {
        let (http, base) = (http.clone(), base.clone());
        async move {
            http.post(format!("{base}/v1/chat/completions"))
                .bearer_auth("k")
                .json(&json!({"model": "slow", "messages": [{"role": "user", "content": content}]}))
                .timeout(Duration::from_secs(60))
                .send()
                .await
                .map(|r| r.status().as_u16())
                .unwrap_or(0)
        }
    };
    // The first answer proves the worker's pull loop is running.
    assert_eq!(send("first".into()).await, 200);

    // Fill the queue, then ask again once its oldest job has waited over a second.
    let queued: Vec<_> = (0..5).map(|i| tokio::spawn(send(format!("queued {i}")))).collect();
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let mut got = 0;
    for _ in 0..20 {
        got = send("one more".into()).await;
        if got == 429 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    assert_eq!(got, 429, "a backed-up queue must answer 429 under the production permissions");

    // The observer during the backlog: it sees the queue's size, not job contents, so the
    // oldest job's age is unknown ("?", null in JSON) rather than an error or a zero.
    let mut args = vec!["status".to_string(), "--json".to_string()];
    args.extend(as_user("observer", "opw"));
    let o = run(&args.iter().map(String::as_str).collect::<Vec<_>>(), &[]);
    assert!(o.status.success(), "{}", stderr(&o));
    let j: Value = serde_json::from_slice(&o.stdout).expect("status --json");
    let q = &j["models"][0]["queue"];
    assert!(q["waiting"].as_u64().unwrap() >= 1, "{j}");
    assert!(q["oldest_age"].is_null(), "{j}");
    args.remove(1);
    let o = run(&args.iter().map(String::as_str).collect::<Vec<_>>(), &[]);
    let row = stdout(&o).lines().find(|l| l.starts_with("slow")).unwrap_or_default().to_string();
    assert_eq!(row.split_whitespace().nth(6), Some("?"), "OLDEST column: {row}");
    for q in queued {
        assert_eq!(q.await.unwrap(), 200);
    }

    // A body over max_payload (8 MB) goes through the object store.
    assert_eq!(send("x".repeat(9 * 1024 * 1024)).await, 200);

    // `clusfer status` as the observer.
    let mut args = vec!["status".to_string()];
    args.extend(as_user("observer", "opw"));
    let o = run(&args.iter().map(String::as_str).collect::<Vec<_>>(), &[]);
    assert!(o.status.success(), "{}", stderr(&o));
    assert!(stdout(&o).lines().any(|l| l.starts_with("slow") && l.contains("1/1")), "{}", stdout(&o));

    // Deployments: the gateway writes one, the managed worker reads it and reports (here a
    // refusal, as the source is outside its globs) under the worker user.
    let r = http
        .put(format!("{base}/v1/clusfer/deployments/outside"))
        .bearer_auth("k")
        .json(&json!({"spec": "outside=evil/model", "labels": ["cuda96gb"]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200, "{}", r.text().await.unwrap_or_default());
    wait_until("the worker to refuse the deployment", || {
        let (http, base) = (http.clone(), base.clone());
        async move {
            let Ok(r) = http.get(format!("{base}/v1/clusfer/deployments/outside")).bearer_auth("k").send().await else {
                return false;
            };
            r.json::<Value>().await.is_ok_and(|v| {
                v["status"].as_array().is_some_and(|s| s.iter().any(|s| s["worker"] == "w" && s["state"] == "refused"))
            })
        }
    })
    .await;
    // A worker may not write deployments: NATS refuses, and logs it (checked below).
    let raw = async_nats::ConnectOptions::with_user_and_password("worker".into(), WORKER_PW.into())
        .require_tls(true)
        .add_root_certificates(PathBuf::from(&ca))
        .connect(url.as_str())
        .await
        .unwrap();
    raw.publish("$KV.CLUSFER_DEPLOY.sneaky", "{}".into()).await.unwrap();
    raw.flush().await.unwrap();

    let (status, log) = worker.terminate();
    assert!(status.success(), "worker: {log}");
    let (status, log) = gateway.terminate();
    assert!(status.success(), "gateway: {log}");
    assert!(!log.contains("queue age is unknown"), "{log}");
    // The only refusals: the observer asking for the oldest job during the backlog, and the
    // worker writing a deployment.
    let nats_log = nats.log();
    let refused: Vec<&str> = nats_log.lines().filter(|l| l.contains("Violation")).collect();
    assert!(refused.iter().any(|l| l.contains("user:observer")), "the observer should have been refused job contents");
    assert!(
        refused.iter().any(|l| l.contains("user:worker")),
        "the worker should have been refused a deployment: {nats_log}"
    );
    for l in refused {
        assert!(
            (l.contains("user:observer") && l.ends_with("Subject \"$JS.API.STREAM.MSG.GET.JOBS\""))
                || (l.contains("user:worker") && l.ends_with("Subject \"$KV.CLUSFER_DEPLOY.sneaky\"")),
            "unexpected: {l}"
        );
    }
}

/// `clusfer jwt keygen` and `jwt sign` make tokens a gateway with only `--jwt-public-key`
/// accepts, each limited to its scopes.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn jwt_keygen_and_sign_make_tokens_the_gateway_accepts() {
    clusfer_worker::install_crypto();
    let dir = tempfile::tempdir().unwrap();
    let prefix = dir.path().join("ops");
    let prefix = prefix.to_str().unwrap();
    let o = run(&["jwt", "keygen", prefix], &[]);
    assert!(o.status.success(), "{}", stderr(&o));
    let (key, public) = (format!("{prefix}.key"), format!("{prefix}.pub"));
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(std::fs::metadata(&key).unwrap().permissions().mode() & 0o777, 0o600);
    fails_with(&run(&["jwt", "keygen", prefix], &[]), "not overwriting");
    fails_with(&run(&["jwt", "sign", "--key", &public, "--sub", "x"], &[]), "private key");
    fails_with(&run(&["jwt", "sign", "--key", &key, "--sub", "x", "--scopes", "admin"], &[]), "unknown scope");
    let sign = |scopes: &str, extra: &[&str]| {
        let mut args = vec!["jwt", "sign", "--key", &key, "--sub", "ci", "--scopes", scopes];
        args.extend_from_slice(extra);
        let o = run(&args, &[]);
        assert!(o.status.success(), "{}", stderr(&o));
        stdout(&o).trim().to_string()
    };
    let (inference, deploy) = (sign("inference", &["--iss", "ops"]), sign("deploy", &["--iss", "ops"]));
    let wrong_iss = sign("inference,deploy", &["--iss", "someone-else"]);

    let Some(bin) = nats_bin() else { return };
    let nats = Nats::start(&bin, "");
    let api = format!("127.0.0.1:{}", free_port());
    let gateway = Proc::spawn(
        &["gateway", "--nats-url", &nats.url(), "--jwt-public-key", &public, "--jwt-issuer", "ops", "--listen", &api],
        &[],
    );
    let base = format!("http://{api}");
    let models = format!("{base}/v1/models");
    wait_until("the gateway", || {
        let url = models.clone();
        async move { reqwest::get(&url).await.is_ok() }
    })
    .await;
    let deployments = format!("{base}/v1/clusfer/deployments");
    assert_eq!(get_text(&models, Some(&inference)).await.0, 200);
    assert_eq!(get_text(&models, Some(&deploy)).await.0, 403, "deploy alone cannot run models");
    assert_eq!(get_text(&deployments, Some(&deploy)).await.0, 200);
    assert_eq!(get_text(&deployments, Some(&inference)).await.0, 403);
    assert_eq!(get_text(&models, Some(&wrong_iss)).await.0, 401);
    assert_eq!(get_text(&models, None).await.0, 401);
    let (status, log) = gateway.terminate();
    assert!(status.success(), "{log}");
    assert!(!log.contains(&inference), "tokens stay out of the log");

    // The same key, published as a JWKS (as an identity provider would): one EdDSA key, so
    // tokens without a kid match it. The caller shows as the claim asked for.
    let pem = std::fs::read_to_string(&public).unwrap();
    let b64: String = pem.lines().filter(|l| !l.starts_with("-----")).collect();
    use base64::Engine;
    let der = base64::engine::general_purpose::STANDARD.decode(b64).unwrap();
    let x = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&der[der.len() - 32..]);
    let set = serde_json::json!({"keys": [{"kty": "OKP", "crv": "Ed25519", "use": "sig", "x": x}]}).to_string();
    let idp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let jwks = format!("http://{}/certs", idp.local_addr().unwrap());
    tokio::spawn(async move {
        let app = axum::Router::new().route("/certs", axum::routing::get(move || std::future::ready(set.clone())));
        axum::serve(idp, app).await.unwrap()
    });
    let api = format!("127.0.0.1:{}", free_port());
    let gateway = Proc::spawn(
        &["gateway", "--nats-url", &nats.url(), "--jwt-jwks-url", &jwks, "--jwt-caller-claim", "iss", "--listen", &api],
        &[],
    );
    let models = format!("http://{api}/v1/models");
    wait_until("the JWKS gateway", || {
        let url = models.clone();
        async move { reqwest::get(&url).await.is_ok() }
    })
    .await;
    assert_eq!(get_text(&models, Some(&inference)).await.0, 200);
    assert_eq!(get_text(&models, Some(&deploy)).await.0, 403);
    let stored: serde_json::Value = reqwest::Client::new()
        .put(format!("http://{api}/v1/clusfer/deployments/tiny"))
        .bearer_auth(&deploy)
        .json(&serde_json::json!({"spec": "tiny=Qwen/Qwen3-0.6B-GGUF:Q4_K_M", "labels": ["cpu"]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stored["updated_by"], "jwt:ops", "the caller is the claim asked for (iss): {stored}");
    let (status, log) = gateway.terminate();
    assert!(status.success(), "{log}");
    assert!(log.contains("JWT keys loaded"), "{log}");
}
