//! Command-line interface, declared with CLYOPS. Every option's variable name is also its
//! environment variable (`--nats-url` is `CLUSFER_NATS_URL`), and `--config` reads a file of
//! `option = value` lines.

use clyops::Cli;

#[rustfmt::skip]
pub fn build() -> Cli {
    let mut cli = Cli::new();
    cli.name("clusfer");
    cli.description("clusfer: a self-assembling inference cluster on NATS.\nRun 'clusfer gateway' once and 'clusfer worker' on every machine (GPU or CPU) with capacity to lend.");
    cli.epilog("Run 'clusfer <command> --help' for a command's options. Every option can also be set from its environment variable or from the --config file.");

    cli.opt("CLUSFER_LOG_LEVEL", "log-level", "", "info", "Log level or tracing filter (e.g. debug, clusfer_worker=trace)").group("Global");
    cli.opt("CLUSFER_LOG_FORMAT", "log-format", "", "text", "Log format").rule("choice:text,json").group("Global");
    cli.opt("CLUSFER_CONFIG", "config", "c", "optional", "Config file (lines of option = value)").rule("file:readable").group("Global");
    cli.config("config", "");
    lictor_store_nats::cli::register(&mut cli, "CLUSFER");
    cli.opt("CLUSFER_STREAM_REPLICAS", "stream-replicas", "", "1", "Replicas of the JOBS stream and the registry buckets, if this process creates them (3 in a NATS cluster)").rule("int:1-5").group("NATS");
    cli.opt("CLUSFER_REGISTRY_NAMESPACE", "registry-namespace", "", "clusfer", "Lictor namespace workers register in; one per cluster sharing a NATS").group("Registry");
    cli.opt("CLUSFER_REGISTRY_BUCKETS", "registry-buckets", "", "LICTOR", "Lictor bucket prefix (LICTOR shares the registry with a Lictor deployment)").group("Registry");

    // -- worker ----------------------------------------------------------------
    let w = cli.command("worker", "Serve models from this machine: start engines, register, pull jobs");
    w.opt_array("CLUSFER_MODEL_ARG", "model", "m", "A model to serve: name[=source][,key=value...] (repeatable; or CLUSFER_MODEL, several separated by ';')").group("Worker");
    w.opt("CLUSFER_DATA_DIR", "data-dir", "", "optional", "Where engines are installed (default: /var/lib/clusfer as root, else ~/.local/share/clusfer)").rule("path").group("Worker");
    w.opt("CLUSFER_HF_HOME", "hf-home", "", "optional", "Hugging Face cache for weights (default: <data-dir>/hf)").rule("path").group("Worker");
    w.opt("CLUSFER_WORKER_NAME", "name", "", "optional", "Name of this worker in replies and the registry (default: host name)").group("Worker");
    w.opt("CLUSFER_DRAIN_TIMEOUT", "drain-timeout", "", "300s", "How long shutdown waits for jobs in hand").group("Worker");
    w.opt("CLUSFER_REGION", "region", "", "dc1", "Where this worker runs, shown in the registry and status (e.g. gcp-us-east1, runpod, home)").group("Worker");
    w.opt("CLUSFER_ACCEL", "accel", "", "auto", "Accelerator to use: auto detects NVIDIA, AMD and Apple GPUs; cpu ignores GPUs").rule("choice:auto,cuda,rocm,metal,cpu").group("Engines");
    w.opt("CLUSFER_LLAMA_SERVER", "llama-server", "", "optional", "llama-server to run (default: from PATH, else installs llama.cpp)").rule("path").group("Engines");
    w.opt("CLUSFER_WHISPER_SERVER", "whisper-server", "", "optional", "whisper-server to run for engine=whispercpp (default: from PATH)").rule("path").group("Engines");
    w.opt("CLUSFER_VLLM", "vllm", "", "optional", "vllm to run (default: from PATH, else installs vLLM; NVIDIA on Linux)").rule("path").group("Engines");
    w.opt("CLUSFER_FIT_CHECK", "fit-check", "", "on", "Check that each model's weights fit its GPUs (or memory) before starting").rule("choice:on,off").group("Engines");
    w.opt("CLUSFER_METRICS_LISTEN", "metrics-listen", "", "optional", "Serve Prometheus metrics on this address, e.g. 127.0.0.1:9464 (default: off; the worker listens on nothing)").group("Metrics");
    w.opt("CLUSFER_METRICS_TOKEN", "metrics-token", "", "optional", "Bearer token /metrics requires (default: none)").rule("secret").group("Metrics");
    w.opt("CLUSFER_INSTALL_ONLY", "install-only", "", "flag", "Install the engines the models need, then exit (to bake images and volumes)").group("Engines");

    // -- gateway ---------------------------------------------------------------
    let g = cli.command("gateway", "Serve the OpenAI-compatible HTTP API");
    g.opt("CLUSFER_LISTEN", "listen", "l", "0.0.0.0:8080", "Address to listen on").group("Gateway");
    g.opt("CLUSFER_API_KEY", "api-key", "", "optional", "Accept this one API key (key id 'default')").rule("secret").group("Gateway");
    g.opt("CLUSFER_KEYS_FILE", "keys-file", "", "optional", "File of 'key_id = sha256' lines (see 'clusfer keys add')").rule("file:readable").group("Gateway");
    g.opt("CLUSFER_INSECURE_NO_AUTH", "insecure-no-auth", "", "flag", "Accept requests without a key (development only)").group("Gateway");
    g.opt("CLUSFER_REQUEST_TIMEOUT", "request-timeout", "", "300s", "Longest a request may queue and run").group("Gateway");
    g.opt("CLUSFER_MAX_QUEUE_AGE", "max-queue-age", "", "120s", "Answer 429 once a model's oldest waiting job is older than this").group("Gateway");
    g.opt("CLUSFER_KEY_MAX_IN_FLIGHT", "key-max-in-flight", "", "0", "Most requests one API key may have queued or running at once; more get 429 (0: no limit)").rule("int:0-1000000").group("Gateway");
    g.opt("CLUSFER_MAX_BODY", "max-body", "", "33554432", "Largest request body in bytes (bodies over the NATS payload limit go through the JetStream object store)").rule("int:1024-67108864").group("Gateway");
    g.opt("CLUSFER_AFFINITY", "affinity", "", "on", "Send a conversation's requests to the instance that answered it last, where its prompt is cached").rule("choice:on,off").group("Gateway");
    g.opt("CLUSFER_AFFINITY_WAIT", "affinity-wait", "", "2s", "How long a request waits for that instance to take it before any instance may").group("Gateway");
    g.opt("CLUSFER_METRICS_LISTEN", "metrics-listen", "", "optional", "Serve /metrics on this address only, e.g. an internal 10.0.0.5:9464 (default: on the API listener)").group("Metrics");
    g.opt("CLUSFER_METRICS_TOKEN", "metrics-token", "", "optional", "Bearer token /metrics requires (default: none)").rule("secret").group("Metrics");
    g.opt("CLUSFER_GATEWAY_ID", "gateway-id", "", "optional", "Unique id of this gateway instance (default: random)").group("Gateway");

    // -- keys ------------------------------------------------------------------
    let k = cli.command("keys", "Manage gateway API keys");
    let add = k.command("add", "Make a new API key and print it with its keys-file line");
    add.arg("CLUSFER_KEY_ID", "Key id, e.g. vidx-prod", "", "");

    // -- status ----------------------------------------------------------------
    let st = cli.command("status", "Show the models, instances and queues in the cluster");
    st.opt("CLUSFER_JSON", "json", "", "flag", "Print JSON instead of tables");

    cli.command("version", "Print the version");
    cli
}
