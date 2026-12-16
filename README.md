# clusfer

**A self-assembling inference cluster on NATS, behind one OpenAI-compatible API.**

Run `clusfer gateway` once, next to a NATS server. On every machine with a GPU (or just a CPU) to
lend, run `clusfer worker` with a model name. The worker connects out to NATS, waits until its engine
is healthy, and pulls requests from the model's queue whenever it has a free slot. Nothing on a
worker listens on a public port, so a cloud VM, a RunPod pod and a desktop behind NAT all join the
same way. Stop a worker and it drops out; its unfinished requests run elsewhere.

```
consumer ──HTTPS──► clusfer gateway ──► NATS JetStream ◄── clusfer worker ──► engine on 127.0.0.1
                                     (jobs.<model>)  ◄── clusfer worker ──► engine on 127.0.0.1
```

> **Status: early.** The job path works and is tested end to end against a real `nats-server`:
> queueing, replies, retries on another worker, redelivery after a worker dies, deadlines, 429
> backpressure and token metering. Workers detect their hardware, install and supervise llama.cpp
> (CPU, Apple Metal, Vulkan on NVIDIA and AMD) and vLLM (NVIDIA), and run several instances and
> models per machine. llama.cpp on CPU is tested end to end in CI; the vLLM path has not run on a
> GPU yet. Lictor registration comes next; see [Roadmap](#roadmap).

## Install

Each [release](https://github.com/wankdanker/clusfer/releases) has one self-contained binary per
platform, plus `.deb` and `.rpm` packages for Linux and a gateway image at
`ghcr.io/wankdanker/clusfer`. The newest release's downloads:

| Platform | Download |
|---|---|
| Linux x86_64 (static, any distribution) | [clusfer-x86_64-unknown-linux-musl.tar.gz](https://github.com/wankdanker/clusfer/releases/latest/download/clusfer-x86_64-unknown-linux-musl.tar.gz) |
| Linux arm64 (static, any distribution) | [clusfer-aarch64-unknown-linux-musl.tar.gz](https://github.com/wankdanker/clusfer/releases/latest/download/clusfer-aarch64-unknown-linux-musl.tar.gz) |
| macOS Apple Silicon | [clusfer-aarch64-apple-darwin.tar.gz](https://github.com/wankdanker/clusfer/releases/latest/download/clusfer-aarch64-apple-darwin.tar.gz) |
| macOS Intel | [clusfer-x86_64-apple-darwin.tar.gz](https://github.com/wankdanker/clusfer/releases/latest/download/clusfer-x86_64-apple-darwin.tar.gz) |
| Windows x86_64 | [clusfer-x86_64-pc-windows-msvc.zip](https://github.com/wankdanker/clusfer/releases/latest/download/clusfer-x86_64-pc-windows-msvc.zip) |
| Debian, Ubuntu / Red Hat, Fedora | `.deb` and `.rpm` on the [release page](https://github.com/wankdanker/clusfer/releases/latest) |

```bash
curl -fsSL https://github.com/wankdanker/clusfer/releases/latest/download/clusfer-x86_64-unknown-linux-musl.tar.gz | tar -xz
sudo install clusfer-x86_64-unknown-linux-musl/clusfer /usr/local/bin/
```

The packages install `/usr/bin/clusfer`, a `clusfer` user (added to the `video` and `render`
groups for GPU access), and two systemd units, neither started. Each reads its environment file:

```bash
sudo apt install ./clusfer_0.1.0-1_amd64.deb     # or: sudo dnf install ./clusfer-0.1.0-1.x86_64.rpm
sudoedit /etc/clusfer/worker.env                 # CLUSFER_NATS_URL, CLUSFER_MODEL, ...
sudo systemctl enable --now clusfer-worker       # or clusfer-gateway, with /etc/clusfer/gateway.env
```

## Try it

On a machine with no GPU at all. You need `nats-server` with JetStream; the worker installs
llama.cpp and downloads the model by itself.

On machine A, run NATS and the gateway:

```bash
nats-server -js
```

```bash
CLUSFER_NATS_URL=nats://127.0.0.1:4222 CLUSFER_API_KEY=dev-key clusfer gateway --listen 0.0.0.0:8080
```

On machine B (and C, D...), run a worker:

```bash
CLUSFER_NATS_URL=nats://<machine-A>:4222 clusfer worker --model tiny=Qwen/Qwen3-0.6B-GGUF:Q8_0
```

From anywhere:

```bash
curl http://<machine-A>:8080/v1/chat/completions -H 'Authorization: Bearer dev-key' -d '{"model":"tiny","messages":[{"role":"user","content":"hi"}]}'
```

Start a second worker for `tiny` and requests spread over both. Stop one in the middle of a
request and the request runs on the other. On an NVIDIA machine, `--model qwen=Qwen/Qwen3-8B`
installs vLLM instead and runs one instance per GPU.

## Configuration

Every option is also an environment variable (shown in `--help` as the variable name) and can be
set in a `--config` file of `option = value` lines. Flags win over the environment, which wins
over the file.

| Variable | Used by | |
|---|---|---|
| `CLUSFER_NATS_URL` | both | Server URL(s), comma-separated. `nats://user:pass@host:4222` works too |
| `CLUSFER_NATS_USER`, `CLUSFER_NATS_PASSWORD` | both | User and password |
| `CLUSFER_NATS_TOKEN` | both | Token |
| `CLUSFER_NATS_CREDS`, `CLUSFER_NATS_NKEY` | both | A `.creds` file, or an NKey seed file |
| `CLUSFER_NATS_TLS_CA`, `_TLS_CERT`, `_TLS_KEY`, `_TLS_REQUIRED` | both | TLS and mutual TLS |
| `CLUSFER_STREAM_REPLICAS` | both | Replicas of the `JOBS` stream when created (3 in a NATS cluster) |
| `CLUSFER_MODEL` | worker | Models to serve, `;`-separated (or repeat `--model`) |
| `CLUSFER_WORKER_NAME` | worker | Name in replies (default: host name) |
| `CLUSFER_DATA_DIR` | worker | Engines and caches (default `/var/lib/clusfer` as root, else `~/.local/share/clusfer`) |
| `CLUSFER_HF_HOME` | worker | Hugging Face cache for weights, shared by llama.cpp and vLLM (default `<data-dir>/hf`) |
| `HF_TOKEN` | worker | Passed to engines, for gated models |
| `CLUSFER_ACCEL` | worker | `auto` (default), `cuda`, `rocm`, `metal` or `cpu` (ignore GPUs) |
| `CLUSFER_LLAMA_SERVER`, `CLUSFER_VLLM` | worker | Engine programs to run instead of finding or installing them |
| `CLUSFER_INSTALL_ONLY` | worker | Install the engines, then exit (bakes images and volumes) |
| `CLUSFER_LISTEN` | gateway | Listen address (default `0.0.0.0:8080`) |
| `CLUSFER_API_KEY` | gateway | Accept one key |
| `CLUSFER_KEYS_FILE` | gateway | File of `key_id = sha256` lines; `clusfer keys add <id>` makes a key and its line |
| `CLUSFER_REQUEST_TIMEOUT` | gateway | Longest a request may queue and run (default `300s`) |
| `CLUSFER_MAX_QUEUE_AGE` | gateway | 429 once a model's oldest waiting job is older than this (default `120s`) |

### Model specs

`--model name[=source][,key=value...]`. `name` is the public model name; `source` is a Hugging Face
repo (`org/repo`, or `org/repo:quant` for GGUF), a local `.gguf` file, or a URL. Values containing
commas go in double quotes, except GPU lists: `gpus=0,1`.

| Key | Meaning | Default |
|---|---|---|
| `engine` | `llamacpp`, `vllm` or `external` | GGUF sources: `llamacpp`; others: `vllm` on NVIDIA |
| `slots` | Requests in flight at once per instance | llama.cpp 4, vLLM 64 |
| `gpus` | GPUs this model may use | all |
| `tp` | GPUs per instance (vLLM tensor parallel) | vLLM 1; llama.cpp all of `gpus` |
| `replicas` | Instances of this model | GPUs ÷ `tp` (1 on CPU) |
| `mem` | vLLM: share of each GPU's memory per instance | 0.90 split between the instances on a GPU |
| `max-len` | Context length per request | llama.cpp 4096; vLLM the model's |
| `args` | More engine arguments, e.g. `args="--enforce-eager"` | |
| `url` | `external`: the engine's root URL | |
| `health` | `external`: health URL, or `none` | `<url>/health` |

Engines and how the worker gets them:

| Engine | Runs on | Found or installed |
|---|---|---|
| llama.cpp | CPU; Apple Metal; NVIDIA and AMD through Vulkan | `llama-server` on PATH, else the pinned release build (checksum-verified) |
| vLLM | NVIDIA (AMD with your own ROCm build) | `vllm` on PATH, else a virtual environment made with a pinned uv (Linux) |
| external | Anything OpenAI-compatible you run (Ollama, SGLang, TGI) | Nothing to install |

Examples: on 4 GPUs, `--model q=Qwen/Qwen3-8B` runs 4 instances and `--model q=Qwen/Qwen3-32B,tp=2`
runs 2. On one large GPU, `--model chat=Qwen/Qwen3-30B-A3B,mem=0.6 --model embed=Qwen/Qwen3-Embedding-4B,mem=0.3`
shares it between two models. Memory shares that add past 0.95 on a GPU are a startup error.

The worker restarts an engine that exits (backoff up to a minute) and pulls only while its health
check passes. On shutdown it stops pulling, finishes the requests in hand, then stops its engines.
Engine output goes to the log under `clusfer::engine`; quieten it with
`CLUSFER_LOG_LEVEL=info,clusfer::engine=warn`.

A public model name stands for one quality level. Serve the same name from different engines or
quantizations only when they have been checked to answer alike.

## The API

`POST /v1/chat/completions`, `/v1/completions` and `/v1/embeddings` pass the body to the engine
unchanged. `GET /v1/models` lists the models workers serve. `GET /metrics` gives Prometheus
counters per key and model (requests by status, seconds, prompt and completion tokens).

| Situation | Answer |
|---|---|
| Engine answers 2xx or 4xx | That answer |
| Engine answers 5xx or is unreachable | Retried after 5 s, preferably on another worker; `502` after 3 tries |
| Worker dies mid-request | Redelivered after 60 s to another worker |
| Deadline passes | `504` |
| Oldest queued request older than `--max-queue-age` | `429` with `Retry-After` |
| No worker has served the model | `404` |
| `"stream": true` | `400` for now |

## How it works

Each request is one JetStream message on `jobs.<model>`, in a work-queue stream `JOBS`; every
worker serving a model shares one durable pull consumer, `w-<model>`. A worker fetches only as
many jobs as it has free slots, so fast and slow machines balance themselves. It posts the body to
its engine, publishes the engine's status and body to the gateway's reply subject, then
acknowledges the job. Subjects, headers and stream settings are all in `crates/clusfer-proto`.

| Crate | |
|---|---|
| `clusfer-proto` | Subjects, headers, job and reply encoding, stream and consumer settings |
| `clusfer-worker` | Model specs, hardware detection, engine install, placement and supervision, the pull loop |
| `clusfer-gateway` | The HTTP API, keys, queue checks, metering |
| `clusfer` | The binary and its CLYOPS command line |

## Development

```bash
cargo test --workspace     # integration tests need nats-server on PATH; they skip without it
CLUSFER_REQUIRE_NATS=1 cargo test --workspace     # fail instead of skipping
CLUSFER_E2E_LLAMACPP=1 cargo test -p clusfer --test llamacpp     # real llama.cpp; downloads ~125 MB
./scripts/install-nats-server.sh v2.15.3 /tmp/nats     # prints the directory to add to PATH
./scripts/package.sh x86_64-unknown-linux-musl dist    # a release build, as the release workflow does
```

Pushing a `v*` tag runs `.github/workflows/release.yml`: it builds every platform, publishes a
GitHub release with `SHA256SUMS`, and pushes the multi-arch image. Run it by hand from the Actions
tab to build everything without publishing. Linux builds need `cargo-zigbuild` (and zig),
`cargo-deb` and `cargo-generate-rpm`.

## Roadmap

1. ~~Engines~~ (done): llama.cpp and vLLM installed and supervised by the worker, hardware
   detection, several instances and models per machine. Still to do: check that weights fit
   before starting, a first vLLM run on an NVIDIA GPU, ROCm vLLM.
2. Lictor registration: each instance registered with its hardware, slots and health; `/v1/models`
   and `clusfer status` from the registry.
3. Deploy kit: plain Kubernetes manifests (Kustomize, for Flux) for NATS and the gateway, a worker
   image, an install script.
4. Large bodies through the JetStream object store; streamed replies; cancellation on disconnect.
5. LoRA adapters, each served under its own model name.

## License

MIT. See [LICENSE](LICENSE).
