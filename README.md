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

> **Status: v0.5, ready to try, not yet run in production.** Tested end to end against a real
> `nats-server`, with llama.cpp on CPU in CI:
> - **Queueing and replies:** retries on another worker, redelivery after a worker dies,
>   deadlines, 429 backpressure, token metering, streamed answers and cancellation when the client
>   hangs up.
> - **Routing:** session affinity, bodies too large for a NATS message, LoRA adapters, and System
>   One decision models.
> - **More than chat:** embeddings, speech to text (whisper.cpp, in CI) and OCR with a vision
>   model such as PaddleOCR-VL.
> - **Remote APIs:** OpenRouter, Vertex AI (with Google credentials) or LiteLLM as an engine,
>   optionally as an overflow tier behind owned hardware (tested against a stub provider).
> - **Workers:** they detect their hardware, check that the weights fit, install and supervise
>   llama.cpp (CPU, Apple Metal, Vulkan on NVIDIA and AMD) and vLLM (NVIDIA), and register in
>   Lictor, which `/v1/models` and `clusfer status` read.
>
> Not yet tested: vLLM on a real GPU, and a cluster under production load. See
> [Roadmap](#roadmap).

## Install

Each [release](https://github.com/wankdanker/clusfer/releases) has one self-contained binary per
platform, plus `.deb` and `.rpm` packages for Linux and an image at `ghcr.io/wankdanker/clusfer`
that runs the gateway or a worker. The newest release's downloads:

| Platform | Download |
|---|---|
| Linux x86_64 (static, any distribution) | [clusfer-x86_64-unknown-linux-musl.tar.gz](https://github.com/wankdanker/clusfer/releases/latest/download/clusfer-x86_64-unknown-linux-musl.tar.gz) |
| Linux arm64 (static, any distribution) | [clusfer-aarch64-unknown-linux-musl.tar.gz](https://github.com/wankdanker/clusfer/releases/latest/download/clusfer-aarch64-unknown-linux-musl.tar.gz) |
| macOS Apple Silicon | [clusfer-aarch64-apple-darwin.tar.gz](https://github.com/wankdanker/clusfer/releases/latest/download/clusfer-aarch64-apple-darwin.tar.gz) |
| macOS Intel | [clusfer-x86_64-apple-darwin.tar.gz](https://github.com/wankdanker/clusfer/releases/latest/download/clusfer-x86_64-apple-darwin.tar.gz) |
| Windows x86_64 | [clusfer-x86_64-pc-windows-msvc.zip](https://github.com/wankdanker/clusfer/releases/latest/download/clusfer-x86_64-pc-windows-msvc.zip) |
| Debian, Ubuntu / Red Hat, Fedora | `.deb` and `.rpm` on the [release page](https://github.com/wankdanker/clusfer/releases/latest) |

On Linux or macOS, this script picks the right download and installs it in `/usr/local/bin`
(or `~/.local/bin`); `CLUSFER_VERSION=v0.10.0` pins a release:

```bash
curl -fsSL https://raw.githubusercontent.com/wankdanker/clusfer/main/scripts/install.sh | sh
```

The packages install `/usr/bin/clusfer`, a `clusfer` user (added to the `video` and `render`
groups for GPU access), and two systemd units, neither started. Each reads its environment file:

```bash
sudo apt install ./clusfer_0.10.0-1_amd64.deb     # or: sudo dnf install ./clusfer-0.10.0-1.x86_64.rpm
sudoedit /etc/clusfer/worker.env                 # CLUSFER_NATS_URL, CLUSFER_MODEL, ...
sudo systemctl enable --now clusfer-worker       # or clusfer-gateway, with /etc/clusfer/gateway.env
```

## Try it

> [!WARNING]
> This quick start, and the compose example below, are for a laptop or a trusted network:
> NATS has no authentication or TLS, and the API key is fixed. Anyone who can reach NATS can
> read every prompt and answer. For anything else, follow [docs/security.md](docs/security.md)
> and start from [deploy/docker/production/](deploy/docker/production/).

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

### With Docker

[`deploy/docker/compose.yaml`](deploy/docker/compose.yaml) runs NATS, a gateway and a CPU worker
serving a small model on one machine:

```bash
docker compose -f deploy/docker/compose.yaml up
```

```bash
curl http://localhost:8080/v1/chat/completions -H 'Authorization: Bearer dev-key' -H 'Content-Type: application/json' -d '{"model":"tiny","messages":[{"role":"user","content":"hi"}]}'
```

`--profile gpu` adds an NVIDIA worker (it needs the NVIDIA Container Toolkit). For a
hardened setup (NATS with TLS and a user per role, HTTPS through Caddy, a keys file, internal
metrics), use [`deploy/docker/production/compose.yaml`](deploy/docker/production/compose.yaml)
instead; [docs/security.md](docs/security.md) explains it, including why workers must be
trusted machines. The image is the
same for the gateway and workers: the command is `gateway` or `worker`, and the settings are the
environment variables below. Engines and weights go in the volume at `/var/lib/clusfer`, so a
restarted worker does not download them again. `--build` builds the image from the checkout
instead of pulling it.

### On RunPod and other GPU clouds

A pod needs no inbound ports: the worker connects out to NATS. Use the
`ghcr.io/wankdanker/clusfer` image with the command `worker`, or any image with CUDA (such as
RunPod's PyTorch template) plus the install script above. Set `CLUSFER_NATS_URL` and the NATS
credentials, `CLUSFER_MODEL`, `CLUSFER_REGION=runpod`, and `CLUSFER_DATA_DIR` on the network
volume (e.g. `/workspace/clusfer`) so vLLM and the weights survive a pod restart. Running
`clusfer worker --install-only` once on that volume makes later starts quick, and lets you check
the install once: the managed vLLM install picks its PyTorch build for the CUDA driver it finds
(`uv --torch-backend auto`), which can guess wrong in containers that put the driver somewhere
unusual. If it does, point `CLUSFER_VLLM` at the `vllm` of an image you know works.

## Security

Workers see the prompts and answers of the models they serve, and NATS carries all of them, so
in production NATS needs authentication, TLS and per-role permissions, workers must run on
machines you trust, and the gateway belongs behind HTTPS. [docs/security.md](docs/security.md)
covers the trust model, NATS (users, mutual TLS, a tested permissions file), network layout,
API keys, HTTPS and metrics, with a checklist.

## Configuration

Every option is also an environment variable (shown in `--help` as the variable name) and can be
set in a `--config` file of `option = value` lines. Flags win over the file, which wins over the
environment (the CLYOPS rule).

| Variable | Used by | |
|---|---|---|
| `CLUSFER_NATS_URL` | both | Server URL(s), comma-separated. `nats://user:pass@host:4222` works too |
| `CLUSFER_NATS_USER`, `CLUSFER_NATS_PASSWORD` | both | User and password |
| `CLUSFER_NATS_TOKEN` | both | Token |
| `CLUSFER_NATS_CREDS`, `CLUSFER_NATS_NKEY` | both | A `.creds` file, or an NKey seed file |
| `CLUSFER_NATS_TLS_CA`, `_TLS_CERT`, `_TLS_KEY`, `_TLS_REQUIRED` | both | TLS and mutual TLS |
| `CLUSFER_STREAM_REPLICAS` | both | Replicas of the `JOBS` stream and registry buckets when created (3 in a NATS cluster) |
| `CLUSFER_REGISTRY_NAMESPACE` | both | Lictor namespace (default `clusfer`); give clusters that share a NATS their own. It separates service discovery, not security: use separate NATS accounts or clusters to isolate workloads |
| `CLUSFER_REGISTRY_BUCKETS` | both | Lictor bucket prefix (default `LICTOR`, shared with a Lictor deployment) |
| `CLUSFER_MODEL` | worker | Models to serve, `;`-separated (or repeat `--model`) |
| `CLUSFER_WORKER_NAME` | worker | Name in replies and the registry (default: host name); give each worker on one machine its own |
| `CLUSFER_REGION` | worker | Where it runs, for status and the registry (e.g. `gcp-us-east1`, `runpod`, `home`) |
| `CLUSFER_DATA_DIR` | worker | Engines and caches (default `/var/lib/clusfer` as root, else `~/.local/share/clusfer`) |
| `CLUSFER_HF_HOME` | worker | Hugging Face cache for weights, shared by llama.cpp and vLLM (default `<data-dir>/hf`) |
| `HF_TOKEN` | worker | Passed to engines, for gated models |
| `CLUSFER_ACCEL` | worker | `auto` (default), `cuda`, `rocm`, `metal` or `cpu` (ignore GPUs) |
| `CLUSFER_LLAMA_SERVER`, `CLUSFER_VLLM` | worker | Engine programs to run instead of finding or installing them |
| `CLUSFER_WHISPER_SERVER` | worker | `whisper-server` for `engine=whispercpp` (default: from PATH) |
| `CLUSFER_FIT_CHECK` | worker | `on` (default) or `off`: check each model's weights fit before starting |
| `CLUSFER_INSTALL_ONLY` | worker | Install the engines, then exit (bakes images and volumes) |
| `CLUSFER_MANAGED` | worker | Also run the [deployments](#deployments) that name this worker or match its labels |
| `CLUSFER_LABELS` | worker | Labels deployments can target, comma-separated (or repeat `--label`) |
| `CLUSFER_MANAGED_SOURCES` | worker | Sources deployments may load, as comma-separated globs (required with `--managed`) |
| `CLUSFER_MANAGED_ENGINES` | worker | Engines deployments may use (default `llamacpp,vllm,whispercpp`) |
| `CLUSFER_LISTEN` | gateway | Listen address (default `0.0.0.0:8080`) |
| `CLUSFER_API_KEY` | gateway | Accept one key |
| `CLUSFER_KEYS_FILE` | gateway | File of `key_id = sha256 [scopes]` lines; `clusfer keys add <id> [--scopes inference,deploy]` makes a key and its line |
| `CLUSFER_JWT_PUBLIC_KEY`, `CLUSFER_JWT_SECRET_FILE` | gateway | Also accept JWTs: signed by this PEM public key (RS256, ES256, EdDSA), or with the HS256 secret in this file |
| `CLUSFER_JWT_JWKS_URL` | gateway | Or accept JWTs signed by the keys an identity provider publishes (JWKS), refetched hourly and on key rotation |
| `CLUSFER_JWT_ISSUER`, `CLUSFER_JWT_AUDIENCE` | gateway | Claims JWTs must carry (`iss`, `aud`) |
| `CLUSFER_JWT_CALLER_CLAIM` | gateway | Claim naming the caller in logs, metrics and deployments (default `sub`) |
| `CLUSFER_MAX_BODY` | gateway | Largest request body (default 32 MiB) |
| `CLUSFER_KEY_MAX_IN_FLIGHT` | gateway | Most requests one API key may have queued or running at once; more get 429 with `Retry-After: 1` (default 0: no limit) |
| `CLUSFER_REQUEST_TIMEOUT` | gateway | Longest a request may queue and run (default `300s`) |
| `CLUSFER_MAX_QUEUE_AGE` | gateway | 429 once a model's oldest waiting job is older than this (default `120s`) |
| `CLUSFER_AFFINITY` | gateway | `on` (default) or `off`: send a conversation to the instance that has its prompt cached |
| `CLUSFER_METRICS_LISTEN` | both | Gateway: serve `/metrics` only on this address (default: on the API listener). Worker: serve metrics here (default: off) |
| `CLUSFER_METRICS_TOKEN` | both | Bearer token `/metrics` requires (default: none) |
| `CLUSFER_AFFINITY_WAIT` | gateway | How long a request waits for that instance before any instance may take it (default `2s`) |

### Model specs

`--model name[=source][,key=value...]`. `name` is the public model name: up to 128 letters, digits,
`-`, `_`, `.` and `/` (not at either end), so a slug such as `qwen/qwen3-8b` works as it is. `source` is a Hugging Face
repo (`org/repo`, or `org/repo:quant` for GGUF), a local `.gguf` file, or a URL; for whisper.cpp,
a `ggml-*.bin` file, URL or `org/repo/ggml-*.bin` on Hugging Face. For `external` and `remote`,
the source is the server's own name for the model, and requests are sent with it: a llama.cpp
server in router mode (several models, picked by name) needs it, as in
`--model nemo=ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF:MXFP4,engine=external,url=http://127.0.0.1:8080,slots=1`
(`slots` matching the model's `--parallel`). Values containing
commas go in double quotes, except GPU lists: `gpus=0,1`.

| Key | Meaning | Default |
|---|---|---|
| `engine` | `llamacpp`, `vllm`, `whispercpp`, `external` or `remote` | GGUF sources: `llamacpp`; `ggml-*.bin`: `whispercpp`; others: `vllm` on NVIDIA |
| `slots` | Requests in flight at once per instance | llama.cpp 4, vLLM 64, whisper.cpp 1, remote 16 |
| `gpus` | GPUs this model may use | all |
| `tp` | GPUs per instance (vLLM tensor parallel) | vLLM 1; llama.cpp all of `gpus` |
| `replicas` | Instances of this model | GPUs ÷ `tp` (1 on CPU) |
| `mem` | vLLM: share of each GPU's memory per instance | 0.90 split between the instances on a GPU |
| `max-len` | Context length per request | llama.cpp 4096; vLLM the model's |
| `args` | More engine arguments, e.g. `args="--enforce-eager"`. vLLM needs its tool-calling flags here for clients that send `tools` (e.g. `args="--enable-auto-tool-choice --tool-call-parser hermes"`, the parser depending on the model) | |
| `url` | `external`: the engine's root URL. `remote`: the API root, version included (`https://openrouter.ai/api/v1`) | |
| `health` | `external`: health URL, or `none` | `<url>/health` |
| `lora` | A LoRA adapter served as its own model: `lora=name=source` (repeatable) | |
| `alias` | More names for the model, each its own queue: `alias=ccr.qwen` (repeatable, or joined by `+`) | |
| `endpoints` | What the model answers, joined by `+` (e.g. `endpoints=systemone`), for a server that rejects the probe requests. On llama.cpp, `embeddings` starts it with `--embeddings` and `rerank` with `--reranking` | probed |
| `threads` | whisper.cpp: CPU threads per instance | the CPUs ÷ instances, at most 16 |
| `key-env` | `remote`: the environment variable that holds the API key | |
| `key-file` | `remote`: a file that holds the API key, read again when it changes | |
| `auth` | `remote`: `google` for Google access tokens (Vertex AI) | none |
| `header` | `remote`: a header for every request, `header=X-Title=clusfer` (repeatable; not `Authorization`) | |
| `allow-env` | `remote`: more variables `url` and `header` may use as `${NAME}`, joined by `+` | `CLUSFER_VAR_*` only |
| `tier` | `overflow`: take jobs only when the model's other instances cannot keep up | |
| `overflow-after` | `tier=overflow`: how long the oldest job may wait before this instance takes jobs | `10s` |
| `kv` | llama.cpp: `shared` makes one KV cache for all the slots (`--kv-unified`, context `tokens=`, else `max-len × slots`), with a token budget of all of it (see [Token budgets](#token-budgets)) | `split` |
| `tokens` | A token budget: jobs start only when their prompt and answer fit in what running jobs leave (llama.cpp or external) | none |
| `reserve` | Tokens set aside for the answer when a request has no `max_tokens` | `8192` |
| `handoff-after` | With a budget: how long after it was queued a job that does not fit goes to the overflow tier | `15s` |
| `request-map` | A JSON file saying how to reshape requests and replies for a server whose API differs from OpenAI's (see [Request maps](#request-maps)) | |
| `map.<path>` | A request map setting without a file: `map.response.override.usage.cost=0`, `map.chat.request.strip=models+plugins` (see [Request maps](#request-maps)) | |

Engines and how the worker gets them:

| Engine | Runs on | Found or installed |
|---|---|---|
| llama.cpp | CPU; Apple Metal; NVIDIA and AMD through Vulkan | `llama-server` on PATH, else the pinned release build (checksum-verified) |
| vLLM | NVIDIA (AMD with your own ROCm build) | `vllm` on PATH, else a virtual environment made with a pinned uv (Linux) |
| whisper.cpp | CPU (GPU with a CUDA or Vulkan build) | `whisper-server` on PATH or `--whisper-server`: whisper.cpp publishes no Linux builds, so build it (see below) |
| external | Anything OpenAI-compatible you run (Ollama, SGLang, TGI) | Nothing to install |
| remote | An OpenAI-compatible API someone else runs (OpenRouter, Vertex AI, a LiteLLM proxy) | Nothing to install |

Examples: on 4 GPUs, `--model q=Qwen/Qwen3-8B` runs 4 instances and `--model q=Qwen/Qwen3-32B,tp=2`
runs 2. On one large GPU, `--model chat=Qwen/Qwen3-30B-A3B,mem=0.6 --model embed=Qwen/Qwen3-Embedding-4B,mem=0.3`
shares it between two models. Memory shares that add past 0.95 on a GPU are a startup error.

**LoRA adapters.** `--model qwen=Qwen/Qwen3-8B,lora=sql=org/qwen3-sql-lora,lora=chat=/loras/chat`
serves `qwen`, `sql` and `chat` from the same engine instances, sharing their slots: each name is
its own queue and its own entry in `/v1/models` (with `"parent": "qwen"`). vLLM takes an adapter as
a Hugging Face repo or a directory (`--enable-lora`; add `args="--max-lora-rank 64"` for
higher-rank adapters). llama.cpp takes a GGUF adapter as a file, a URL, or `org/repo/file.gguf` on
Hugging Face, downloaded once into `<data-dir>/lora`; the worker tells llama.cpp on every request
which adapter to apply (none for the model's own name).

**Aliases.** A model can answer to more than one name, and the names need not be the same on
every worker. With `--model qwen=Qwen/Qwen3-8B,alias=ccr.qwen` on your own machines and
`--model qwen=Qwen/Qwen3-8B` on rented ones, `qwen` goes to any of them and `ccr.qwen` only to
yours. Each name is its own queue and its own entry in `/v1/models`, sharing the instance's
slots; the engine is always asked for the first name, so answers say `"model": "qwen"`.

### External or remote?

Both point a worker at an OpenAI-compatible server it does not start, install or restart.
`external` is for a server you run: on the same machine or your network, answering `/health`,
with no key. `remote` is for a service that needs a key or belongs to someone else, which may
bill you and limit your rate, so the worker is more careful with it. A local server that wants
a key (llama-server with `--api-key`) also works as `remote`, at `http://127.0.0.1`.

| | `external` | `remote` |
|---|---|---|
| Health | Polls `/health` (or `health=`) every 2 s and stops taking jobs while it fails | No polling: a 401 or 403 stops it taking jobs for a minute, reported to the registry |
| A 429 answer | Goes back to the client, like other 4xx answers | The job goes back on the queue for another try |
| Capabilities | Probed once healthy: endpoints, tools, vision, context length | Not probed (probes could cost money): `endpoints=` lists them, chat by default |
| `url` | The server's root; the worker adds `/v1/...` | The API root including the version (`https://openrouter.ai/api/v1`) |
| `slots` | Required: match the server's parallel setting | 16 by default: keep it under the provider's rate limit |
| Auth | None | `key-env=`, `key-file=` or `auth=google`, and `header=` |
| `${NAME}` templates | No | In `url` and `header`, for `CLUSFER_VAR_*` and `allow-env=` variables |
| Registry | The full URL | Only the scheme and host (the path can carry settings such as a project id) |
| Engine metrics | Its `/metrics` is passed through at `/engines/<instance>/metrics` | Not passed through |

In both, the source is the server's own name for the model, and requests are sent with it
(`--model nemo=ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF:MXFP4,...`). `alias=`,
`tier=overflow` and `max-len=` work the same way.

### Remote APIs and the overflow tier

`engine=remote` makes a worker forward a model's jobs to an OpenAI-compatible API: OpenRouter,
Vertex AI, or a LiteLLM proxy in front of anything else (Bedrock, Azure OpenAI). The model keeps
your name in the queue and in `/v1/models`. The source is its name at the remote, and every
request is sent with that name.

```bash
# OpenRouter
export OPENROUTER_API_KEY=sk-or-...
clusfer worker --model 'qwen=qwen/qwen3-235b-a22b,engine=remote,url=https://openrouter.ai/api/v1,key-env=OPENROUTER_API_KEY,header=X-Title=clusfer'

# The same, served under OpenRouter's own name: callers that sent requests straight to OpenRouter
# keep their model names, and only the base URL and key change
clusfer worker --model 'qwen/qwen3-235b-a22b,engine=remote,url=https://openrouter.ai/api/v1,key-env=OPENROUTER_API_KEY'

# Vertex AI, with Google's credentials (see below)
export CLUSFER_VAR_PROJECT=my-project
clusfer worker --model 'gemini=google/gemini-2.5-flash,engine=remote,auth=google,url=https://aiplatform.googleapis.com/v1/projects/${CLUSFER_VAR_PROJECT}/locations/global/endpoints/openapi'

# A LiteLLM proxy (no Google auth needed, even for Vertex models behind it)
export LITELLM_KEY=sk-...
clusfer worker --model 'claude=bedrock-claude,engine=remote,url=http://litellm:4000/v1,key-env=LITELLM_KEY'
```

**Secrets never go on the command line**, where the process list and shell history would show
them:
- `key-env=VAR` reads the key from an environment variable once, at start.
- `key-file=PATH` reads it from a file and reads it again when the file changes, so a rotated
  Kubernetes Secret is picked up without a restart.
- `header=` cannot set `Authorization`.
- The registry, `clusfer status` and the logs show only the remote's scheme and host.

**Templates.** `url` and `header` values can take settings from the environment as `${NAME}`
(single-quote the spec so the shell leaves them alone). A spec may only use variables named
`CLUSFER_VAR_*`, or ones listed in `allow-env=NAME+NAME2`, so it cannot copy any other variable,
such as a key, to a remote. A variable that is not set is a startup error.

**Google credentials** (`auth=google`) come from wherever Google's application default
credentials are found, in this order:
1. The file `GOOGLE_APPLICATION_CREDENTIALS` names: a service account key, or the file
   `gcloud auth application-default login` writes.
2. That gcloud file in its usual place.
3. The metadata server, on GCE, on GKE with workload identity, or on Cloud Run.

The account needs the Vertex AI User role. Tokens are cached until five minutes before they
expire.

**Behavior.**
- *Model names.* The name is changed in JSON bodies (chat, completions, embeddings); speech to
  text forms are sent as they are, so for those use the remote's name as yours, or reshape them
  with a [request map](#request-maps), whose `$model` is the remote's name.
- *Endpoints.* A remote is not probed (the probes could cost money), so it is listed for chat
  unless `endpoints=` says more, such as `endpoints=chat+embeddings`.
- *Errors.* A 401 or 403 stops the instance taking jobs for a minute (the registry shows it
  failing) and puts the job back for another worker. A 429 puts the job back too.
- *Slots.* `slots` limits how many calls the worker makes at once; keep it under the remote's
  rate limit.

**Overflow.** With `tier=overflow`, an instance takes jobs from the model's queue only when the
model's other instances cannot keep up:
- none of them is healthy, or
- the oldest job has waited longer than `overflow-after` (10 s by default).

Put a paid API behind your own hardware under the same name, and the hardware does the work while
it keeps up:

```bash
# on your GPU machines
clusfer worker --model qwen=Qwen/Qwen3-8B,alias=ccr.qwen
# on one small machine
clusfer worker --model 'qwen=qwen/qwen3-8b,engine=remote,url=https://openrouter.ai/api/v1,key-env=OPENROUTER_API_KEY,tier=overflow,overflow-after=15s'
```

Requests for `ccr.qwen` stay on your hardware; `qwen` spills to OpenRouter under load. A few
things to know:
- The tier works with any engine, not only `remote`.
- Requests already pinned to an overflow instance (session affinity) still go to it.
- Reading the oldest job's age needs `$JS.API.STREAM.MSG.GET.JOBS` for the worker's NATS user
  (the production `nats.conf` has it). Without it, the worker times the wait itself from when it
  first sees jobs waiting.
- Two things to weigh first. Prompts sent to a remote leave your network. And a name stands for
  one quality level, so overflow to a different model only under a name your clients accept that
  for.

#### Token budgets

llama.cpp splits its context among its slots: with `slots=4,max-len=65536`, each request gets
64k tokens, and a 180k-token prompt is refused even with three slots idle. With `kv=shared`,
the slots share one cache (llama.cpp's `--kv-unified`), so one request can use all of it. But
nothing in llama.cpp stops two big requests from running together, and when the cache fills up
mid-answer, llama.cpp fails every request in the batch.

So with `kv=shared` (or `tokens=` for an external llama.cpp-compatible server) the worker keeps
a token budget. A job starts only when its prompt, counted with the engine's own template and
tokenizer, plus room for its answer (its `max_tokens`, else `reserve`), fits in what the
running jobs leave. Tokens come back when a job finishes. A job that does not fit:
- waits for room, holding its slot; waiting jobs start in the order they came;
- if it is still waiting `handoff-after` after it was queued, or could never fit, goes to the
  model's overflow instances, which take it at once (their `overflow-after` has passed already);
- with no healthy overflow instance, keeps waiting until its deadline (one that could never fit
  is answered 400).
- when the worker is stopping (SIGTERM), goes to the overflow instances at once, else back to
  the queue for another instance, so it does not hold up the drain.

```bash
# CCR: four slots sharing 256k tokens
clusfer worker --model 'qwen/qwen4-35b-a3b=unsloth/Qwen4-35B-A3B-GGUF:Q4_K_M,slots=4,kv=shared,tokens=262144'
# OpenRouter behind it, for what does not fit
clusfer worker --model 'qwen/qwen4-35b-a3b,engine=remote,url=https://openrouter.ai/api/v1,key-file=/etc/clusfer/openrouter.key,tier=overflow,overflow-after=15s'
```

A handed-off job keeps its id, reply subject and deadline, so the caller just waits for the
answer, from whichever worker gives it. Session affinity is a preference here: a pinned job is
handed off too. Counting a prompt costs a call to the engine (a few hundred milliseconds for a
long one); if that fails the worker estimates three bytes a token. Images in a prompt are not
counted, so leave some headroom. A worker with a budget publishes on `jobs.<model>.handoff`,
which the production `nats.conf` allows.

Before starting anything the worker checks that each instance's weights fit what it is given:
the size of the chosen quant's `.gguf` files or the `.safetensors` files, from the Hugging Face
listing (or a local file), against `tp × mem × GPU memory` for vLLM, the GPUs' memory for
llama.cpp, or the machine's memory on CPU and Apple. Too big for its GPUs is a startup error;
on CPU it is a warning (llama.cpp pages from disk), as is leaving under a tenth for the context
(a quarter on vLLM, which also needs room for activations and CUDA graphs: tune `mem=` and
`max-len=` if it runs out of memory at start).
Offline, or for URLs, the check is skipped.

The worker restarts an engine that exits (backoff up to a minute) and pulls only while its health
check passes. On shutdown it stops pulling, finishes the requests in hand, then stops its engines.
Engine output goes to the log under `clusfer::engine`; quieten it with
`CLUSFER_LOG_LEVEL=info,clusfer::engine=warn`.

A public model name stands for one quality level. Serve the same name from different engines or
quantizations only when they have been checked to answer alike.

### Request maps

Some servers speak OpenAI's API with differences: other field names, the audio as base64 JSON
instead of a form, settings every request should carry. And some callers expect fields another
API puts on its replies, such as OpenRouter's `usage.cost` and `provider`. `request-map=PATH`
names a JSON file, keyed by endpoint (`chat`, `completions`, `embeddings`, `responses`,
`rerank`, `transcriptions`, `translations`, `systemone`), that says what to send instead and
what to answer with. It works with any engine and is read once at start; a bad file is a
startup error. Deployments cannot set it.

Each entry has a `request` section, a `response` section, or both, with the same keys. Keys
written directly on the entry are its `request` section, as in maps from before 0.9.

| Key | What it does |
|---|---|
| `body` | The body to send, as a template (below), with only the fields the template names. |
| `strip` | Fields removed: `["models", "provider.only"]` (a dot reaches inside an object). |
| `defaults` | Fields added where the body has none (inside objects too). A value already there wins, so on requests defaults are a convenience, not a control. |
| `override` | Fields set whatever the body says. `"provider": {...}` replaces the whole value; a dotted key, `"usage.cost": 0`, sets one field inside an object, making the object if it is missing and keeping the rest. |
| `path` | Requests only: another path to send it to. |
| `max_bytes` | The largest body the section reshapes, in bytes (default 25 MiB). A larger request gets a 413, a larger reply a 502. Reshaping copies a body a few times over (base64 adds a third), so keep it near what the upstream accepts. |

A `response` section changes successful JSON replies; errors and other content (text, audio)
pass unchanged. A reply the section cannot reshape is answered 502 and not run again. In a
stream, every event goes through the section on its own, and a dotted key only lands on the
events that have its object: with `"usage.cost": 0`, the cost goes on the last event, the one
with the usage, while `"provider"` goes on every event. When a `response` section sets
anything under `usage`, the worker asks the engine for that last event
(`stream_options.include_usage`), so streams always end with one.

The model line can say the same without a file. A `map.` key is a path into the file, and its
value is what goes there:

| Model line | In the file |
|---|---|
| `map.chat.response.override.usage.cost=0` | `{"chat": {"response": {"override": {"usage.cost": 0}}}}` |
| `map.chat.response.defaults.provider=CCR-AI` | `{"chat": {"response": {"defaults": {"provider": "CCR-AI"}}}}` |
| `map.chat.request.strip=models+plugins` | `{"chat": {"request": {"strip": ["models", "plugins"]}}}` |
| `map.embeddings.request.path=/v1/embed` | `{"embeddings": {"request": {"path": "/v1/embed"}}}` |
| `map.chat.request.max_bytes=1000000` | `{"chat": {"request": {"max_bytes": 1000000}}}` |

Without the endpoint, `map.response.override.usage.cost=0` applies to every endpoint (on the
request side, to those whose requests are JSON, or whose entry has a `body`). Values for
`override`, `defaults` and `max_bytes` that are JSON (`0`, `true`, `[1,2]`) are that value;
anything else is a string. A `body` template needs the file, since the model line drops double
quotes. With a file as well, the line adds to it and wins: `override`, `defaults` and `strip`
add fields, `path` and `max_bytes` replace the file's. To make a self-hosted model's replies
look like OpenRouter's:

```bash
clusfer worker --model 'qwen/qwen4-35b-a3b=Qwen/Qwen4-35B-A3B-FP8,engine=vllm,map.response.override.usage.cost=0,map.response.override.provider=CCR-AI'
```

The same for chat and completions only, as a file:

```json
{"chat": {"response": {"override": {"usage.cost": 0, "provider": "CCR-AI"}}},
 "completions": {"response": {"override": {"usage.cost": 0, "provider": "CCR-AI"}}}}
```

Without a map, a remote gets every field the caller sends, including the provider's own
options (OpenRouter's `models` fallbacks, `plugins`, `provider`), billed to your key. A `body`
template, or `strip` plus `override`, is what limits that. The order is: template (or the
request as sent), then `strip`, `defaults`, `override`, and last the worker's own fields (a
LoRA selection, whisper.cpp's translate flag), which a map cannot remove.

In a `body` template, a string that is a whole reference is replaced:

| Reference | Is |
|---|---|
| `$name` | The request's field: a JSON field, or a form's text field (repeated fields, and `name[]`, become a list). It must be a single value or a list of them; an object needs `:json` |
| `$model` | The model's name at the engine (the spec's source for a remote) |
| `$name.base64`, `.ext`, `.name`, `.type`, `.size` | The uploaded file in form field `name`: its bytes in base64, its format (`wav`, `mp3`, from the file name or its type), file name, content type, size |
| `...:number`, `:int`, `:bool`, `:json`, `:string` | Converted (form fields are text) |

A reference to something the request lacks drops that member, and an object or list left empty
by that is dropped too. Other values are sent as written; `$$` starts a string that begins with
`$`. In a `response` section, `$name` is a field of the reply. A request that does not fit the map (a field that is not a number, an object where a value
belongs, a body that is neither JSON nor a form) is answered 400 and not retried; the message
repeats at most 64 characters of the caller's value. Endpoints without an entry go through unchanged.

Two maps ship in `deploy/request-maps/`:

```bash
# Pin OpenRouter's hosts for every caller (override), drop its fallback models, plugins, route
# and preset (strip), and use medium reasoning unless the caller asks otherwise (defaults)
clusfer worker --model 'qwen/qwen4-35b-a3b,engine=remote,url=https://openrouter.ai/api/v1,key-file=/etc/clusfer/openrouter.key,request-map=deploy/request-maps/openrouter-pinned-hosts.json'

# Speech to text with the audio as base64 JSON (OpenRouter takes forms up to 25 MB; JSON goes
# past that on its OpenAI and Groq hosts). A remote is not probed, so say what it answers.
clusfer worker --model 'openai/whisper-large-v3-turbo,engine=remote,url=https://openrouter.ai/api/v1,key-file=/etc/clusfer/openrouter.key,endpoints=transcriptions,request-map=deploy/request-maps/openrouter-transcriptions-base64.json'
```

## The API

`POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`, `/v1/rerank`,
`/v1/audio/transcriptions`, `/v1/audio/translations` and `/v1/systemone` pass the body to the
engine unchanged (the audio routes take OpenAI's multipart uploads; the gateway reads only the
`model` field). `GET /metrics` is described under
[Metrics](#metrics).

With `"stream": true` the engine's server-sent events reach the client as the engine sends them:
the worker forwards each chunk over NATS as a numbered frame, and the gateway passes it straight
on. Until the first chunk, a failure is retried on another worker as usual; after it, the client
already has part of the answer, so a failure ends the stream with an error event in OpenAI's shape
(`data: {"error": {...}}`). A gap in the frames (a lost NATS message) or 45 s with no frame (the
worker died; it sends a ping every 10 s while the engine is quiet) ends it the same way. Token
usage is counted from the stream's usage chunk (llama.cpp sends one; OpenAI-style engines when
asked with `stream_options.include_usage`).

### Embeddings, speech to text and OCR

Each model is listed with the endpoints it answers (`capabilities.endpoints` in `/v1/models`),
and a request to any other is refused at the gateway, so an embedding model never gets a chat.

**Embeddings and reranking.** vLLM finds out from the model itself. llama.cpp serves them only
when started for them, so say so: `--model embed=ggml-org/bge-small-en-v1.5-Q8_0-GGUF:Q8_0,endpoints=embeddings`
(or `endpoints=rerank` for a reranker such as `gpustack/bge-reranker-v2-m3-GGUF:Q8_0`). Such an
instance serves nothing else.

**Speech to text.** `engine=whispercpp` runs whisper.cpp's `whisper-server`. Build it once (a few
minutes; add `-DGGML_CUDA=ON` for NVIDIA), then give the worker a model:

```bash
git clone --depth 1 --branch v1.8.4 https://github.com/ggml-org/whisper.cpp && cd whisper.cpp
cmake -B build -DBUILD_SHARED_LIBS=OFF && cmake --build build -j --target whisper-server
clusfer worker --whisper-server build/bin/whisper-server --model stt=ggerganov/whisper.cpp/ggml-base.en.bin
curl $GW/v1/audio/transcriptions -H 'Authorization: Bearer dev-key' -F model=stt -F file=@speech.wav
```

The build is tuned to the CPU it was built on; add `-DGGML_NATIVE=OFF` to build for other
machines (an image, a fleet), or it dies with an illegal instruction there.

`response_format` (`json`, `text`, `srt`, `vtt`, `verbose_json`), `language` and `prompt` pass
through, and `/v1/audio/translations` reaches the same server with `translate=true` (use a
multilingual model such as `ggml-small.bin`; the `.en` ones only transcribe). Without `ffmpeg` on
the worker's PATH it takes WAV only; with it, any format. One `whisper-server` transcribes one file
at a time, so add `replicas=` for more at once (the CPUs are split between them). On a GPU, vLLM
serves Whisper models too (`--model stt=openai/whisper-large-v3-turbo`), and any server with the
same API (faster-whisper's, for one) joins as `engine=external,endpoints=transcriptions`.

**OCR.** A vision model reads documents through `/v1/chat/completions` with an image. PaddleOCR-VL
runs on llama.cpp, CPU included (about 4 s for a short receipt on 8 cores), or vLLM:

```bash
clusfer worker --model ocr=PaddlePaddle/PaddleOCR-VL-1.8-GGUF     # 1.8 GB with its vision projector
curl $GW/v1/chat/completions -H 'Authorization: Bearer dev-key' -d '{"model": "ocr", "messages": [{"role": "user",
  "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}, {"type": "text", "text": "OCR:"}]}]}'
```

It takes `OCR:`, `Table Recognition:`, `Formula Recognition:` and `Chart Recognition:` as the
prompt. The classic PaddleOCR pipeline (PaddleX serving's `/ocr`, with no `model` field) does not
speak this API and is not supported.

### System One decision models

`/v1/systemone` is the typed-decision API: a `state` and named questions (`noul`, `choice`,
`score`), answered with probabilities in one pass, no generated text. llama.cpp serves it for
decision-model GGUFs, and the worker finds it like any other endpoint, so such a model is listed
with `"endpoints": ["systemone"]` and its chat requests are refused at the gateway:

```bash
clusfer worker --model dec=ggml-org-dev/tiny-Decision-2.0-Kai-0.6B-for-testing-GGUF:Q4_0
curl $GW/v1/systemone -H 'Authorization: Bearer dev-key' -d '{"model": "dec", "state": "The cat sat on the mat.",
  "questions": {"animal": {"type": "noul", "instructions": "Is there an animal?"}}}'
```

A video System One server such as vidx's VideoJev service (`vidx-system1`) joins as an external
engine. It needs a `video` in every request, so it would refuse the probe; declare the endpoint
instead: `--model videojev,engine=external,url=http://127.0.0.1:8091,slots=4,endpoints=systemone`.
A `video.path` is read on the worker's machine. VideoJev ([arXiv 2610.18615](https://arxiv.org/abs/2610.18615))
encodes a video once and answers later questions from that cache, and all the questions in one
request in a single pass, so put a clip's questions in one request where you can. Its answers
name the clip it encoded; later questions that name that `clip` go to the same instance, and wait
for it when it is busy rather than move to one that has never seen the clip. Once the oldest question
waiting in that instance's own queue is older than `CLUSFER_MAX_QUEUE_AGE`, more questions about
its clips get 429, as a backed-up model queue does.

### Session affinity

Engines keep recent prompts cached: llama.cpp per slot (picking the slot whose prompt matches
best), vLLM across requests. Agents resend the whole conversation every turn, so the instance
that answered the last turn can skip most of the next one's prefill. The gateway remembers which
instance answered each conversation and sends its next request to that instance's own queue
(`jobs.<model>.<pin>`); every instance pulls from its own queue before the shared one.

A conversation is recognised by, in order: an `X-Session-Affinity` header, OpenAI's
`prompt_cache_key` field, or a hash of the start of the prompt (for chat, the messages through
the first user message; for `/v1/completions`, the first 4096 characters; for `/v1/systemone`,
the video's clip, path or URL, else the state), so clients need no setup. A System One answer's
`clip` id is remembered too, so a follow-up naming it reaches the server that has it cached. If the instance has not taken the request within `CLUSFER_AFFINITY_WAIT` (it is busy),
the request moves to the shared queue and any instance takes it; one that is unhealthy or gone is
not used at all. Each answer carries `x-clusfer-affinity`: `pinned`, `moved`, `new` (no instance
known yet) or `none` (no key, such as embeddings), and `/metrics` counts them per model
(`clusfer_affinity_total`). The map is per gateway (30 minutes, 100,000 conversations); with
several gateways behind a load balancer each learns its own.

When a client hangs up, streaming or not, the gateway cancels its job: it is removed from the
queue if no worker has it yet, and otherwise the worker closes the engine's connection, which
stops the generation and frees the slot. Such requests count as status `499` in the metrics.

`GET /v1/models` (and `/v1/models/<id>`) lists every model with at least one healthy instance in
the cluster, built from the registry rather than from the engines, with what the cluster knows
about it:

```json
{
  "id": "tiny", "object": "model", "created": 0, "owned_by": "clusfer",
  "max_model_len": 2048, "context_length": 2048,
  "capabilities": { "endpoints": ["chat", "completions", "responses"], "features": ["tools"] },
  "clusfer": {
    "instances": 2, "healthy": 2, "slots": 5,
    "sources": ["unsloth/SmolLM2-135M-Instruct-GGUF:Q4_K_M"],
    "engines": ["llamacpp"], "accels": ["cpu"], "regions": ["home"]
  }
}
```

Each worker probes its engines once they are healthy, with one-token requests to every endpoint
above and half a second of silence to the audio ones (only 2xx counts), so this works for any OpenAI-compatible engine. Features come from
llama.cpp's `/props` (tool calling, parallel tool calls, reasoning, vision, audio and video input)
or, for other engines, from a probe with `tools` (vLLM only accepts it with tool calling on).
Since a request can land on any instance, a model lists the endpoints and features *all* its
healthy instances have, and the smallest context any of them has. `sources` is what the
instances load (the Hugging Face repo and quant, a file or a URL), so more than one entry means
the name is served by different weights.

What the gateway writes itself (the model list and objects, error bodies, the mid-stream error
event) is checked in CI against [OpenAI's OpenAPI spec](https://github.com/openai/openai-openapi)
by `scripts/check-openai-spec.py`; errors carry OpenAI's `type`, `param` and `code` (such as
`model_not_found`, `invalid_api_key`, `rate_limit_exceeded`). Engine bodies pass through as the
engine wrote them.

| Situation | Answer |
|---|---|
| Engine answers 2xx or 4xx | That answer |
| Engine answers 5xx or is unreachable | Retried after 5 s, preferably on another worker; `502` after 3 tries |
| Worker dies mid-request | Redelivered after 60 s to another worker |
| Deadline passes | `504` |
| Oldest queued request older than `--max-queue-age` | `429` with `Retry-After` |
| No worker has the model registered | `404` |
| The model's instances do not answer that endpoint | `400`, naming the endpoints they do |
| Instances registered but none healthy (loading, restarting) | Queued until one is, or until the deadline |
| Stream breaks off after it started | An error event, then the stream ends |
| Client hangs up | Job removed from the queue, or stopped on its worker |

## Status

`clusfer status` (with the same NATS settings) shows the cluster: models with healthy instances,
slots, context, queue (waiting, running, oldest) and capabilities, then every instance with its
source, engine, GPUs, host and region. `--json` prints the same as JSON.

```
MODEL  HEALTHY  SLOTS  CONTEXT  WAITING  RUNNING  OLDEST  ENDPOINTS                   FEATURES
tiny   2/2      5      2048     0        0        -       chat,completions,responses  -

INSTANCE       STATUS   SOURCE                                      ENGINE    ACCEL  GPUS  SLOTS  HOST  REGION
home-a/tiny/0  passing  unsloth/SmolLM2-135M-Instruct-GGUF:Q4_K_M  llamacpp  cpu    -     2      vm    home
home-b/tiny/0  passing  unsloth/SmolLM2-135M-Instruct-GGUF:Q4_K_M  llamacpp  cpu    -     3      vm    home
```

## Deployments

Models given with `--model` are fixed when a worker starts. A worker started with `--managed`
also runs models it is told to from one place: a **deployment** names a model spec and where it
runs, either by worker name or by labels. Encode what a machine is in its labels (`cuda96gb`,
`pool=prod`) and deploy to that:

```bash
# on each GPU machine: opt in, say what it is, and say which models it may load
clusfer worker --managed --label cuda96gb --label pool=prod \
  --managed-sources 'Qwen/*,unsloth/*' --nats-url ...

# from anywhere, with a key that has the deploy scope
export CLUSFER_GATEWAY_URL=https://gw.example.com CLUSFER_DEPLOY_TOKEN=...
clusfer deploy 'qwen=Qwen/Qwen3-32B-FP8,engine=vllm,max-len=32768' --label cuda96gb --label pool=prod
clusfer deployments
clusfer workers
clusfer undeploy qwen
```

```
NAME  SPEC                                               TARGET                          WORKERS
qwen  qwen=Qwen/Qwen3-32B-FP8,engine=vllm,max-len=32768  label:cuda96gb,label:pool=prod  gpu-a serving; gpu-b installing
```

A deployment runs on every managed worker that has **all** its labels, plus every worker it
names (`--worker`). Workers that join later pick it up; removing it (or a label from the
deployment) drains and stops the model on the workers that ran it. Deployments live in a NATS KV
bucket (`CLUSFER_DEPLOY`, the desired state); each worker writes what it made of each one to
`CLUSFER_DEPLOY_STATUS` (`installing`, `starting`, `serving`, `unhealthy`, `failed` or
`refused`, with a reason) every minute, and an entry vanishes five minutes after its worker
stops. There is no controller: workers read the deployments themselves on every change and every
30 s, so a worker that was offline catches up when it reconnects. A deployment that fails to
start is tried again after 1 minute, doubling up to an hour.

**What a deployment may ask for is limited by the worker, not the deployer:**

- Only engines in `--managed-engines` (default `llamacpp`, `vllm`, `whispercpp`).
  `external` and `remote` cannot be deployed: they would point the worker at URLs and send it
  credentials.
- Only sources matching a glob in `--managed-sources` (`*` matches anything, `/` included;
  `?` one character). LoRA adapters must match too.
- Only these spec keys: `engine`, `slots`, `gpus`, `tp`, `replicas`, `mem`, `max-len`,
  `endpoints`, `threads`, `tier`, `overflow-after`, `kv`, `tokens`, `reserve`, `handoff-after`,
  `alias` and `lora`. No `args`,
  `url`, `header`, `auth` or key settings, so a deployment cannot pass flags to an engine or read
  the worker's environment.
- It must fit next to what already runs: the worker plans it with its `--model` models and its
  other deployments, and refuses one that would clash with a name, change how existing models
  share a GPU, or not fit its memory (`CLUSFER_FIT_CHECK`).

A refused deployment shows `refused` and why in `clusfer deployments`, and is looked at again on
every pass, so freeing room or fixing the spec is enough.

**The API** is on the gateway, under `/v1/clusfer/`, and needs a key or JWT with the `deploy`
scope (inference keys get 403):

| Method and path | |
|---|---|
| `GET /v1/clusfer/deployments` | Every deployment, each with `status`: one entry per worker |
| `GET /v1/clusfer/deployments/{name}` | One deployment |
| `PUT /v1/clusfer/deployments/{name}` | Create or replace: `{"spec": "...", "labels": [...], "workers": [...]}` |
| `DELETE /v1/clusfer/deployments/{name}` | Remove (204; 404 if there was none) |
| `GET /v1/clusfer/workers` | Workers with their name, labels, `managed`, accelerator and GPUs |

**Scopes.** A key in the keys file may run models (`inference`, the default), deploy them
(`deploy`), or both: `clusfer keys add ops --scopes deploy` prints
`ops = <sha256> deploy`. `CLUSFER_API_KEY` has both. With `CLUSFER_INSECURE_NO_AUTH`, no one can
deploy. JWTs (`CLUSFER_JWT_PUBLIC_KEY`, `CLUSFER_JWT_SECRET_FILE` or `CLUSFER_JWT_JWKS_URL`) carry scopes in a
space-separated `scope` claim (or an `scp` array), need `exp`, and are checked against
`CLUSFER_JWT_ISSUER` and `CLUSFER_JWT_AUDIENCE` when set; the caller shows in logs and as a
deployment's `updated_by` as `jwt:<sub>`.

**Keycloak (or any OpenID Connect provider).** Point the gateway at the realm's key set; it
picks each token's key by its `kid`, fetches the set again every hour and whenever a token names
a key it has not seen (at most every 30 s), so key rotation needs nothing on the gateway:

```bash
clusfer gateway \
  --jwt-jwks-url https://sso.example.com/realms/ops/protocol/openid-connect/certs \
  --jwt-issuer https://sso.example.com/realms/ops \
  --jwt-caller-claim preferred_username ...
```

In the realm, create client scopes named `inference` and `deploy` and assign them to the
clients that should have them: Keycloak lists a token's client scopes in its `scope` claim. To
check `aud` with `--jwt-audience`, add an audience mapper (Keycloak's default `aud` is
`account`). `sub` is a user's UUID, hence `preferred_username` for logs. The URL must be
`https` (plain `http` only to localhost). If the provider is down at start, the gateway starts
anyway and refuses JWTs until a fetch works; once it has keys, a failed fetch keeps them.

**Tokens without an identity provider.** `clusfer jwt` makes a key pair and signs tokens with
it. The gateway gets only the public key, so it can check tokens but not make them:

```bash
clusfer jwt keygen /etc/clusfer/jwt      # writes jwt.key (mode 600) and jwt.pub
clusfer gateway --jwt-public-key /etc/clusfer/jwt.pub --jwt-issuer ops ...
clusfer jwt sign --key /etc/clusfer/jwt.key --sub ci --scopes deploy --ttl 12h --iss ops
```

`jwt sign` prints the token; it also takes an existing PKCS#8 private key (Ed25519, P-256 or
RSA, e.g. from `openssl genpkey`) or `--secret-file` for HS256. Keep the private key off the
gateway, and give tokens the shortest TTL that works: there is no revocation short of
replacing the key pair.

## Metrics

Both commands export Prometheus metrics.

**Gateway**, at `/metrics` on the API listener, or only on `CLUSFER_METRICS_LISTEN` (an internal
address) when that is set:
- `clusfer_requests_total`, `clusfer_request_seconds_total` and `clusfer_tokens_total` per key,
  model and status;
- `clusfer_request_duration_seconds` (histogram) and `clusfer_requests_in_flight` per model;
- `clusfer_affinity_total` per model and placement;
- per model, from the registry and the queue: `clusfer_model_instances`,
  `clusfer_model_healthy_instances`, `clusfer_model_slots`, `clusfer_queue_waiting`,
  `clusfer_queue_running` and `clusfer_queue_oldest_seconds`.

**Worker**, only when `CLUSFER_METRICS_LISTEN` is set (a worker otherwise listens on nothing):
- `/metrics` has `clusfer_worker_jobs_total` per instance, model and result (`2xx`, `4xx`,
  `5xx`, `failed`, `retried`, `dropped`, `cancelled`), `clusfer_worker_job_seconds`
  (histogram), `clusfer_worker_jobs_in_flight`, `clusfer_worker_slots`,
  `clusfer_worker_engine_healthy` and `clusfer_worker_engine_restarts_total`;
- `/engines/<instance>/metrics` passes through the engine's own metrics, e.g.
  `/engines/gpu-1/qwen/0/metrics` for llama.cpp's `llamacpp:*` or vLLM's `vllm:*` (tokens per
  second, KV cache use, queue).

With `CLUSFER_METRICS_TOKEN`, scrapes need `Authorization: Bearer <token>` (Prometheus:
`authorization: {credentials: ...}`).

**Grafana:** import [`deploy/grafana/clusfer.json`](deploy/grafana/clusfer.json) (Dashboards → New →
Import) and pick your Prometheus data source. It has an overview row (request rate, 5xx share, p95
latency, queue, healthy instances, tokens, slot use, handoffs, engine restarts), then rows for
requests per model, status and key; the queue and capacity; and the workers' jobs by result and
instance, slot use and engine health. Filters for model, key and worker instance. Worker panels
need the workers scraped too. `deploy/grafana/generate.py` writes the JSON; change that and rerun
it rather than editing the JSON.

## How it works

Each request is one JetStream message on `jobs.<model>`, in a work-queue stream `JOBS`; every
worker serving a model shares one durable pull consumer, `w-<model>`, and each instance also has
its own, `p-<model>-<pin>`, for requests pinned to it. The stream republishes each job's headers
on `notify.<subject>`, which wakes idle instances; they then take jobs, their own queue first,
only as many as they have free slots, so fast and slow machines balance themselves. A worker says
when it takes a job, so a pinned job is moved only if nobody has it. It posts the body to
its engine, publishes the engine's status and body to the gateway's reply subject (or, for a
streamed answer, a start frame, the chunks and an end frame), then acknowledges the job. A gateway
whose client went away publishes on `cancel.<job id>`. A request or reply body too big for one
NATS message (1 MiB by default) goes through the JetStream object store `bodies`, and the
message names the object; the gateway deletes them when the request ends, and the bucket drops
anything left behind after 15 minutes. Subjects, headers and stream settings are all in `crates/clusfer-proto`.

Every worker embeds a [Lictor](https://github.com/wankdanker/lictor) agent on its own NATS
connection and registers each instance (service `clusfer`, namespace `clusfer`) with its model,
engine, hardware, slots, context and capabilities in metadata, and an HTTP check on the engine's
health URL. The gateway reads the same registry from an in-memory catalog. A worker that stops
leaves at once; one that dies drops out when its lease ends (30 s). With the default bucket prefix
`LICTOR`, a Lictor deployment on the same NATS shows the instances too (`lictor discover clusfer`).

| Crate | |
|---|---|
| `clusfer-proto` | Subjects, headers, job and reply encoding, stream and consumer settings, registry metadata |
| `clusfer-worker` | Model specs, hardware detection, engine install, placement and supervision, capability probes, registration, the pull loop |
| `clusfer-gateway` | The HTTP API, keys, models from the registry, queue checks, metering |
| `clusfer` | The binary and its CLYOPS command line |

## Development

```bash
cargo test --workspace     # integration tests need nats-server on PATH; they skip without it
CLUSFER_REQUIRE_NATS=1 cargo test --workspace     # fail instead of skipping
CLUSFER_E2E_LLAMACPP=1 cargo test -p clusfer --test llamacpp     # real llama.cpp; downloads ~160 MB
CLUSFER_E2E_WHISPERCPP=~/whisper.cpp cargo test -p clusfer --test whispercpp     # a built whisper.cpp; downloads 78 MB
./scripts/install-nats-server.sh v2.15.4 /tmp/nats     # prints the directory to add to PATH
./scripts/package.sh x86_64-unknown-linux-musl dist    # a release build, as the release workflow does
```

Pushing a `v*` tag runs `.github/workflows/release.yml`: it builds every platform, publishes a
GitHub release with `SHA256SUMS`, and pushes the multi-arch image. Run it by hand from the Actions
tab to build everything without publishing. Linux builds need `cargo-zigbuild` (and zig),
`cargo-deb` and `cargo-generate-rpm`.

## Roadmap

What is left, roughly in order:

1. **vLLM on a GPU:** a first run on an NVIDIA machine (the path is built and unit-tested, but
   has not served a request on real hardware), then ROCm vLLM on AMD.
2. **Kubernetes manifests:** NATS and the gateway as plain Kustomize manifests for Flux GitOps,
   with NATS accounts for gateways, workers and Lictor.
3. **Load and resilience:** replay recorded traffic at 8 to 64 slots per model, measure
   throughput and latency, kill workers and a NATS node under load, and compare answer quality
   with a hosted provider.
4. **Per-key limits:** a concurrency limit per API key is in (`CLUSFER_KEY_MAX_IN_FLIGHT`, the
   same for every key); quotas and per-key settings come before shared or commercial workloads
   use one gateway.

## License

MIT. See [LICENSE](LICENSE).
