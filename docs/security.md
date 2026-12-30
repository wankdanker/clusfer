# Running clusfer securely

The quick start (`nats-server -js`, `CLUSFER_API_KEY=dev-key`, the `deploy/docker/compose.yaml`
example) has no NATS authentication, no TLS and a fixed API key. That is fine on a laptop or a
trusted lab network and nowhere else. This guide covers what changes for production. Nothing in
it changes the quick start: every hardening step is a setting or a config file.

[`deploy/docker/production/`](../deploy/docker/production/) puts it all together: NATS with
TLS and a user per role, the gateway behind Caddy for HTTPS, API keys from a file, and metrics
on an internal port with a token.

## Trust model

Know who sees what before deciding what to lock down.

| Part | Sees | Can do |
|---|---|---|
| Gateway | Every request and answer, API key hashes | Enqueue and cancel jobs, read the registry, write deployments |
| NATS | Every request and answer (in memory, and on disk for queued jobs and large bodies) | Everything; it is the cluster's core |
| A worker | Every request and answer of the models it pulls, and large bodies in the object store | Answer jobs (correctly or not), register instances, read queued jobs of any model |
| An engine | The requests its worker gives it | Whatever the engine software does; it runs with the worker's rights |
| A client | Its own requests and answers | Spend capacity under its API key |

**Workers must be trusted.** A worker reads prompts in plain text, because the engine needs
them, and the answer it returns is taken as the model's answer. A worker could log prompts,
return wrong answers, or register instances that attract traffic. NATS permissions (below)
keep workers from enqueuing or cancelling jobs and from touching other streams, but within the
queue a worker user can pull any model's jobs. One exception to enqueuing: a worker may publish
on a model's handoff subject (`jobs.<model>.handoff`), to pass a job it cannot fit in its token
budget to the model's overflow instances, so a rogue worker could queue work there, on a paid
API. Drop `jobs.*.handoff` from the worker user if no worker has a token budget. So:

- Run workers only on machines you control or rent with that trust (your VMs, your RunPod
  account), never on a volunteer's machine.
- If some workers are less trusted than others, give them their own NATS user whose consumer
  permissions name only their models (`$JS.API.CONSUMER.CREATE.JOBS.w-<model>.>` and
  `$JS.API.CONSUMER.MSG.NEXT.JOBS.w-<model>`, plus the same for each instance's pinned consumer
  `p-<model>-<pin>`, listed one by one since NATS wildcards match whole tokens), or a separate
  cluster.
- Workers download and run software: llama.cpp release builds and uv (both pinned and checked
  against SHA-256 sums), vLLM from PyPI (pinned version), and model weights from Hugging Face.
  Use `CLUSFER_LLAMA_SERVER` / `CLUSFER_VLLM` to run builds you vetted, and pre-bake images with
  `--install-only`. Engines bind to `127.0.0.1` only.

## NATS

NATS carries every prompt and answer, so it is the first thing to lock down.

**Authentication.** Give each role its own user: gateways, workers, and an observer for
`clusfer status` and dashboards. [`nats.conf`](../deploy/docker/production/nats.conf) uses
passwords from environment variables. NKeys or JWT creds files are stronger (nothing secret is
sent to the server); clusfer accepts all of them:

| Setting | |
|---|---|
| `CLUSFER_NATS_USER`, `CLUSFER_NATS_PASSWORD` | User and password |
| `CLUSFER_NATS_TOKEN` | Token |
| `CLUSFER_NATS_NKEY` | NKey seed file |
| `CLUSFER_NATS_CREDS` | JWT creds file (operator mode) |

**TLS.** Turn on the `tls` block and connect with `tls://`. Clients check the server against
`CLUSFER_NATS_TLS_CA` (or the system roots). The server certificate must name the host the
clients dial (`nats` inside the compose network, the public name for remote workers). For
**mutual TLS**, set `verify: true` in the server's `tls` block and give each client
`CLUSFER_NATS_TLS_CERT` and `CLUSFER_NATS_TLS_KEY`; a client without a certificate signed by
the CA is refused at the handshake. A test CA, for trying it out:

```bash
openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj /CN=clusfer-ca -keyout ca.key -out ca.crt
openssl req -newkey rsa:2048 -nodes -subj /CN=nats -keyout server.key -out server.csr
printf 'subjectAltName=DNS:nats,DNS:nats.example.com\n' > san.ext
openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial -days 365 -extfile san.ext -out server.crt
```

Make them outside the deployment directory and copy only `ca.crt`, `server.crt` and
`server.key` into `tls/`. Keep `ca.key` offline: whoever holds it can mint certificates every
client trusts (and, with `verify: true`, client certificates the server accepts). The
repository's `.gitignore` and `.dockerignore` leave out the production `.env`, `tls/` and
`keys/`, but don't rely on that alone.

**Permissions.** `nats.conf` lets each user publish only to the subjects it uses, and lists
JetStream's API stream by stream (`JOBS`, the object store `OBJ_bodies`, the registry's
`KV_LICTOR_*` buckets), so no clusfer user can create, change or delete any other stream:

| User | Publishes | Subscribes |
|---|---|---|
| `gateway` | `jobs.>`, `cancel.>`, and the JetStream API for `JOBS` (including reading the oldest waiting job, for the queue-age 429), `OBJ_bodies` and the registry | `replies.>`, `_INBOX.>` |
| `worker` | `replies.>`, `jobs.*.handoff`, acks on `JOBS`, consumers on `JOBS`, the object store and the registry | `notify.jobs.>`, `cancel.>`, `_INBOX.>` |
| `observer` | Queue sizes on `JOBS` and the registry, read-only; no job contents (so `clusfer status` shows `?` for the oldest job's age, and NATS logs a refused `$JS.API.STREAM.MSG.GET.JOBS` when it runs during a backlog) | `_INBOX.>` |

A test in CI (`production_nats_permissions` in `crates/clusfer/tests/cli.rs`) runs this
`nats.conf` with TLS and checks that a gateway, a worker and `clusfer status` work under these
users, including the 429 for a backed-up queue and status during a backlog, with no
permission violation but that expected one. If the gateway
cannot read the oldest job it logs a warning and stops answering 429 for queue age.
If you change `CLUSFER_REGISTRY_BUCKETS`, rename `LICTOR_` in the config to match. If NATS also
serves other applications, give clusfer its own account so their subjects never meet.
Registry namespaces (`CLUSFER_REGISTRY_NAMESPACE`) separate service discovery only: they are
not a security boundary. Use separate NATS accounts or clusters when workloads must be isolated
from each other.

**At rest.** Queued jobs and large bodies are stored by JetStream (jobs until answered, at most
10 minutes; bodies are deleted after use and expire after 15 minutes). To encrypt the store,
add `cipher: chachapoly` and `key: $JS_KEY` to the `jetstream` block.

**Monitoring port.** Bind NATS's HTTP monitoring (`http:`) to localhost or an internal network.

## Network

- **Workers listen on nothing** unless `CLUSFER_METRICS_LISTEN` is set; they connect out to
  NATS. Engines bind to `127.0.0.1`.
- **NATS** is the only port workers need: 4222, TLS only. Restrict it by source address where
  you can (cloud firewall, security group).
- **The gateway** should not face the internet directly: put it behind a TLS-terminating proxy
  (below) and expose only that.
- **Metrics** go on an internal address (below).

## API keys

- Use a keys file (`CLUSFER_KEYS_FILE`): one `key_id = sha256 [scopes]` line per client, made
  with `clusfer keys add <id>` (add `--scopes deploy` for an operator key; see
  [Deployments](#deployments)). The file holds hashes only; the key is printed once. The key id
  appears in metrics and usage logs, so name keys after clients.
- The file is read at start, so rotating a key takes two restarts (or rolling restarts of
  the gateway replicas): add the new key's line and restart; move the client to the new key;
  remove the old line and restart again.
- `CLUSFER_API_KEY` (one key) is for testing; `CLUSFER_INSECURE_NO_AUTH` is for development
  only and must never be set on a reachable gateway.
- There are no per-key quotas or concurrency limits yet: one client can use all the capacity
  (the queue answers 429 once a model's oldest job waits past `CLUSFER_MAX_QUEUE_AGE`). Until
  then, give untrusted or shared workloads their own gateway and models.

## Deployments

A key or JWT with the `deploy` scope decides what managed workers run, so treat it like an
operator credential: give it to people and automation that manage the fleet, never to an
application, and keep inference keys inference-only (the default). Open access
(`CLUSFER_INSECURE_NO_AUTH`) can never deploy.

With `CLUSFER_JWT_JWKS_URL`, whoever controls the identity provider (or its URL) can mint
deploy tokens: fetch it over `https` only (clusfer refuses plain `http` except to localhost, and
does not follow redirects), and limit who may get the `deploy` client scope in it.

With `clusfer jwt keygen`, keep the private key where tokens are issued, never on the gateway
(it needs only the `.pub`), and sign short-lived tokens: a token stays valid until its `exp`,
and the only way to revoke tokens early is a new key pair.

A deployer still cannot make a worker do more than its owner allowed. Workers take deployments
only with `--managed`, and then only:

- from the engines in `--managed-engines` (never `external` or `remote`, which would let a
  deployment point the worker at a URL and send it the worker's credentials);
- sources matching `--managed-sources` globs, LoRA adapters included (keep them to
  organizations you trust: weights are code-adjacent, and llama.cpp and vLLM parse them);
- a fixed set of spec keys, with no `args`, `url`, `header`, `auth`, `key-env`, `key-file`,
  `allow-env`, `request-map` or `map.` keys, so a deployment cannot add
  engine flags, read the worker's environment, name a file on it or rewrite its traffic.

In NATS, only the gateway user can write the `CLUSFER_DEPLOY` bucket. Worker users read it and
write `CLUSFER_DEPLOY_STATUS` only, so a compromised worker cannot deploy to the others. With a
NATS user per worker, narrow its status permission to `$KV.CLUSFER_DEPLOY_STATUS.<worker>.>`
so it cannot report for another. The bucket keeps 10 revisions of each deployment with the
caller and time, for an audit trail.

## HTTPS

The gateway speaks plain HTTP. Terminate TLS in front of it: Caddy (as in the production
compose, which also gets the certificate), nginx, or a cloud load balancer. For streamed
answers, turn off response buffering (`flush_interval -1` in Caddy, `proxy_buffering off` in
nginx) and allow long requests (up to `CLUSFER_REQUEST_TIMEOUT`, 5 minutes by default).

## Metrics

`/metrics` shows model names, API key ids and traffic. On the gateway, set
`CLUSFER_METRICS_LISTEN` to an internal address: `/metrics` then leaves the public API listener.
Set `CLUSFER_METRICS_TOKEN` on gateways and workers to require `Authorization: Bearer <token>`.
A worker's `/engines/<instance>/metrics` passes through its engine's metrics under the same
token.

## Remote APIs

A worker with `engine=remote` sends prompts to a provider outside your network: check that the
provider's terms (retention, training on inputs, region) suit the data before routing to it,
and prefer an alias that stays on owned hardware for data that must not leave.

Its credentials stay out of specs, logs and the registry:
- API keys come from an environment variable (`key-env=`) or a file (`key-file=`, re-read when
  it changes), never from the command line.
- Google access tokens come from application default credentials. On GKE, workload identity
  avoids key files altogether.
- `${NAME}` templates in `url` and `header` may only read `CLUSFER_VAR_*` variables or ones the
  spec lists in `allow-env=`, so a spec cannot send another variable to a remote.
- The registry records only the remote's scheme and host.
- The worker warns when a key would go over plain `http://` to anything but localhost.
- Workers do not follow redirects from an engine, so a `header=` key cannot be carried to
  another host.

What callers can send through to a remote is your decision, not the provider's:
- Without a request map, every field a caller sends reaches the provider. On OpenRouter that
  includes `models` (fallback models, which may cost far more), `plugins` (web search, billed),
  and `provider` (which hosts, and their data policies). Any key holder can use them on your
  account.
- A [request map](../README.md#request-maps) limits it: a `body` template sends only the fields
  it names; `strip` removes fields and `override` replaces them. `defaults` do not limit
  anything: the caller's own value wins. `deploy/request-maps/openrouter-pinned-hosts.json`
  pins the hosts and strips the fallback and plugin fields.
- Reshaping costs memory: a base64 map holds a request about four times over while it works.
  `max_bytes` (25 MiB by default) caps what a map takes; set `slots` with that in mind on small
  machines.

## Logs

The gateway logs one line per request with the key id, model, status, worker, token counts and
timings, not the prompt or the answer. Engines' own output is forwarded into the worker's log;
llama.cpp and vLLM do not log prompts at their default levels, so keep them there.

## Checklist

- [ ] NATS: a user (or NKey, or creds) per role, with `nats.conf`'s permissions
- [ ] NATS: TLS on, `tls://` URLs, clients checking the CA; mutual TLS if workers are remote
- [ ] NATS: monitoring port internal; port 4222 limited by source where possible
- [ ] Gateway: keys file, no `CLUSFER_INSECURE_NO_AUTH`, behind an HTTPS proxy
- [ ] Deployments: `deploy` scope only on operator keys; managed workers with narrow `--managed-sources`
- [ ] Metrics: internal listener and a token
- [ ] Workers: only on trusted machines; separate NATS users if trust differs
- [ ] Engines: vetted builds (`CLUSFER_LLAMA_SERVER`, `CLUSFER_VLLM`) or pinned images
- [ ] Remote APIs: keys in `key-env`/`key-file` (or workload identity), providers' data terms checked
- [ ] Remote APIs: a request map that pins or strips the provider's routing and paid options
