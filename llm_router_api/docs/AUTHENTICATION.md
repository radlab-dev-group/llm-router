# Authentication & Authorization

API-key-based authentication with per-endpoint policies, rate limiting, audit trail, and Prometheus metrics.

**Enabled by default: `LLM_ROUTER_AUTH_ENABLED=false`** — set to `"true"` to enforce authentication.

---

## Architecture

```
Client Request → AuthMiddleware → Key Store Lookup → Permission Engine → Rate Limiter → Endpoint
               → Audit Bridge → AnyRequestAuditor
               → AuthMetrics → Prometheus
```

### Components

| Component             | Module                         | Purpose                                     |
|-----------------------|--------------------------------|---------------------------------------------|
| **Key Store**         | `core/auth/key_store/`         | Vault, Redis, or in-memory key storage      |
| **Permission Engine** | `core/auth/policies/engine.py` | Resolve key → policy → endpoint permissions |
| **Rate Limiter**      | `core/auth/rate_limiter.py`    | Redis-backed sliding window rate limiter    |
| **Key Generator**     | `core/auth/key_generator.py`   | Generate keys in `sk-llmr-live-` format     |
| **Audit Bridge**      | `core/auth/audit.py`           | Bridge auth events → AnyRequestAuditor      |
| **Metrics**           | `core/auth/metrics.py`         | Prometheus counters & histograms for auth   |
| **Middleware**        | `core/auth/middleware.py`      | Flask before_request hook                   |

---

## Environment Variables

All environment variables are documented in **[ENV_DEFINITIONS.md](./ENV_DEFINITIONS.md)**. Auth-specific vars start
with `LLM_ROUTER_AUTH_*`.

---

## CLI Commands

### Key Management

```bash
# Generate a new key (persists to seed file when --store memory)
llm-router auth key generate --policy developer --store memory

# List all keys
llm-router auth key list --store memory

# Delete a key
llm-router auth key delete key-id

# Disable a key (revokes access immediately)
llm-router auth key disable key-id [--store memory]

# Enable a previously disabled key
llm-router auth key enable key-id [--store memory]

# Rotate a key (the old key keeps working for --grace seconds; see Key rotation)
llm-router auth key rotate key-id --grace 3600
```

### Policy Management

```bash
# List builtin policies (custom ones are marked with "(custom)")
llm-router auth policy list

# Create a new policy — inline JSON, from a file, or from stdin (-)
llm-router auth policy create my-team '{"can_access": true, "rate_limit": 120}'
llm-router auth policy create my-team --file my-team.json
cat my-team.json | llm-router auth policy create my-team --file -
```

> Custom policies are persisted to `$LLM_ROUTER_AUTH_CUSTOM_POLICIES_FILE`
> (default: `~/.llm-router/configs/auth/custom-policies.json`) and resolved by
> the server without a restart.

### Rate Limit

```bash
# List available rate-limit presets
llm-router auth rate-limit list

# Apply a rate-limit preset to an existing key
llm-router auth rate-limit apply key-id --preset pro

# Remove rate-limit override from a key (revert to global default)
llm-router auth rate-limit remove key-id
```

---

## Seed File (Memory Store)

When using `--store memory`, keys are stored in process memory — they are **lost on restart**. To persist keys across
restarts (and between the CLI and router processes), use a seed file.

### Seed File Format

The seed file is a JSON array. Each record must carry a verifiable credential:
a `key_hash` (+`key_index`) pair, or — for legacy files only — a `key_plain`
which is **hashed at load time and never written back**. Plaintext keys are never persisted.

| Field             | Type    | Description                                                     |
|-------------------|---------|-----------------------------------------------------------------|
| `key_id`          | `str`   | Unique identifier for this key                                  |
| `key_hash`        | `str`   | bcrypt hash of the plaintext key (the verifiable credential)    |
| `key_index`       | `str`   | SHA-256 of the plaintext key — O(1) lookup index (locator only) |
| `key_prefix`      | `str`   | First 12 characters of the plaintext key (shows the full `sk-llmr-live` prefix) |
| `policy_name`     | `str`   | Name of the default policy to apply                             |
| `policy_override` | `dict`  | Inline policy override (takes precedence over the named policy) |
| `is_active`       | `bool`  | Whether the key is currently valid                              |
| `expires_at`      | `float` | Expiry timestamp (`null` = no expiry)                           |
| `created_at`      | `float` | Unix timestamp of key creation (auto-generated if omitted)      |
| `last_used_at`    | `float` | Last successful authentication time                             |
| `rotate_at`       | `float` | Scheduled rotation time                                         |
| `grace_until`     | `float` | Key remains valid until this time after rotation                |
| `rotated_to`      | `str`   | Id of the key that replaced this one (set on the retired key)   |
| `metadata`        | `dict`  | Arbitrary metadata (team, cost_center, etc.)                    |

```json
[
  {
    "key_id": "manual-key-001",
    "key_hash": "$2b$12$Kx7Q2m...bcrypt-hash.../",
    "key_index": "9f2c...sha256-hex...",
    "key_prefix": "sk-llmr-live",
    "policy_name": "developer",
    "is_active": true,
    "expires_at": null,
    "created_at": 1718000000,
    "last_used_at": null,
    "rotate_at": null,
    "grace_until": null,
    "metadata": {},
    "policy_override": {
      "rate_limit": 300
    }
  },
  {
    "key_id": "manual-key-002",
    "key_hash": "$2b$12$Pq8W3n...bcrypt-hash.../",
    "key_index": "1a4d...sha256-hex...",
    "key_prefix": "sk-llmr-live",
    "policy_name": "chat",
    "is_active": true,
    "expires_at": 1750000000,
    "created_at": 1718000000,
    "last_used_at": null,
    "rotate_at": null,
    "grace_until": null,
    "metadata": {
      "team": "backend"
    }
  }
]
```

### How It Works

- **On router startup**: `MemoryKeyStore` reads the seed file and loads all keys into memory.
- **After CLI key operations**: `generate`, `delete`, and `rotate` automatically write back to the seed file.
- **No restart needed**: Changes made via CLI are visible to the router on the next request (the router reloads the seed
  file on each request via the middleware).

### Default Location

`~/.llm-router/configs/auth/memory-keys.json`

---

## Permission Engine

The permission engine resolves `key → policy → endpoint permissions`. Authorization is **default-deny**: an endpoint is
reachable only if the key's policy explicitly grants the endpoint's permission *type*.

1. **Public endpoints** — always bypass auth (health checks, version, etc.)
2. **Key authentication** — O (1) SHA-256 index lookup + constant-time `bcrypt.checkpw`
3. **Key validity** — check active flag, expiry, rotation, grace period
   (a key retired by a rotation is still live until `grace_until` — see [Key rotation](#key-rotation))
4. **Policy resolution** — named policy or inline override (an unknown policy name grants *nothing*)
5. **Type gate** — the endpoint's required type (e.g. `chat`, `embedding`)
   must be in the policy's `allowed_types`
6. **IP whitelist** — if the policy sets `ip_whitelist`, the client IP (resolved per `LLM_ROUTER_TRUSTED_PROXIES`) must
   match
7. **Monthly budgets** — if the policy sets `budget_monthly_tokens` and/or `budget_monthly_cost_usd`,
   what the key has already used this month (read from the usage ledger) must be below it. See
   [Token budget](#token-budget)
8. **Endpoint permission** — per-endpoint + per-model refinement
9. **Rate limit** — sliding window check per key+IP

### Builtin Policies

| Policy      | Access    | Description                          |
|-------------|-----------|--------------------------------------|
| `developer` | All types | Full access to all endpoint types    |
| `admin`     | All types | Admin access                         |
| `chat`      | Chat      | Chat completion endpoints            |
| `embedding` | Embedding | Embedding endpoints                  |
| `anthropic` | Anthropic | Anthropic messages endpoint          |
| `ollama`    | Ollama    | Ollama endpoints                     |
| `builtin`   | Builtin   | Built-in endpoints (translate, etc.) |

> **Note (breaking):** a policy with an empty/missing `allowed_types` grants
> no access. Existing keys on `developer`/`admin` are unaffected; keys with
> custom policies should be checked against their endpoint needs.

### Token budget

A policy may cap what a key may spend in a month, **in tokens or in money** (or both):

```bash
llm-router auth policy create team-a '{
  "can_access": true,
  "allowed_types": ["chat", "embedding"],
  "rate_limit": 120,
  "budget_monthly_tokens": 50000000,
  "budget_monthly_cost_usd": 250.0
}'
llm-router auth key generate --policy team-a
```

The check is the 7th step of the engine above: when `used >= budget_monthly_tokens` **or**
`spent >= budget_monthly_cost_usd` the request is denied with `403` / `endpoint_denied_by_policy`,
exactly like any other policy miss.

Two limits rather than one, because tokens and dollars are not the same unit: 1M tokens served by
a local vLLM cost nothing, 1M tokens of an Opus deployment cost $75. A key that should never run
away with the meter sets both; a key that may use expensive models freely but not *too much of
them* sets only the cost one. `0` is a limit (nothing may be spent), an absent block is no limit.

Both fields are also read from `policy_override`, which the CLI writes — before, an override parsed
key by key and silently dropped anything it did not know about.

**What "used" means.** Not a field of the key record — the **usage ledger** in the auth Redis
(`llm-router:usage:<key_id>:<YYYY-MM>`), which every completed request adds to. The middleware
reads it before the policy check, so:

* it costs **one Redis round trip per authenticated request** (`HGET` on the current bucket) for
  both dimensions at once — the tokens and the money of the same request must not straddle a write;
  a ledger that is off (`LLM_ROUTER_USAGE_TRACKING=false`) or unreachable skips the read and falls
  back to the stored `budget_tokens_used`, which is `0` unless something else increments it;
* the month rolls over on its own — the period is part of the key name, so there is no reset job;
* the read happens **before** the request is served, so a burst of concurrent requests can
  overshoot the limit by whatever is in flight. It is a budget, not a mutex.

**Closing that window.** `LLM_ROUTER_USAGE_BUDGET_RESERVE` (on by default) makes an authenticated
request *hold* a slice of the budget before it is dispatched, in a bucket of its own
(`llm-router:usage:res:<key_id>:<YYYY-MM>`, `LLM_ROUTER_BUDGET_RESERVE_TOKENS` tokens or the
request's own `max_tokens`). The check and the hold happen in **one Lua script** — reading the
total and adding to it as two round trips would be exactly the race the hold exists to close —
and the ledger counts the hold as spent, so the next concurrent request sees it.

The hold is handed back when the answer reports what it really used. A request that never gets
there (every provider failed, the worker died) keeps its hold until the reservation bucket
expires an hour later, which is why the holds live apart from the settled counters rather than in
them: a hold is not history, and it must be allowed to disappear.

When a hold does not fit, the answer is **`429` / `budget_exceeded` with `Retry-After`** rather
than the `403` of an exhausted budget — the budget is not spent, the requests in flight are.
The reservation covers the **token** budget only: the price of the provider that will answer is
not known until it answers, so the cost budget is checked against settled usage alone.

**Reading it back.** The same numbers are what the client sees:

```bash
curl -H "Authorization: Bearer $KEY" http://localhost:8000/api/usage
llm-router usage show --key-id key-abc --by-model
llm-router usage show --by-key            # every key, per‑model rows
llm-router usage clear --period 2026-11   # delete one month's buckets
```

`GET /api/usage` reports the calling key by default (another key with `?key_id=`, a closed month
with `?period=2026-11`), adds a `budget` block for the caller's own view, and is mapped to the
`builtin` permission type — so a key needs `builtin` in its `allowed_types` to read it.
`?by_key=true` adds a `keys` array with every key's totals and per‑model rows, and
`?by_provider=true` attaches each model's per‑provider rows to its `by_model` row.  The `DELETE`
on the same route (also `builtin`) deletes the ledger buckets of one period — `?period=`, or
`?all_periods=true` for every month — and is the server‑side half of `llm-router usage clear`.

| Field                  | Meaning                                                    |
|------------------------|------------------------------------------------------------|
| `requests`             | Responses recorded for the key in the period                |
| `input_tokens`         | Prompt tokens                                              |
| `cached_tokens`        | The part of the prompt the provider's prefix cache served — a subset of `input_tokens`, not an addition to it (0 before the field existed) |
| `output_tokens`        | Completion tokens                                          |
| `input_cost_usd`       | What the input tokens cost alone, from the `input` price (0 before the split existed) |
| `cached_cost_usd`      | What the cached tokens cost alone, at the `cache` price — a subset of `input_cost_usd`, the same way `cached_tokens` is a subset of `input_tokens` (0 before the field existed) |
| `output_cost_usd`      | What the output tokens cost alone, from the `output` price |
| `cost_usd`             | Cost from the answering provider's `pricing` block (0 when unpriced) |
| `budget`               | `monthly_tokens` / `used` / `remaining` / `exceeded`, plus `monthly_cost_usd` / `cost_used` / `cost_remaining` / `cost_exceeded` when the policy declares a cost budget |
| `by_model`             | Fleet-wide per-model roll-up (skip with `?by_model=false`); `by_provider` rows under each with `?by_provider=true` |
| `keys`                 | Per-key rows with each key's totals and `by_model` breakdown (only with `?by_key=true`) |
| `backend`              | `redis` or `memory` (no auth Redis configured)              |

---

### Key rotation

```bash
llm-router auth key rotate key-abc --grace 3600
```

A rotation writes **two records**, and the overlap between them is the whole point.

The **successor** (`key-abc-rotated-<unix>`) is the same tenant with a new secret: it inherits the
policy, the `policy_override`, the `expires_at` and the `metadata` of the key it replaces, and it
starts with clean rotation state — not already retired.

The **old key** is retired: `is_active: false`, `rotate_at` set to the moment of the rotation,
`grace_until = rotate_at + grace`, and `rotated_to` pointing at the successor.

| Old key state              | What the old plaintext gets                  |
|----------------------------|----------------------------------------------|
| `grace_until` in the future | **the request is served** (and the warning below is logged once per key per hour) |
| `grace_until` passed        | `401` `key_rotated`                          |
| disabled, never rotated     | `401` `key_inactive`                         |

**Why the lookup index survives.** The `sha256(plaintext) → key_id` index of every store used to be
*deleted* on rotation, which read as "the old key stops working" — and it did, instantly: the
middleware decides on grace from the record it looked up, and a deleted index means no record, so
`grace_until` was never read and the window closed before it started. All three backends now keep
the index and retire the record instead. The window is a window only for as long as somebody can
still reach the record to read it.

Two places have to agree on this, and both do:

* the **key store's** plaintext lookup returns a record when the key is active *or* retired with
  `grace_until` still ahead of it — that is `rotation_grace_open()`, shared by all three backends;
* the **permission engine** asks the same question at its "key validity" step, so a key in grace is
  not denied one step later by the policy check.

The rotation state is part of every projection that matters: `list_keys()` carries
`rotate_at` / `grace_until` / `rotated_to`, so `llm-router auth key list` shows a **ROTATION**
column (`—`, `disabled`, `grace <ts>`, `retired`), and the memory store's seed file keeps it across
a restart — a key rotated a minute before a redeploy is still inside its window afterwards.

**The warning.** While a retired key serves a request, the middleware logs
`Key <old> was rotated to <new> and is still in use during its grace window …` — once per key per
hour (`ROTATION_GRACE_LOG_COOLDOWN`), because an operator who rotated a key wants to know that a
client never picked up the new one. The same request carries `g.api_key_rotation_grace` and
`g.api_key_rotated_to`.

---

## Prometheus Metrics

Auth metrics are registered when `LLM_ROUTER_USE_PROMETHEUS=true`:

| Metric                      | Type      | Labels                   | Description                   |
|-----------------------------|-----------|--------------------------|-------------------------------|
| `auth_attempts_total`       | Counter   | `result`, `key_id`       | Total auth attempts by result |
| `auth_latency_seconds`      | Histogram | `step`                   | Latency per auth step         |
| `rate_limit_exceeded_total` | Counter   | `key_id`, `endpoint`     | Rate limit events             |
| `key_budget_usage_tokens`   | Gauge     | `key_id`, `budget_total` | Token budget usage            |
| `key_budget_usage_cost_usd` | Gauge     | `key_id`, `budget_total` | Cost budget usage, in USD     |

Each gauge is published only for keys whose policy declares that budget, so each stays one series
per budgeted key rather than one per key — and a key with only a cost budget does not emit a token
series at all. They are two gauges rather than one with a `dimension` label because the units
differ, and a `budget_total` label would otherwise mix tokens with dollars.

---

## Key Format

Generated keys follow the `sk-llmr-live-<base62>` format:

```
sk-llmr-live-aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789abcdefABCDEF123456789
```

- **Prefix**: `sk-llmr-live-` (configurable via `LLM_ROUTER_AUTH_KEY_PREFIX`)
- **Entropy**: from the system CSPRNG; `LLM_ROUTER_AUTH_KEY_LENGTH` requests 48 bytes
  by default
- **Charset**: base62 (a-zA-Z0-9)
- **Length**: one base62 character carries 6 bits. bcrypt only ever looks at the first
  72 bytes of a password, so a key is capped at that: 13 prefix + 59 base62 characters
  (72 bytes, ≈354 bits), and the base62 part is never shorter than 48 characters.
  Requesting more than 44 bytes of entropy produces the same 72-byte key — a longer
  one could not be hashed at all, and its tail would never be part of the credential.
- **Validation**: exact match on prefix + base62 length; trailing whitespace such as a
  final newline is rejected

---

## Deployment Options

Choose a key store backend based on your deployment environment. Each option is documented below with full environment
configuration, key management commands, and operational notes.

### 1️⃣ In-Memory Store — Development / Quick Start

**Use when:** You want to try auth quickly, run locally, or have a single-process deployment.

**Pros:** Zero external dependencies, instant setup. Seed file provides persistence across restarts. **Cons:** Still
per-process — not multi-process safe even with seed file.

```bash
# 1. Create seed file (keys persist to disk)
mkdir -p ~/.llm-router/configs/auth
cat > ~/.llm-router/configs/auth/memory-keys.json << 'EOF'
[
  { "key_plain": "sk-llmr-live-my-dev-key", "policy_name": "developer" }
]
EOF

# 2. Set environment variables
export LLM_ROUTER_AUTH_ENABLED=true
export LLM_ROUTER_AUTH_KEY_STORE=memory

# 3. Verify keys are loaded
llm-router auth key list --store memory --reveal

# 4. Generate more keys (auto-persisted to seed file)
llm-router auth key generate --policy readonly --store memory

# 5. Run router (keys loaded automatically from seed file)
python -m llm_router_api.rest_api

# 6. Use the key
curl -H "x-api-key: sk-llmr-live-my-dev-key" https://host/api/chat/completions
```

| Variable                    | Value    |
|-----------------------------|----------|
| `LLM_ROUTER_AUTH_ENABLED`   | `true`   |
| `LLM_ROUTER_AUTH_KEY_STORE` | `memory` |

**Operational notes:**

- Seed file auto-updates after `generate`, `delete`, and `rotate`.
- Keys are visible to both CLI and router via the same seed file.
- Suitable for development, CI, and single-node deployments.
- No Redis or Vault required.

---

### 2️⃣ Redis Store — Multi-Process / Stateful Single-Node

**Use when:** You run multiple workers/processes and need persistent key storage without Vault.

**Pros:** Persistent keys across restarts (if Redis is durable), multi-process safe. **Cons:** Requires Redis instance.
No encryption-at-rest (use TLS for production).

```bash
# 1. Start Redis
redis-server

# 2. Set environment variables
export LLM_ROUTER_AUTH_ENABLED=true
export LLM_ROUTER_AUTH_KEY_STORE=redis
export LLM_ROUTER_AUTH_REDIS_HOST=127.0.0.1
export LLM_ROUTER_AUTH_REDIS_PORT=6379
export LLM_ROUTER_AUTH_REDIS_DB=0
# export LLM_ROUTER_AUTH_REDIS_PASSWORD=secret  # if Redis requires auth
# export LLM_ROUTER_AUTH_REDIS_PROTOCOL=3  # RESP3 (default) or 2 (RESP2)

# 3. Generate keys (written to Redis)
llm-router auth key generate --policy developer --store redis
llm-router auth key list --store redis

# 4. Run router (reads keys from same Redis instance)
python -m llm_router_api.rest_api

# 5. Use the key
curl -H "x-api-key: sk-llmr-live-..." https://host/api/chat/completions
```

| Variable                         | Value                            |
|----------------------------------|----------------------------------|
| `LLM_ROUTER_AUTH_ENABLED`        | `true`                           |
| `LLM_ROUTER_AUTH_KEY_STORE`      | `redis`                          |
| `LLM_ROUTER_AUTH_REDIS_HOST`     | Redis host (default `127.0.0.1`) |
| `LLM_ROUTER_AUTH_REDIS_PORT`     | Redis port (default `6379`)      |
| `LLM_ROUTER_AUTH_REDIS_DB`       | Redis DB number (default `0`)    |
| `LLM_ROUTER_AUTH_REDIS_PASSWORD` | Redis password (default: none)   |
| `LLM_ROUTER_AUTH_REDIS_PROTOCOL` | Redis protocol (default `3`)     |

**Operational notes:**

- Keys stored as JSON strings in Redis under `secret:llm-router:api-keys:<key_id>`.
- Works across multiple Flask workers — all workers see the same key set.
- Redis is already required for load balancing (same instance works).
- For production, use Redis Sentinel or a managed Redis service with TLS.

---

### 3️⃣ HashiCorp Vault — Production / Multi-Cluster / Enterprise

**Use when:** You need enterprise-grade key management, secret rotation, or multi-cluster consistency.

**Pros:** Centralized key management, encryption, RBAC, audit logging. **Cons:** Requires Vault infrastructure and auth
method configuration.

#### 3a. Kubernetes Auth (recommended for K8s deployments)

```bash
# 1. Set environment variables
export LLM_ROUTER_AUTH_ENABLED=true
export LLM_ROUTER_AUTH_KEY_STORE=vault
export LLM_ROUTER_AUTH_VAULT_ADDR=https://vault.example.com
export LLM_ROUTER_AUTH_VAULT_PATH=secret/data/llm-router/api-keys
export LLM_ROUTER_AUTH_VAULT_AUTH_METHOD=kubernetes

# The K8s service account JWT is read from:
# /var/run/secrets/kubernetes.io/serviceaccount/token (hardcoded)

# 2. Generate and use keys
llm-router auth key generate --policy developer --store vault
llm-router auth key list --store vault
curl -H "x-api-key: sk-llmr-live-..." https://host/api/chat/completions
```

| Variable                            | Value                                                         |
|-------------------------------------|---------------------------------------------------------------|
| `LLM_ROUTER_AUTH_ENABLED`           | `true`                                                        |
| `LLM_ROUTER_AUTH_KEY_STORE`         | `vault`                                                       |
| `LLM_ROUTER_AUTH_VAULT_ADDR`        | Vault server URL                                              |
| `LLM_ROUTER_AUTH_VAULT_PATH`        | KV v2 mount path (default: `secret/data/llm-router/api-keys`) |
| `LLM_ROUTER_AUTH_VAULT_AUTH_METHOD` | `kubernetes`                                                  |
| `LLM_ROUTER_AUTH_VAULT_ROLE_ID`     | (optional) Vault role ID                                      |

**Operational notes:**

- Vault K8s auth reads the service account JWT automatically.
- Keys stored under `{vault_path}/{key_id}/data` in KV v2 format.
- On rotation the old key is deactivated (`is_active=False`) and a new key is written.
- Ensure the Vault Role has `read` and `create` policies for the mount path.

#### 3b. AppRole Auth (non-K8s / VM deployments)

```bash
export LLM_ROUTER_AUTH_ENABLED=true
export LLM_ROUTER_AUTH_KEY_STORE=vault
export LLM_ROUTER_AUTH_VAULT_ADDR=https://vault.example.com
export LLM_ROUTER_AUTH_VAULT_AUTH_METHOD=approle
export LLM_ROUTER_AUTH_VAULT_ROLE_ID=your-approle-role-id
export LLM_ROUTER_AUTH_VAULT_SECRET_ID=your-approle-secret-id
```

#### 3c. Token Auth (manual / CI pipelines)

```bash
export LLM_ROUTER_AUTH_ENABLED=true
export LLM_ROUTER_AUTH_KEY_STORE=vault
export LLM_ROUTER_AUTH_VAULT_ADDR=https://vault.example.com
export LLM_ROUTER_AUTH_VAULT_AUTH_METHOD=token
export LLM_ROUTER_AUTH_VAULT_TOKEN=s.your-vault-token-here
```

**Operational notes:**

- For production, use AppRole or K8s auth — token auth is less secure.
- Vault path is configurable per environment (e.g., `secret/data/llm-router-staging/api-keys`).
- Supports key rotation: `llm-router auth key rotate key-id --grace 3600`.

---

### Comparison Matrix

| Feature                 | Memory (+seed)     | Redis                                                               | Vault (K8s)           | Vault (AppRole)       |
|-------------------------|--------------------|---------------------------------------------------------------------|-----------------------|-----------------------|
| **Persistence**         | ✅ Yes (seed file) | ✅ Yes (RDB/AOF)                                                    | ✅ Yes                | ✅ Yes                |
| **Multi-process safe**  | ❌ No              | ✅ Yes                                                              | ✅ Yes                | ✅ Yes                |
| **Encryption-at-rest**  | ❌ No              | ⚠️ No (app does not configure SSL/TLS — use managed Redis with TLS) | ✅ Yes (Vault native) | ✅ Yes (Vault native) |
| **Secret rotation**     | Manual             | Manual                                                              | ✅ Automatic + manual | ✅ Automatic + manual |
| **External dependency** | None               | Redis                                                               | Vault + K8s SA token  | Vault + AppRole creds |
| **Production ready**    | ❌ Dev only        | ✅ Yes                                                              | ✅ Yes                | ✅ Yes                |
| **Audit logging**       | ❌ No              | ❌ No                                                               | ✅ Yes (Vault audit)  | ✅ Yes (Vault audit)  |

**Recommendation:**

- **Dev / testing:** Use `memory` with seed file (zero setup).
- **Staging / small production:** Use `redis` (already required for load balancing).
- **Multi-cluster / enterprise:** Use `vault` with K8s or AppRole auth.

- Keys are stored as **bcrypt hashes** — plaintext is never persisted in the store
- The plaintext key is returned **only once** at creation time
- Rate limiting prevents brute-force attacks even if key hashes leak
- Audit bridge records all auth events (success, failure, rate limit) for compliance

---

## See Also

- **[Rate Limiting](RATE_LIMITING.md)** — sliding-window rate limiting, configuration, and monitoring
- **[Routing metrics](ROUTING_METRICS.md)** — `llm_router_tokens_total` / `llm_router_cost_usd_total`
- **[Models config](MODELS_CONFIG.md)** — the `pricing` block the cost is computed from
- **[Auditing subsystem](../core/auditor/README.md)** — tamper-evident audit logging
