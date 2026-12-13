#!/bin/bash

set -e

# ==================================================================================
# General logging setup
# Debug mode: really verbose (forces the log level to DEBUG). Off by default so a
# container started without configuration does not fill its log with request
# details; the code default (llm_router_api/base/constants.py) is off too.
# Enable for a single run: LLM_ROUTER_IN_DEBUG=1 ./run-rest-api-gunicorn.sh
export LLM_ROUTER_IN_DEBUG=${LLM_ROUTER_IN_DEBUG:-0}
# Verbose mode: logs RAW (unmasked) request params — PII! Dev only, never on production.
# The server waits a few seconds after printing a warning when it is enabled.
export LLM_ROUTER_VERBOSE=${LLM_ROUTER_VERBOSE:-0}
export LLM_ROUTER_MINIMUM=${LLM_ROUTER_MINIMUM:-1}
# Filename of logging (in case when log to file)
export LLM_ROUTER_LOG_FILENAME=${LLM_ROUTER_LOG_FILENAME:-"llm-router.log"}
# Also write logs to the log file (in addition to console)
export LLM_ROUTER_LOG_TO_FILE=${LLM_ROUTER_LOG_TO_FILE:-1}
# Logging level
export LLM_ROUTER_LOG_LEVEL=${LLM_ROUTER_LOG_LEVEL:-"INFO"}
# Log file rotation: rotate once the file reaches this size (bytes, default 50 MB)
export LLM_ROUTER_LOG_MAX_BYTES=${LLM_ROUTER_LOG_MAX_BYTES:-52428800}
# Maximum number of rotated log files to keep (llm-router.log.1 … llm-router.log.N)
export LLM_ROUTER_LOG_BACKUP_COUNT=${LLM_ROUTER_LOG_BACKUP_COUNT:-5}

# ==================================================================================
# Metrics logging
export LLM_ROUTER_USE_PROMETHEUS=${LLM_ROUTER_USE_PROMETHEUS:-1}

# ==================================================================================
# Router resources
export LLM_ROUTER_PROMPTS_DIR=${LLM_ROUTER_PROMPTS_DIR:-"resources/prompts"}
export LLM_ROUTER_MODELS_CONFIG=${LLM_ROUTER_MODELS_CONFIG:-"resources/configs/models-config.json"}

# ==================================================================================
# Request limits
# Maximum request body size in bytes (default: 10 MB, larger payloads -> 413)
export LLM_ROUTER_MAX_REQUEST_BODY_SIZE=${LLM_ROUTER_MAX_REQUEST_BODY_SIZE:-10485760}

# ==================================================================================
# Default endpoint prefix, language
export LLM_ROUTER_EP_PREFIX=${LLM_ROUTER_EP_PREFIX:-"/api"}
export LLM_ROUTER_DEFAULT_EP_LANGUAGE=${LLM_ROUTER_DEFAULT_EP_LANGUAGE:-"pl"}

# ==================================================================================
# Routing strategies: [balanced, weighted, first_available, first_available_optim, first_available_optim_nworkers]
export LLM_ROUTER_BALANCE_STRATEGY=${LLM_ROUTER_BALANCE_STRATEGY:-"balanced"}

# ==================================================================================
# Server engine configuration (flask, gunicorn, waitress)
export LLM_ROUTER_SERVER_TYPE=${LLM_ROUTER_SERVER_TYPE:-gunicorn}
export LLM_ROUTER_SERVER_PORT=${LLM_ROUTER_SERVER_PORT:-8080}
export LLM_ROUTER_SERVER_HOST=${LLM_ROUTER_SERVER_HOST:-"0.0.0.0"}
export LLM_ROUTER_SERVER_WORKERS_COUNT=${LLM_ROUTER_SERVER_WORKERS_COUNT:-4}
export LLM_ROUTER_SERVER_THREADS_COUNT=${LLM_ROUTER_SERVER_THREADS_COUNT:-16}
# Empty means "use the service default", which is gthread: it honours
# LLM_ROUTER_SERVER_THREADS_COUNT and serves streaming responses, while
# gunicorn's own sync default serves one request per worker at a time.
export LLM_ROUTER_SERVER_WORKER_CLASS=${LLM_ROUTER_SERVER_WORKER_CLASS:-""}
# Gunicorn worker timeout [s]; 0 (the default) disables the worker kill, which
# is right for a streaming service: a request is bounded by
# LLM_ROUTER_REQUEST_DEADLINE + LLM_ROUTER_EXTERNAL_TIMEOUT and a wedged worker
# is recycled by LLM_ROUTER_SERVER_MAX_REQUESTS. If you enable it, set it above
# that sum so long generations are never truncated.
export LLM_ROUTER_TIMEOUT=${LLM_ROUTER_TIMEOUT:-0}
export LLM_ROUTER_EXTERNAL_TIMEOUT=${LLM_ROUTER_EXTERNAL_TIMEOUT:-300}

# Outbound HTTP transport: connect-phase timeout [s], connection-pool size per
# provider host, connection-only retries, and the switch that probes providers
# with a single attempt (silences the urllib3 "Retrying ... after connection
# broken" warnings a down provider produces on every monitor cycle).
export LLM_ROUTER_HTTP_CONNECT_TIMEOUT=${LLM_ROUTER_HTTP_CONNECT_TIMEOUT:-5}
export LLM_ROUTER_HTTP_POOL_MAXSIZE=${LLM_ROUTER_HTTP_POOL_MAXSIZE:-32}
export LLM_ROUTER_HTTP_CONNECT_RETRIES=${LLM_ROUTER_HTTP_CONNECT_RETRIES:-1}
export LLM_ROUTER_NO_WARN_PROBE_RETRIES=${LLM_ROUTER_NO_WARN_PROBE_RETRIES:-0}

# ==================================================================================
# Redis configuration (used f.e. in fa_* strategies)
export LLM_ROUTER_REDIS_HOST=${LLM_ROUTER_REDIS_HOST:-""}
export LLM_ROUTER_REDIS_PORT=${LLM_ROUTER_REDIS_PORT:-6379}
export LLM_ROUTER_REDIS_DB=${LLM_ROUTER_REDIS_DB:-0}
export LLM_ROUTER_REDIS_PASSWORD=${LLM_ROUTER_REDIS_PASSWORD:-""}
# Redis protocol version (default: 3, RESP3)
export LLM_ROUTER_REDIS_PROTOCOL=${LLM_ROUTER_REDIS_PROTOCOL:-3}

# ==================================================================================
# Worker slots of the first_available_optim_nworkers strategy (requires Redis)
# Lifetime [s] of a held worker slot. It must exceed the longest expected request
# (including streaming); a crashed process keeps its slots for this long.
export LLM_ROUTER_LB_SLOT_LEASE_SECONDS=${LLM_ROUTER_LB_SLOT_LEASE_SECONDS:-120}
# How long [s] an unreleased slot keeps being renewed. Covers a request that
# forgot its slot (an abandoned stream) - it is left to expire instead of
# occupying the provider until the router restarts. 0/negative disables the cap.
export LLM_ROUTER_LB_SLOT_MAX_AGE_SECONDS=${LLM_ROUTER_LB_SLOT_MAX_AGE_SECONDS:-1800}
# Lifetime [s] of the "this host serves this model" pin (first_available_optim*),
# refreshed on every selection. Only a host nothing has selected for this long
# becomes available to another model again.
export LLM_ROUTER_LB_HOST_PIN_TTL_SECONDS=${LLM_ROUTER_LB_HOST_PIN_TTL_SECONDS:-3600}

# ==================================================================================
# LLM Router services monitoring (if any services will be used)
export LLM_ROUTER_SERVICES_MONITOR_INTERVAL_SECONDS=${LLM_ROUTER_SERVICES_MONITOR_INTERVAL_SECONDS:-5}
# Keep alive model monitor interval
export LLM_ROUTER_KEEPALIVE_MODEL_MONITOR_INTERVAL_SECONDS=${LLM_ROUTER_KEEPALIVE_MODEL_MONITOR_INTERVAL_SECONDS:-1}
# Models providers monitoring interval (in seconds)
export LLM_ROUTER_PROVIDER_MONITOR_INTERVAL_SECONDS=${LLM_ROUTER_PROVIDER_MONITOR_INTERVAL_SECONDS:-5}
# Per-provider health-check ping timeout (seconds)
export LLM_ROUTER_PROVIDER_MONITOR_PING_TIMEOUT_SECONDS=${LLM_ROUTER_PROVIDER_MONITOR_PING_TIMEOUT_SECONDS:-5.0}
# Consecutive failed pings required before a provider is marked unavailable
export LLM_ROUTER_PROVIDER_MONITOR_MAX_CONSECUTIVE_FAILURES=${LLM_ROUTER_PROVIDER_MONITOR_MAX_CONSECUTIVE_FAILURES:-2}

# ==================================================================================
# Data protection (additional endpoints will be available)
# ------------ Masker section
export LLM_ROUTER_FORCE_MASKING=${LLM_ROUTER_FORCE_MASKING:-0}
export LLM_ROUTER_MASKING_WITH_AUDIT=${LLM_ROUTER_MASKING_WITH_AUDIT:-0}
#export LLM_ROUTER_MASKING_STRATEGY_PIPELINE=${LLM_ROUTER_MASKING_STRATEGY_PIPELINE:-"pii_masker,fast_masker"}
export LLM_ROUTER_MASKING_STRATEGY_PIPELINE=${LLM_ROUTER_MASKING_STRATEGY_PIPELINE:-"fast_masker"}
# ------------ Guardrails section (request)
# Available guardrails types: [nask_guard, sojka_guard]
export LLM_ROUTER_FORCE_GUARDRAIL_REQUEST=${LLM_ROUTER_FORCE_GUARDRAIL_REQUEST:-0}
export LLM_ROUTER_GUARDRAIL_WITH_AUDIT_REQUEST=${LLM_ROUTER_GUARDRAIL_WITH_AUDIT_REQUEST:-0}
export LLM_ROUTER_GUARDRAIL_STRATEGY_PIPELINE_REQUEST=${LLM_ROUTER_GUARDRAIL_STRATEGY_PIPELINE_REQUEST:-""}
# ------------ Guardrails section (response)
#export LLM_ROUTER_FORCE_GUARDRAIL_RESPONSE=${LLM_ROUTER_FORCE_GUARDRAIL_RESPONSE:-1}
#export LLM_ROUTER_GUARDRAIL_WITH_AUDIT_RESPONSE=${LLM_ROUTER_GUARDRAIL_WITH_AUDIT_RESPONSE:-1}
#export LLM_ROUTER_GUARDRAIL_STRATEGY_PIPELINE_RESPONSE=${LLM_ROUTER_GUARDRAIL_STRATEGY_PIPELINE_RESPONSE:-""}
# ------------ Guardrails and Maskers services (host)
# f.e. LLM_ROUTER_GUARDRAIL_NASK_GUARD_HOST=http://192.168.100.65:5000
export LLM_ROUTER_GUARDRAIL_NASK_GUARD_HOST=${LLM_ROUTER_GUARDRAIL_NASK_GUARD_HOST:-""}
# f.e. LLM_ROUTER_GUARDRAIL_SOJKA_GUARD_HOST=http://192.168.100.65:5000
export LLM_ROUTER_GUARDRAIL_SOJKA_GUARD_HOST=${LLM_ROUTER_GUARDRAIL_SOJKA_GUARD_HOST:-""}
# f.e. LLM_ROUTER_MASKER_PII_HOST=http://192.168.100.65:5000
export LLM_ROUTER_MASKER_PII_HOST=${LLM_ROUTER_MASKER_PII_HOST:-""}

# ==================================================================================
# Authentication
export LLM_ROUTER_AUTH_ENABLED=${LLM_ROUTER_AUTH_ENABLED:-false}

# Key store backend: vault | redis | memory
export LLM_ROUTER_AUTH_KEY_STORE=${LLM_ROUTER_AUTH_KEY_STORE:-"memory"}

# Memory store seed file (for dev/test with --store memory)
export LLM_ROUTER_AUTH_MEMORY_SEED_FILE=${LLM_ROUTER_AUTH_MEMORY_SEED_FILE:-"~/.llm-router/configs/auth/memory-keys.json"}

# Redis settings for auth key store (separate from LLM_ROUTER_REDIS_* used by keepalive/LB)
export LLM_ROUTER_AUTH_REDIS_HOST=${LLM_ROUTER_AUTH_REDIS_HOST:-""}
export LLM_ROUTER_AUTH_REDIS_PORT=${LLM_ROUTER_AUTH_REDIS_PORT:-6379}
export LLM_ROUTER_AUTH_REDIS_DB=${LLM_ROUTER_AUTH_REDIS_DB:-0}
export LLM_ROUTER_AUTH_REDIS_PASSWORD=${LLM_ROUTER_AUTH_REDIS_PASSWORD:-""}
export LLM_ROUTER_AUTH_REDIS_PROTOCOL=${LLM_ROUTER_AUTH_REDIS_PROTOCOL:-3}

# Vault settings (used when --store vault)
export LLM_ROUTER_AUTH_VAULT_ADDR=${LLM_ROUTER_AUTH_VAULT_ADDR:-""}
export LLM_ROUTER_AUTH_VAULT_PATH=${LLM_ROUTER_AUTH_VAULT_PATH:-"secret/data/llm-router/api-keys"}
export LLM_ROUTER_AUTH_VAULT_AUTH_METHOD=${LLM_ROUTER_AUTH_VAULT_AUTH_METHOD:-"kubernetes"}
export LLM_ROUTER_AUTH_VAULT_ROLE_ID=${LLM_ROUTER_AUTH_VAULT_ROLE_ID:-""}
export LLM_ROUTER_AUTH_VAULT_SECRET_ID=${LLM_ROUTER_AUTH_VAULT_SECRET_ID:-""}
# Vault token (auth method "token"); never commit a real value here
export LLM_ROUTER_AUTH_VAULT_TOKEN=${LLM_ROUTER_AUTH_VAULT_TOKEN:-""}

# Custom authorization policies (JSON file); empty = builtin policies only
export LLM_ROUTER_AUTH_CUSTOM_POLICIES_FILE=${LLM_ROUTER_AUTH_CUSTOM_POLICIES_FILE:-""}

# Rate-limit presets file or directory used by `llm-router auth`; empty = packaged/builtin presets
export LLM_ROUTER_RATE_LIMITING_CONFIG=${LLM_ROUTER_RATE_LIMITING_CONFIG:-""}

# Redis cache for key lookups (used with any backend)
export LLM_ROUTER_AUTH_KEY_CACHE_TTL=${LLM_ROUTER_AUTH_KEY_CACHE_TTL:-300}
export LLM_ROUTER_AUTH_KEY_CACHE_JITTER=${LLM_ROUTER_AUTH_KEY_CACHE_JITTER:-60}

# Rate limiting
export LLM_ROUTER_AUTH_DEFAULT_RATE_LIMIT=${LLM_ROUTER_AUTH_DEFAULT_RATE_LIMIT:-60}

# Public endpoints (always bypass auth, comma-separated)
export LLM_ROUTER_AUTH_PUBLIC_ENDPOINTS=${LLM_ROUTER_AUTH_PUBLIC_ENDPOINTS:-"/metrics,/health"}

# Trusted reverse proxies (CSV of IPs/CIDRs); empty = X-Forwarded-For is always ignored
export LLM_ROUTER_TRUSTED_PROXIES=${LLM_ROUTER_TRUSTED_PROXIES:-""}
# Max failed-auth attempts per client IP per window before 429 lockout (0 disables)
export LLM_ROUTER_AUTH_FAILURE_LIMIT=${LLM_ROUTER_AUTH_FAILURE_LIMIT:-20}

# Key generation settings
export LLM_ROUTER_AUTH_KEY_PREFIX=${LLM_ROUTER_AUTH_KEY_PREFIX:-"sk-llmr-live"}
export LLM_ROUTER_AUTH_KEY_LENGTH=${LLM_ROUTER_AUTH_KEY_LENGTH:-48}

# Key rotation grace period (seconds)
export LLM_ROUTER_AUTH_ROTATION_GRACE_PERIOD=${LLM_ROUTER_AUTH_ROTATION_GRACE_PERIOD:-3600}

# Audit logging
export LLM_ROUTER_AUTH_AUDIT=${LLM_ROUTER_AUTH_AUDIT:-""}

# ==================================================================================
# Utilities/plugins available:
#   simple_semantic_routing
#   semantic_biencoder_routing
#   langchain_rag
#   agentic_routing_codex
#   agentic_routing_claude_code
#   agentic_knowledge
#   codex_mcp_compat
#export LLM_ROUTER_UTILS_PLUGINS_PIPELINE=${LLM_ROUTER_UTILS_PLUGINS_PIPELINE:-"simple_semantic_routing,langchain_rag"}
export LLM_ROUTER_UTILS_PLUGINS_PIPELINE=${LLM_ROUTER_UTILS_PLUGINS_PIPELINE:-""}

# ------------ Codex Agentic Routing Configuration (optional, requires the llm-router-plugins package)
# Activated by adding agentic_routing_codex to LLM_ROUTER_UTILS_PLUGINS_PIPELINE.
# Full variable list and defaults: llm_router_api/docs/ENV_DEFINITIONS.md
# (section: Codex Agentic Routing variables), detailed docs in the plugins repo
# (llm_router_plugins/utils/routing/agentic_routing/codex/README.md).
# Custom config: raw JSON string or path to a file (falls back to the bundled agentic_routing_codex.json)
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_CONFIG=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_CONFIG:-""}
# Trigger model value that activates the plugin (default auto_codex)
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_TRIGGER=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_TRIGGER:-"auto_codex"}
# Mode used when no other mode matches (default implement)
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_FALLBACK_MODE=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_FALLBACK_MODE:-"implement"}
# Embedding model identifier (HuggingFace / local path) for the semantic layer
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_MODEL=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_MODEL:-""}
# Toggle the embedding layer (1/0, true/false, yes/no, on/off)
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_SEMANTIC_ENABLED=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_SEMANTIC_ENABLED:-"true"}
# Minimum cosine similarity for a semantic hit
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_SIMILARITY_THRESHOLD=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_SIMILARITY_THRESHOLD:-""}
# Minimum keyword score to accept a heuristic hit
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_HEURISTIC_MIN_SCORE=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_HEURISTIC_MIN_SCORE:-""}
# Directory holding the persisted FAISS index + docstore (index.faiss, docstore.pkl)
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_PERSIST_DIR=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_PERSIST_DIR:-""}
# ------------ Codex Agentic Routing: shared session memory (optional, Redis-backed)
# Off by default. When enabled with the redis backend (default), REDIS_HOST below must be set;
# otherwise the plugin validates the connection with PING at startup, logs a warning and
# routing stays stateless. Connection settings are read ONLY from the plugin prefix and
# never from the generic LLM_ROUTER_REDIS_* or LLM_ROUTER_AUTH_REDIS_* variables.
# Turn the shared session memory on (default off)
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_MEMORY_ENABLED=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_MEMORY_ENABLED:-"false"}
# Memory backend: redis (production) or memory (tests/replay only)
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_MEMORY_BACKEND=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_MEMORY_BACKEND:-"redis"}
# Lifetime [s] of one session record (default 900)
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_MEMORY_TTL_SECONDS=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_MEMORY_TTL_SECONDS:-900}
# Sessions kept in this plugin namespace (default 10000)
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_MEMORY_MAX_SESSIONS=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_MEMORY_MAX_SESSIONS:-10000}
# Key namespace owned by the plugin (pruning never touches keys outside it)
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_MEMORY_KEY_PREFIX=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_MEMORY_KEY_PREFIX:-"llm-router:codex-routing"}
# Redis host of the session-memory store; empty = no connection, memory stays off
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_HOST=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_HOST:-""}
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_PORT=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_PORT:-6379}
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_DB=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_DB:-0}
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_PASSWORD=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_PASSWORD:-""}
# Redis protocol version (default: 3, RESP3)
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_PROTOCOL=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_PROTOCOL:-3}
# Optional ACL username for the session-memory Redis
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_USERNAME=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_USERNAME:-""}
# TLS: on/off (default off), cert verification: required (default), optional or none
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_SSL=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_SSL:-0}
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_SSL_CERT_REQS=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_SSL_CERT_REQS:-"required"}
# Paths to TLS material (CA bundle, client cert, client key) - used only when TLS is on
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_SSL_CA_CERTS=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_SSL_CA_CERTS:-""}
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_SSL_CERTFILE=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_SSL_CERTFILE:-""}
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_SSL_KEYFILE=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_SSL_KEYFILE:-""}
# Short positive timeouts [s] so a dead Redis cannot stall a routing decision (default 1.0)
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_SOCKET_CONNECT_TIMEOUT=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_SOCKET_CONNECT_TIMEOUT:-1.0}
export LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_SOCKET_TIMEOUT=${LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_REDIS_SOCKET_TIMEOUT:-1.0}

# ------------ Codex MCP Compatibility (optional, requires the llm-router-plugins package)
# Activated by adding codex_mcp_compat to LLM_ROUTER_UTILS_PLUGINS_PIPELINE (after the routing plugins).
# The plugin flattens the MCP namespace tool groups a Codex CLI session with MCP servers carries
# into flat function tools on the way out, and the responses endpoint restores the function_call
# identities on the way back. Listing the plugin turns the layer on; the switch below is the off
# switch. Full list: llm_router_api/docs/ENV_DEFINITIONS.md (section: Codex MCP compatibility
# variables).
# Off switch — false leaves the plugin loaded but dormant (default true)
export LLM_ROUTER_CODEX_MCP_ENABLED=${LLM_ROUTER_CODEX_MCP_ENABLED:-"true"}
# Join between namespace and tool name when flattening (default __)
export LLM_ROUTER_CODEX_MCP_SEPARATOR=${LLM_ROUTER_CODEX_MCP_SEPARATOR:-"__"}

# ------------ Agentic Knowledge Layer (optional, requires the llm-router-plugins package)
# Activated by adding agentic_knowledge to LLM_ROUTER_UTILS_PLUGINS_PIPELINE.
# Injects verified fixes, dead ends and pre-compaction archives into coding-agent requests
# (Codex, Claude Code) and mines new knowledge out of the traffic.
# Precedence: ENV -> policy JSON (…_CONFIG or the bundled agentic_knowledge.json) -> defaults below.
# Full list of variables and their meaning: llm_router_plugins/utils/knowledge/agentic_knowledge/README.md
# Booleans accept 1/0, true/false, yes/no, on/off.
# Policy variables are validated even when they are empty, so never blank one of them to disable
# a feature - use the *_ENABLED switches instead (or leave the connection hosts empty).
# Custom policy: raw JSON string or path to a file (default: the bundled agentic_knowledge.json)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_CONFIG=${LLM_ROUTER_KNOWLEDGE_AGENTIC_CONFIG:-""}
# Master switch of the whole plugin
export LLM_ROUTER_KNOWLEDGE_AGENTIC_ENABLED=${LLM_ROUTER_KNOWLEDGE_AGENTIC_ENABLED:-"true"}
# Knowledge injection on/off (mining may stay on)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_READ_ENABLED=${LLM_ROUTER_KNOWLEDGE_AGENTIC_READ_ENABLED:-"true"}
# Knowledge publishing on/off (injection may stay on)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_WRITE_ENABLED=${LLM_ROUTER_KNOWLEDGE_AGENTIC_WRITE_ENABLED:-"true"}
# Mask every document with FastMasker before the worker indexes it (default off).
# The masker rewrites prose, not only identifiers, and its mappings are discarded:
# an IBAN anchor reads a two-letter word as a country code and eats the words behind
# it, so a sentence is stored with a hole in it. Turn it on where an indexed
# document may carry a secret and the damaged text is worth it.
export LLM_ROUTER_KNOWLEDGE_AGENTIC_INDEX_MASKING_ENABLED=${LLM_ROUTER_KNOWLEDGE_AGENTIC_INDEX_MASKING_ENABLED:-"false"}
# Archiving of the pre-compaction windows on/off
export LLM_ROUTER_KNOWLEDGE_AGENTIC_ARCHIVE_ENABLED=${LLM_ROUTER_KNOWLEDGE_AGENTIC_ARCHIVE_ENABLED:-"true"}
# Model escalation on/off - a loop of one signature switches to a stronger model (default off)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_ESCALATION_ENABLED=${LLM_ROUTER_KNOWLEDGE_AGENTIC_ESCALATION_ENABLED:-"false"}
# Prefix of every Semantic Search Engine collection owned by the plugin (must not be empty)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_COLLECTION_PREFIX=${LLM_ROUTER_KNOWLEDGE_AGENTIC_COLLECTION_PREFIX:-"agentic_kb"}
# Collection layout: single = every kind of document in <prefix>_<scope> told apart
# by engine category (the shipped default); split = the older three-collections
# spelling, for a deployment indexed before the single layout existed
export LLM_ROUTER_KNOWLEDGE_AGENTIC_COLLECTION_LAYOUT=${LLM_ROUTER_KNOWLEDGE_AGENTIC_COLLECTION_LAYOUT:-"single"}
# Redis key namespace owned by the plugin (must not be empty)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_KEY_PREFIX=${LLM_ROUTER_KNOWLEDGE_AGENTIC_KEY_PREFIX:-"agentic-kb"}
# Learned path on/off: document reputation, the fitted ranking model and the source
# bandit. The training log is written either way; the model only reorders within a
# clamp and publishes nothing until its gates are full (default off)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_LEARNING_ENABLED=${LLM_ROUTER_KNOWLEDGE_AGENTIC_LEARNING_ENABLED:-"false"}
# Mine a completed multi-file task that ran with no failure in between as a
# task_solution document (the steps that worked, not only the ones that went wrong)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_TASK_SOLUTIONS_ENABLED=${LLM_ROUTER_KNOWLEDGE_AGENTIC_TASK_SOLUTIONS_ENABLED:-"false"}
# Mine a verified single shell command as a tool_recipe document
export LLM_ROUTER_KNOWLEDGE_AGENTIC_TOOL_RECIPES_ENABLED=${LLM_ROUTER_KNOWLEDGE_AGENTIC_TOOL_RECIPES_ENABLED:-"false"}


# ------------ Agentic Knowledge: Semantic Search Engine (read side)
# No host = the layer is idle: requests pass through with no knowledge, which is a valid setup.
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_HOST=${LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_HOST:-""}
# Engine API prefix; empty = the client library default (sse_lib DEFAULT_API_PREFIX)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_PREFIX=${LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_PREFIX:-""}
# Engine token (never logged)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_TOKEN=${LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_TOKEN:-""}
# Engine login, for an engine that authenticates by login rather than by a token; the client
# logs in on its first call. A token, when set, wins. Never logged.
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_USERNAME=${LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_USERNAME:-""}
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_PASSWORD=${LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_PASSWORD:-""}
# Transport ceiling [s] of one engine call, clamped to 0.1..10; defaults to …_READ_TIMEOUT_SECONDS
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_TIMEOUT=${LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_TIMEOUT:-1.5}
# TLS certificate verification of the engine connection
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_VERIFY=${LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_VERIFY:-"true"}
# Read budget [s] of the knowledge layer for one request, clamped to 0.1..10
export LLM_ROUTER_KNOWLEDGE_AGENTIC_READ_TIMEOUT_SECONDS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_READ_TIMEOUT_SECONDS:-1.5}
# Minimum similarity of a hit worth injecting
export LLM_ROUTER_KNOWLEDGE_AGENTIC_MIN_SIMILARITY=${LLM_ROUTER_KNOWLEDGE_AGENTIC_MIN_SIMILARITY:-0.35}
# Fuse the engine's vector leg with its full-text leg (Reciprocal Rank Fusion)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_HYBRID_SEARCH=${LLM_ROUTER_KNOWLEDGE_AGENTIC_HYBRID_SEARCH:-true}
# Re-score the retrieved chunks with the collection's cross-encoder. Off by
# default: a model call per search, and the score scale is the reranker logit
# under true, a plain RRF rank under false.
export LLM_ROUTER_KNOWLEDGE_AGENTIC_RERANK_RESULTS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_RERANK_RESULTS:-false}
# Ask the engine not to guess the language of the query (it would filter the vector
# leg to the guess and name the full-text configuration after it)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_IGNORE_LANGUAGE_DETECT=${LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_IGNORE_LANGUAGE_DETECT:-true}
# A debug result whose top hits sit within …_RERANK_CONTESTED_GAP of each other is
# re-asked through the cross-encoder before the block is built: the cost is paid only
# when the fused ranks were not confident (off by default)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_RERANK_WHEN_CONTESTED=${LLM_ROUTER_KNOWLEDGE_AGENTIC_RERANK_WHEN_CONTESTED:-false}
# Score spread of the top hits below which a search counts as contested
export LLM_ROUTER_KNOWLEDGE_AGENTIC_RERANK_CONTESTED_GAP=${LLM_ROUTER_KNOWLEDGE_AGENTIC_RERANK_CONTESTED_GAP:-0.05}
# How many top hits the contested re-ask re-scores
export LLM_ROUTER_KNOWLEDGE_AGENTIC_RERANK_TOP_K=${LLM_ROUTER_KNOWLEDGE_AGENTIC_RERANK_TOP_K:-5}
# A query whose tokens are mostly identifiers (exception class, dotted path, ::-qualified
# name) is asked of the text index alone: no query embedding, no vector leg. 0 keeps
# every search on both legs
export LLM_ROUTER_KNOWLEDGE_AGENTIC_FTS_ONLY_MIN_IDENTIFIER_SHARE=${LLM_ROUTER_KNOWLEDGE_AGENTIC_FTS_ONLY_MIN_IDENTIFIER_SHARE:-0.5}
# Lifetime [s] of one generation's assembled context
export LLM_ROUTER_KNOWLEDGE_AGENTIC_CACHE_TTL_SECONDS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_CACHE_TTL_SECONDS:-3600}
# Knowledge lookups per generation; per worker process when Redis is not configured
export LLM_ROUTER_KNOWLEDGE_AGENTIC_MAX_LOOKUPS_PER_GENERATION=${LLM_ROUTER_KNOWLEDGE_AGENTIC_MAX_LOOKUPS_PER_GENERATION:-20}

# ------------ Agentic Knowledge: event publishing (write side)
# Length cap of the Redis event stream (XADD MAXLEN ~)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_MAX_STREAM_LEN=${LLM_ROUTER_KNOWLEDGE_AGENTIC_MAX_STREAM_LEN:-100000}
# Episode dedup window [s] (default 7 days)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_DEDUP_TTL_SECONDS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_DEDUP_TTL_SECONDS:-604800}
# Longest patch text admitted into one event
export LLM_ROUTER_KNOWLEDGE_AGENTIC_MAX_PATCH_CHARS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_MAX_PATCH_CHARS:-4000}
# Size [chars] of one archived window chunk
export LLM_ROUTER_KNOWLEDGE_AGENTIC_ARCHIVE_MAX_CHUNK_CHARS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_ARCHIVE_MAX_CHUNK_CHARS:-2000}
# Archive retention [s] (default 14 days)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_ARCHIVE_TTL_SECONDS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_ARCHIVE_TTL_SECONDS:-1209600}

# ------------ Agentic Knowledge: escalation
# Repetitions of one signature that make a loop
export LLM_ROUTER_KNOWLEDGE_AGENTIC_LOOP_THRESHOLD=${LLM_ROUTER_KNOWLEDGE_AGENTIC_LOOP_THRESHOLD:-3}
# A recipe scoring at least this keeps the routed model instead of escalating
export LLM_ROUTER_KNOWLEDGE_AGENTIC_STRONG_RECIPE_SCORE=${LLM_ROUTER_KNOWLEDGE_AGENTIC_STRONG_RECIPE_SCORE:-0.75}
# Per-scale bound of "a recipe this good keeps the routed model", a JSON object keyed
# by retrieval scale (cosine, rrf, reranker, "" for an unnamed one); null decides by
# identity. The float above stays the fallback for a scale this table leaves unnamed
export LLM_ROUTER_KNOWLEDGE_AGENTIC_STRONG_RECIPE_SCORES=${LLM_ROUTER_KNOWLEDGE_AGENTIC_STRONG_RECIPE_SCORES:-'{"reranker": null}'}
# Minimum seconds between pushes of the settled verdicts to the engine feedback counters
export LLM_ROUTER_KNOWLEDGE_AGENTIC_FEEDBACK_PUSH_INTERVAL_SECONDS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_FEEDBACK_PUSH_INTERVAL_SECONDS:-60}
# A newer recipe retires the older one for the same file after this many days; 0 = off
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SUPERSEDE_AFTER_DAYS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_SUPERSEDE_AFTER_DAYS:-1}


# ------------ Agentic Knowledge: repository documentation
# The repository's own *.md files are indexed as knowledge, and a standing map of them
# rides along every session of the repository.
# Documentation indexing on/off (the scan reads repo_root from this host; a router that
# cannot see the repositories publishes with llm-router-agentic-kb-docs instead)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_ENABLED=${LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_ENABLED:-"true"}
# A request may trigger a scan; false = only the CLI publishes
export LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_AUTO_INDEX=${LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_AUTO_INDEX:-"true"}
# Files read per scan; a scan that hits the ceiling prunes nothing
export LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_MAX_FILES=${LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_MAX_FILES:-200}
# Largest documentation file read [bytes]
export LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_MAX_FILE_BYTES=${LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_MAX_FILE_BYTES:-200000}
# Total bytes read per scan
export LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_MAX_TOTAL_BYTES=${LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_MAX_TOTAL_BYTES:-2000000}
# Seconds between scans of one repository
export LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_RESCAN_INTERVAL_SECONDS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_RESCAN_INTERVAL_SECONDS:-21600}
# Lifetime [s] of a scope's scan state (default 90 days)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_STATE_TTL_SECONDS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_STATE_TTL_SECONDS:-7776000}
# The standing documentation map is injected with every session of a scope
export LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_CONTEXT_ENABLED=${LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_CONTEXT_ENABLED:-"true"}
# Ceiling [chars] of the map injected into a request
export LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_CONTEXT_MAX_CHARS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_CONTEXT_MAX_CHARS:-700}
# How long [s] a scope's map survives without a refresh
export LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_CONTEXT_TTL_SECONDS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_DOCS_CONTEXT_TTL_SECONDS:-86400}

# ------------ Agentic Knowledge: Redis (event stream, cache, dedup)
# No host = stateless mode: the plugin still reads, but with no cache and no writes.
# Connection settings are read ONLY from this prefix, never from
# LLM_ROUTER_REDIS_* or LLM_ROUTER_AUTH_REDIS_*.
export LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_HOST=${LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_HOST:-""}
export LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_PORT=${LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_PORT:-6379}
export LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_DB=${LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_DB:-0}
export LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_PASSWORD=${LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_PASSWORD:-""}
# Redis protocol version (default: 3, RESP3)
# Redis protocol. RESP3 needs Redis >= 6: against Redis 5 every command fails with
# "unknown command `HELLO`" and the layer fails open into silence. 2 everywhere else in this file.
export LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_PROTOCOL=${LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_PROTOCOL:-2}
# Optional ACL username
export LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_USERNAME=${LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_USERNAME:-""}
# TLS: on/off (default off), cert verification: required (default), optional or none
export LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_SSL=${LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_SSL:-0}
export LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_SSL_CERT_REQS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_SSL_CERT_REQS:-"required"}
# Paths to TLS material (CA bundle, client cert, client key) - used only when TLS is on
export LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_SSL_CA_CERTS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_SSL_CA_CERTS:-""}
export LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_SSL_CERTFILE=${LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_SSL_CERTFILE:-""}
export LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_SSL_KEYFILE=${LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_SSL_KEYFILE:-""}
# Short positive timeouts [s] so a dead Redis cannot stall a request (default 1.0)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_SOCKET_CONNECT_TIMEOUT=${LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_SOCKET_CONNECT_TIMEOUT:-1.0}
export LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_SOCKET_TIMEOUT=${LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_SOCKET_TIMEOUT:-1.0}

# ------------ Agentic Knowledge: indexing worker (llm-router-agentic-kb-worker)
# Consumed by the indexing worker rather than by the server; exported here so that both
# halves of the layer are configured in one place.
# Consumer group the worker reads under
export LLM_ROUTER_KNOWLEDGE_AGENTIC_WORKER_GROUP=${LLM_ROUTER_KNOWLEDGE_AGENTIC_WORKER_GROUP:-"agentic-kb"}
# This consumer's name in the group; empty = worker-<timestamp>-<pid>
export LLM_ROUTER_KNOWLEDGE_AGENTIC_WORKER_CONSUMER=${LLM_ROUTER_KNOWLEDGE_AGENTIC_WORKER_CONSUMER:-""}
# Events claimed per read
export LLM_ROUTER_KNOWLEDGE_AGENTIC_WORKER_BATCH=${LLM_ROUTER_KNOWLEDGE_AGENTIC_WORKER_BATCH:-32}
# How long [ms] a read waits for work before returning empty
export LLM_ROUTER_KNOWLEDGE_AGENTIC_WORKER_BLOCK_MS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_WORKER_BLOCK_MS:-5000}
# Pending-entry length above which the worker warns
export LLM_ROUTER_KNOWLEDGE_AGENTIC_MAX_PENDING=${LLM_ROUTER_KNOWLEDGE_AGENTIC_MAX_PENDING:-1000}
# Embedder and reranker served by the engine - both are required to create a collection
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_EMBEDDER=${LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_EMBEDDER:-""}
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_RERANKER=${LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_RERANKER:-""}
# Vector index type of a new collection: HNSW or IVF_FLAT (never empty)
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_INDEX_TYPE=${LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_INDEX_TYPE:-"HNSW"}
# Chunk size/overlap [tokens] declared for a NEW collection. Applied at creation
# only: changing it does not re-split collections that already exist, so a new
# size means dropping <prefix>_<scope>[..._sessions] and re-indexing. 0 leaves
# the engine default (500 tokens, embedded text cut at 508); overlap must be
# smaller than the chunk size.
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_CHUNK_TOKENS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_CHUNK_TOKENS:-400}
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_CHUNK_OVERLAP=${LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_CHUNK_OVERLAP:-60}
# Seconds between retention passes; 0 disables them
export LLM_ROUTER_KNOWLEDGE_AGENTIC_RETENTION_INTERVAL_SECONDS=${LLM_ROUTER_KNOWLEDGE_AGENTIC_RETENTION_INTERVAL_SECONDS:-21600}

# ------------ Agentic Knowledge: Codex adapter
# Routing configuration the episode phase rules come from;
# empty = the bundled routing/agentic_routing_codex.json
export LLM_ROUTER_KNOWLEDGE_AGENTIC_CODEX_PHASE_CONFIG=${LLM_ROUTER_KNOWLEDGE_AGENTIC_CODEX_PHASE_CONFIG:-""}

# ------------ Agentic Knowledge: debug capture (dev only)
# Directory receiving full request/tool-output dumps; empty = off. The dumps are RAW
# (unmasked): never point this at production storage.
export LLM_ROUTER_KNOWLEDGE_AGENTIC_DEBUG_DUMP_DIR=${LLM_ROUTER_KNOWLEDGE_AGENTIC_DEBUG_DUMP_DIR:-""}
# How many capture files a directory keeps before the oldest is recycled
export LLM_ROUTER_KNOWLEDGE_AGENTIC_DEBUG_DUMP_MAX=${LLM_ROUTER_KNOWLEDGE_AGENTIC_DEBUG_DUMP_MAX:-50}


# ------------ Semantic BiEncoder Routing Configuration
# Config source of truth: JSON file (via CONFIG env var).
# Individual env vars below can override settings from the JSON file.
# To use all values from the JSON file, leave these unset or empty.
export LLM_ROUTER_ROUTING_SEMANTIC_BIENCODER_CONFIG=${LLM_ROUTER_ROUTING_SEMANTIC_BIENCODER_CONFIG:-""}
# Embedding model identifier (HuggingFace / local path) — overrides JSON when set
export LLM_ROUTER_ROUTING_SEMANTIC_BIENCODER_MODEL=${LLM_ROUTER_ROUTING_SEMANTIC_BIENCODER_MODEL:-""}
# Pipe-separated list of target names (overrides all targets in config) — overrides JSON when set
export LLM_ROUTER_ROUTING_SEMANTIC_BIENCODER_TARGETS=${LLM_ROUTER_ROUTING_SEMANTIC_BIENCODER_TARGETS:-""}
# Token chunk size for embedding — overrides JSON when set
export LLM_ROUTER_ROUTING_SEMANTIC_BIENCODER_CHUNK_SIZE=${LLM_ROUTER_ROUTING_SEMANTIC_BIENCODER_CHUNK_SIZE:-}
# Token overlap between chunks — overrides JSON when set
export LLM_ROUTER_ROUTING_SEMANTIC_BIENCODER_CHUNK_OVERLAP=${LLM_ROUTER_ROUTING_SEMANTIC_BIENCODER_CHUNK_OVERLAP:-}
# Directory for FAISS index + docstore persistence (index.faiss, docstore.pkl) — overrides JSON when set
export LLM_ROUTER_ROUTING_SEMANTIC_BIENCODER_PERSIST_DIR=${LLM_ROUTER_ROUTING_SEMANTIC_BIENCODER_PERSIST_DIR:-""}

# ------------ LangChainRAG Configuration
# Sample local configuration:
#export LLM_ROUTER_LANGCHAIN_RAG_COLLECTION=${LLM_ROUTER_LANGCHAIN_RAG_COLLECTION:-"sample_collection"}
#export LLM_ROUTER_LANGCHAIN_RAG_EMBEDDER=${LLM_ROUTER_LANGCHAIN_RAG_EMBEDDER:-"google/embeddinggemma-300m"}
#export LLM_ROUTER_LANGCHAIN_RAG_DEVICE=${LLM_ROUTER_LANGCHAIN_RAG_DEVICE:-"cpu"}
#export LLM_ROUTER_LANGCHAIN_RAG_CHUNK_SIZE=${LLM_ROUTER_LANGCHAIN_RAG_CHUNK_SIZE:-1024}
#export LLM_ROUTER_LANGCHAIN_RAG_CHUNK_OVERLAP=${LLM_ROUTER_LANGCHAIN_RAG_CHUNK_OVERLAP:-100}
#export LLM_ROUTER_LANGCHAIN_RAG_PERSIST_DIR=${LLM_ROUTER_LANGCHAIN_RAG_PERSIST_DIR:-"./workdir/plugins/utils/rag/langchain/${LLM_ROUTER_LANGCHAIN_RAG_COLLECTION}"}
export LLM_ROUTER_LANGCHAIN_RAG_COLLECTION=${LLM_ROUTER_LANGCHAIN_RAG_COLLECTION:-""}
export LLM_ROUTER_LANGCHAIN_RAG_EMBEDDER=${LLM_ROUTER_LANGCHAIN_RAG_EMBEDDER:-""}
export LLM_ROUTER_LANGCHAIN_RAG_DEVICE=${LLM_ROUTER_LANGCHAIN_RAG_DEVICE:-"cpu"}
export LLM_ROUTER_LANGCHAIN_RAG_CHUNK_SIZE=${LLM_ROUTER_LANGCHAIN_RAG_CHUNK_SIZE:-1024}
export LLM_ROUTER_LANGCHAIN_RAG_CHUNK_OVERLAP=${LLM_ROUTER_LANGCHAIN_RAG_CHUNK_OVERLAP:-100}
export LLM_ROUTER_LANGCHAIN_RAG_PERSIST_DIR=${LLM_ROUTER_LANGCHAIN_RAG_PERSIST_DIR:-""}

# ==================================================================================
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-true}

# ==================================================================================
# RUN MAIN APPLICATION
# ==================================================================================

YELLOW="\e[33m"
BLUE="\e[34m"
GREEN="\e[32m"
RESET="\e[0m"
# Instance name: LLM_ROUTER_INSTANCE wins, "localhost-dev" otherwise. It is
# exported so every child process and the log command see the same instance.
INSTANCE_NAME="${LLM_ROUTER_INSTANCE:-localhost-dev}"
export LLM_ROUTER_INSTANCE="${INSTANCE_NAME}"

function start_llm_router()
{
  printf '%bStarting LLMRouter server instance %b%s%b ' \
  "$YELLOW" "$BLUE" "$INSTANCE_NAME" "$RESET"
  printf "\n"

  llm-router server start -i "${INSTANCE_NAME}"
}

function show_llm_router_logs()
{
  for _ in {1..50}; do
    printf '%b*%b' "$GREEN" "$RESET"
    sleep 0.1
  done
  printf "\n"

  llm-router server log -i "${INSTANCE_NAME}"
}


start_llm_router

show_llm_router_logs
