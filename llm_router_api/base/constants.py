"""
Constants and configuration for the llm‑router service.

All values are loaded from environment variables, allowing the deployment
environment to control behaviour without code changes.  The module groups the
settings by purpose (paths, server, Redis, masking, guardrails, plugins, etc.)
and validates the configuration via ``_StartAppVerificator``; the checks run
when the server is built (:func:`verify_startup_config`, called by
:meth:`~llm_router_api.core.engine.FlaskEngine.prepare_flask_app`), not at
import time — a bare ``import`` of this module needs no environment set up.
"""

import os
from pathlib import Path
from typing import List, Optional

from rdl_ml_utils.utils.env import bool_env_value

from llm_router_api.base.constants_base import (
    _DontChangeMe,
    POSSIBLE_BALANCE_STRATEGIES,
    BalanceStrategies,
)

# Directory with predefined system prompts
PROMPTS_DIR = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}PROMPTS_DIR", "resources/prompts"
).strip()

# Models config file
MODELS_CONFIG_FILE = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}MODELS_CONFIG",
    "resources/configs/models-config.json",
).strip()

# JSON Schema the models config is checked against when it is loaded.  The
# file is also what an editor completes a config against; ``off`` (or any of
# its synonyms) skips the check, and a path that is not there is not an error.
MODELS_CONFIG_SCHEMA = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}MODELS_CONFIG_SCHEMA",
    "resources/schemas/models-config.schema.json",
).strip()

# Timeout to external models api
EXTERNAL_API_TIMEOUT = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}EXTERNAL_TIMEOUT", 300)
)

# Connect-phase timeout (seconds) for outbound provider calls.  The read
# budget stays ``EXTERNAL_API_TIMEOUT``; the connect budget is short so a
# host that never accepts a connection fails fast and triggers failover.
HTTP_CONNECT_TIMEOUT_SECONDS = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}HTTP_CONNECT_TIMEOUT", 5)
)

# Wall-clock budget for a *whole* incoming request, including every provider
# failover.  Failover is bounded by an attempt count (``MAX_RECONNECTIONS``)
# but every attempt carries its own ``EXTERNAL_API_TIMEOUT``, so with a few
# hanging providers a single request can occupy its server thread for tens of
# minutes.  Once this deadline passes the dispatcher stops failing over and
# reports the last provider error instead.  The check happens *between*
# attempts, so the hard ceiling is this value plus one provider timeout.
# Defaults to two provider timeouts: enough for a normal failover chain of
# fast-failing providers, low enough to kill the multi-minute tail.
# ``0`` or a negative value disables the deadline.
REQUEST_DEADLINE_SECONDS = int(
    os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}REQUEST_DEADLINE",
        2 * EXTERNAL_API_TIMEOUT if EXTERNAL_API_TIMEOUT > 0 else 600,
    )
)

# Maximum number of connections kept open to a single provider host by the
# shared outbound ``requests.Session`` (see ``core/http_session.py``).  Sized
# to comfortably cover the default thread count of a Gunicorn worker.
HTTP_POOL_MAXSIZE = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}HTTP_POOL_MAXSIZE", 32)
)

# Number of extra attempts for **connection-establishment** failures of an
# outbound call.  Only a socket that was never established is retried, so a
# retried call can never have been executed (and billed) by the provider.
# Response-status and read retries are deliberately not configured:
# re-deciding where a failed request should go is the job of the provider
# failover in ``core/model_handler.py``, which picks a *different* provider.
HTTP_CONNECT_RETRIES = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}HTTP_CONNECT_RETRIES", 1)
)

# When true, health-check and keep-alive probes make a single connection
# attempt instead of retrying.  A refused probe is exactly the condition that
# produces the repeated urllib3 ``Retrying ... after connection broken``
# warning lines, so this is the operator's switch to silence them: a probe is
# a measurement of one attempt, the monitor's own
# ``max_consecutive_failures`` hysteresis already handles flapping hosts, and
# the request path (real user traffic) keeps its retry policy untouched.
NO_WARN_PROBE_RETRIES = bool_env_value(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}NO_WARN_PROBE_RETRIES"
)

# Gunicorn worker timeout (0 disables the worker kill).
#
# A request that runs longer than this makes the arbiter consider the worker
# stuck and SIGKILL it.  This service streams, so a generation can legitimately
# run for minutes; the *request* is already bounded by
# ``REQUEST_DEADLINE_SECONDS`` and the *provider* by ``EXTERNAL_API_TIMEOUT``,
# and a wedged worker is recycled by ``SERVER_MAX_REQUESTS`` - so 0 (disabled)
# is the safe default here, not a leak: the bounds above are what keep a hung
# request from holding a thread forever.
LLM_ROUTER_API_TIMEOUT = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}TIMEOUT", 0)
)

# Default name of a logging file
REST_API_LOG_FILE_NAME = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}LOG_FILENAME", "llm-router.log"
).strip()

# Default logging level
REST_API_LOG_LEVEL = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}LOG_LEVEL", "INFO"
).strip()

# Write logs to a file (in addition to console) when true.
LOG_TO_FILE = bool_env_value(f"{_DontChangeMe.MAIN_ENV_PREFIX}LOG_TO_FILE")

# Log-file rotation: rotate the log file once it reaches
# ``REST_API_LOG_MAX_BYTES`` and keep at most ``REST_API_LOG_BACKUP_COUNT``
# rotated files (``<name>.1`` … ``<name>.N``).  Defaults to 50 MB x 5 so a
# busy deployment cannot grow an unbounded log file on disk.
REST_API_LOG_MAX_BYTES = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}LOG_MAX_BYTES", 50 * 1024 * 1024)
)
REST_API_LOG_BACKUP_COUNT = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}LOG_BACKUP_COUNT", 5)
)

# Default prefix for each endpoint
DEFAULT_API_PREFIX = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}EP_PREFIX", "/api"
).strip()

# Run service as a proxy only
SERVICE_AS_PROXY = bool_env_value(f"{_DontChangeMe.MAIN_ENV_PREFIX}MINIMUM")

# =============================================================================
# REQUEST LIMITS
# =============================================================================
# Maximum request body size in bytes (default: 10 MB). Larger payloads are
# rejected with HTTP 413 to prevent memory exhaustion from oversized JSON.
MAX_REQUEST_BODY_SIZE = int(
    os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}MAX_REQUEST_BODY_SIZE", 10 * 1024 * 1024
    )
)

# =============================================================================
# SERVER CONFIGURATION
# =============================================================================
# Type of server, default is flask {flask, gunicorn, waitress}
SERVER_TYPE = (
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}SERVER_TYPE", "flask")
    .lower()
    .strip()
)

# Server port, default is 8080
SERVER_PORT = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}SERVER_PORT", "8080").strip()
)

# Number of workers (if server supports multiple workers), default: 4
SERVER_WORKERS_COUNT = int(
    os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}SERVER_WORKERS_COUNT", "2"
    ).strip()
)

# Number of threads (if the server supports multithreading), default: 8
SERVER_THREADS_COUNT = int(
    os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}SERVER_THREADS_COUNT", "8"
    ).strip()
)

# In some servers like gunicorn is able to set worker class (f.e. gevent)
# ``None`` means "not chosen by the operator" (see SERVER_WORKER_CLASS_DEFAULT).
# Annotated once instead of re-assigning an empty string to ``None``, so the
# name keeps a single type for a type checker.
SERVER_WORKERS_CLASS: Optional[str] = (
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}SERVER_WORKER_CLASS", "").strip()
    or None
)

# Worker class used when the operator has not chosen one.  ``gthread`` is the
# right default for this service: it serves streaming responses and, unlike
# the default ``sync`` class, it actually honours
# ``LLM_ROUTER_SERVER_THREADS_COUNT``.  With ``sync`` a worker handles one
# request at a time, so a single long generation occupies a whole worker and
# the configured thread count is silently ignored.
SERVER_WORKER_CLASS_DEFAULT = "gthread"

# Recycle a Gunicorn worker after this many requests, to bound the memory
# growth and connection-pool accumulation of a very long-lived worker.
# ``0`` disables recycling.
SERVER_MAX_REQUESTS = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}SERVER_MAX_REQUESTS", 1000)
)

# Random offset added to ``SERVER_MAX_REQUESTS`` per worker so a fleet does
# not recycle every worker at the same moment.
SERVER_MAX_REQUESTS_JITTER = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}SERVER_MAX_REQUESTS_JITTER", 100)
)

# Seconds a recycled worker may spend finishing the requests it is already
# serving.  A worker is only killed once this elapses, so it has to cover a
# full generation: it defaults to the outbound provider timeout, which is the
# longest a correctly-behaving request can take, and a long stream is
# therefore never truncated by recycling.
SERVER_GRACEFUL_TIMEOUT = int(
    os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}SERVER_GRACEFUL_TIMEOUT",
        EXTERNAL_API_TIMEOUT if EXTERNAL_API_TIMEOUT > 0 else 300,
    )
)

# Server host, default is localhost
SERVER_HOST = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}SERVER_HOST", "localhost"
).strip()

# Run server in debug mode
RUN_IN_DEBUG_MODE = bool_env_value(f"{_DontChangeMe.MAIN_ENV_PREFIX}IN_DEBUG")
if RUN_IN_DEBUG_MODE:
    REST_API_LOG_LEVEL = "DEBUG"

# =============================================================================
# Verbose mode: endpoints log RAW (UNMASKED) request params. NEVER enable on
# production -- the log then contains PII that masking would normally strip.
VERBOSE_MODE = bool_env_value(f"{_DontChangeMe.MAIN_ENV_PREFIX}VERBOSE")

# =============================================================================
# Use Prometheus to collect metrics
USE_PROMETHEUS = bool_env_value(f"{_DontChangeMe.MAIN_ENV_PREFIX}USE_PROMETHEUS")

# =============================================================================
# OpenTelemetry tracing.  Off by default and never a hard dependency: without
# it the request id, the log stamps and the ``traceparent`` continuation still
# work — only no spans are recorded.
TRACING_ENABLED = bool_env_value(f"{_DontChangeMe.MAIN_ENV_PREFIX}TRACING")

# Where the spans go: ``otlp`` (an OTLP/HTTP collector), ``console`` (stdout,
# for a first look) or ``none`` (a provider that records into nothing, e.g.
# when a distributor such as ``opentelemetry-instrument`` already set one up).
TRACING_EXPORTER = (
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}TRACING_EXPORTER", "otlp")
    .strip()
    .lower()
)

# OTLP/HTTP traces endpoint used when ``TRACING_EXPORTER`` is ``otlp``.
TRACING_OTLP_ENDPOINT = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}TRACING_OTLP_ENDPOINT",
    "http://localhost:4318/v1/traces",
).strip()

# ``service.name`` reported with the spans.
TRACING_SERVICE_NAME = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}TRACING_SERVICE_NAME", "llm-router"
).strip()

# =============================================================================
# Strategy for load balancing when a multi-provider model is available
SERVER_BALANCE_STRATEGY = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}BALANCE_STRATEGY", BalanceStrategies.BALANCED
).strip()

# =============================================================================
# REDIS CONFIGURATION
# =============================================================================
# Strategy for load balancing when a multi-provider model is available
REDIS_HOST = os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}REDIS_HOST", "").strip()
# Strategy for load balancing when a multi-provider model is available
REDIS_PORT = int(os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}REDIS_PORT", 6379))
# Redis database number
REDIS_DB = int(os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}REDIS_DB", 0))
# Redis password
REDIS_PASSWORD: Optional[str] = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}REDIS_PASSWORD", ""
).strip()
if not REDIS_PASSWORD:
    REDIS_PASSWORD = None
# Redis protocol version (default: 3, RESP3)
REDIS_PROTOCOL = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}REDIS_PROTOCOL", 3)
)

# =============================================================================
# MASKING
# =============================================================================
# If set to True, then each user request will be masked before the provider call
FORCE_MASKING = bool_env_value(f"{_DontChangeMe.MAIN_ENV_PREFIX}FORCE_MASKING")

# If True, then masking audit log will be handled
MASKING_WITH_AUDIT = bool_env_value(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}MASKING_WITH_AUDIT"
)

# Masking strategy pipeline in case when FORCE_MASKING
# Always a list, empty when the variable is unset.  The previous shape kept a
# plain ``str`` until the first truthy check rewrote it into a list, which made
# ``name in PIPELINE`` mean "substring of" on the string branch — a silent
# mis-hit for any short plugin name.  A list keeps ``in`` a membership test.
MASKING_STRATEGY_PIPELINE: List[str] = [
    _s.strip()
    for _s in os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}MASKING_STRATEGY_PIPELINE", ""
    ).split(",")
    if _s.strip()
]

# =============================================================================
# GUARDRAILS
# =============================================================================
# ----------- REQUEST GUARDRAIL
# If set to True, then each user request will be checked before the provider call
FORCE_GUARDRAIL_REQUEST = bool_env_value(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}FORCE_GUARDRAIL_REQUEST"
)

# If True, then guardrail audit log will be handled for each user request
GUARDRAIL_WITH_AUDIT_REQUEST = bool_env_value(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}GUARDRAIL_WITH_AUDIT_REQUEST"
)

# Guardrail strategy pipeline for request in case when FORCE_GUARDRAIL_REQUEST
GUARDRAIL_STRATEGY_PIPELINE_REQUEST: List[str] = [
    _s.strip()
    for _s in os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}GUARDRAIL_STRATEGY_PIPELINE_REQUEST", ""
    ).split(",")
    if _s.strip()
]
# -----------------------------------------------------------------------------
# ----------- RESPONSE GUARDRAIL
# If set to True, then each response will be checked before receive response
FORCE_GUARDRAIL_RESPONSE = bool_env_value(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}FORCE_GUARDRAIL_RESPONSE"
)

# If True, then guardrail audit log will be handled for response
GUARDRAIL_WITH_AUDIT_RESPONSE = bool_env_value(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}GUARDRAIL_WITH_AUDIT_RESPONSE"
)

# Guardrail strategy pipeline for response in case when FORCE_GUARDRAIL_RESPONSE
GUARDRAIL_STRATEGY_PIPELINE_RESPONSE: List[str] = [
    _s.strip()
    for _s in os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}GUARDRAIL_STRATEGY_PIPELINE_RESPONSE", ""
    ).split(",")
    if _s.strip()
]

# =============================================================================
# PLUGINS
# =============================================================================
# ----------- Utils plugins
UTILS_PLUGINS_PIPELINE: List[str] = [
    _s.strip()
    for _s in os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}UTILS_PLUGINS_PIPELINE", ""
    ).split(",")
    if _s.strip()
]

# =============================================================================
# AUTHENTICATION
# =============================================================================
# MASTER SWITCH — enable/disable ALL authentication
# Default: "false" (authentication disabled, all requests pass through)
LLM_ROUTER_AUTH_ENABLED = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_ENABLED", "false"
).strip().lower() in ("true", "1", "yes", "t")

# Key store backend: vault | redis | memory
LLM_ROUTER_AUTH_KEY_STORE = (
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_KEY_STORE", "memory")
    .strip()
    .lower()
)

# Memory store seed file — JSON array of key records (for dev/test).
LLM_ROUTER_AUTH_MEMORY_SEED_FILE = str(
    Path.home() / ".llm-router" / "configs" / "auth" / "memory-keys.json"
)

# Vault-specific settings
LLM_ROUTER_AUTH_VAULT_ADDR = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_VAULT_ADDR", ""
).strip()
LLM_ROUTER_AUTH_VAULT_PATH = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_VAULT_PATH",
    "secret/data/llm-router/api-keys",
).strip()
LLM_ROUTER_AUTH_VAULT_AUTH_METHOD = (
    os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_VAULT_AUTH_METHOD", "kubernetes"
    )
    .strip()
    .lower()
)
LLM_ROUTER_AUTH_VAULT_ROLE_ID = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_VAULT_ROLE_ID", ""
).strip()
LLM_ROUTER_AUTH_VAULT_SECRET_ID = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_VAULT_SECRET_ID", ""
).strip()

# =============================================================================
# AUTH REDIS CONFIGURATION (separate from general REDIS used by keepalive/LB)
# =============================================================================
# Redis connection for auth key store — completely independent env vars.
LLM_ROUTER_AUTH_REDIS_HOST = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_REDIS_HOST", ""
).strip()

LLM_ROUTER_AUTH_REDIS_PORT = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_REDIS_PORT", 6379)
)

LLM_ROUTER_AUTH_REDIS_DB = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_REDIS_DB", 0)
)

_llm_router_auth_redis_password = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_REDIS_PASSWORD", ""
).strip()
LLM_ROUTER_AUTH_REDIS_PASSWORD = (
    _llm_router_auth_redis_password if _llm_router_auth_redis_password else None
)

LLM_ROUTER_AUTH_REDIS_PROTOCOL = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_REDIS_PROTOCOL", 3)
)

# Redis cache settings for key lookups
LLM_ROUTER_AUTH_KEY_CACHE_TTL = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_KEY_CACHE_TTL", "300")
)
LLM_ROUTER_AUTH_KEY_CACHE_JITTER = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_KEY_CACHE_JITTER", "60")
)

# Rate limiting (applied automatically with auth — there is no separate
# toggle; see docs/RATE_LIMITING.md)
LLM_ROUTER_AUTH_DEFAULT_RATE_LIMIT = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_DEFAULT_RATE_LIMIT", "60")
)

# Public endpoints (always bypass auth)
LLM_ROUTER_AUTH_PUBLIC_ENDPOINTS = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_PUBLIC_ENDPOINTS",
    "/metrics,/health",
).strip()

# Trusted reverse proxies (CSV of IPs/CIDRs). X-Forwarded-For is honoured
# only when the direct peer is one of these; otherwise it is ignored and the
# real socket peer (remote_addr) is used. Empty = no proxy is trusted, so
# XFF is always ignored (safe default — prevents rate-limit bypass).
LLM_ROUTER_TRUSTED_PROXIES = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}TRUSTED_PROXIES", ""
).strip()

# Maximum failed-authentication attempts per client IP per window before the
# IP is locked out (429). 0 disables the lockout. Protects the (otherwise
# unauthenticated) lookup path from brute-force / DoS.
LLM_ROUTER_AUTH_FAILURE_LIMIT = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_FAILURE_LIMIT", "20")
)

# Key generation settings
LLM_ROUTER_AUTH_KEY_PREFIX = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_KEY_PREFIX", "sk-llmr-live"
).strip()
LLM_ROUTER_AUTH_KEY_LENGTH = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_KEY_LENGTH", "48")
)

# Key rotation
LLM_ROUTER_AUTH_ROTATION_GRACE_PERIOD = int(
    os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_ROTATION_GRACE_PERIOD", "3600"
    )
)

# Audit integration
LLM_ROUTER_AUTH_AUDIT = bool_env_value(f"{_DontChangeMe.MAIN_ENV_PREFIX}AUTH_AUDIT")

# =============================================================================
# TOKEN USAGE & COST
# =============================================================================
# MASTER SWITCH — token counting, the per-key ledger and the cost estimate.
# Default: "true".  Prometheus keeps working either way (the counters are
# recorded from the same call), but with this off nothing is accumulated per
# key, so budget_monthly_tokens and /api/usage stay empty.
USAGE_TRACKING = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}USAGE_TRACKING", "true"
).strip().lower() in ("true", "1", "yes", "t")

# Ask OpenAI-compatible providers (and vLLM) for `usage` in a streamed
# response: they omit it unless the request says stream_options.include_usage.
# Default: "true".  Turn it off per provider with
# provider_options.stream_options=false when a server rejects the field.
STREAM_INCLUDE_USAGE = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}STREAM_INCLUDE_USAGE", "true"
).strip().lower() in ("true", "1", "yes", "t")

# Lifetime [days] of one usage bucket in Redis.  The bucket name already
# carries the month (…:{key_id}:{YYYY-MM}), so this only decides how long the
# recent history stays readable — 40 days keeps the month that just ended.
USAGE_RETENTION_DAYS = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}USAGE_RETENTION_DAYS", "40")
)

# BUDGET RESERVATION — a key with a monthly budget can be overshot by the
# requests that are in flight: the gate reads the ledger before the request is
# served, and nothing is added to it until the answer comes back.  With this
# on, an authenticated request first *holds* a slice of the budget and the
# ledger counts the hold as spent, so concurrent requests see each other.
# Default: "true".  It only does anything for a policy that declares
# budget_monthly_tokens.
USAGE_BUDGET_RESERVE = os.environ.get(
    f"{_DontChangeMe.MAIN_ENV_PREFIX}USAGE_BUDGET_RESERVE", "true"
).strip().lower() in ("true", "1", "yes", "t")

# Tokens one in-flight request holds until it reports, when the request does
# not say for itself (`max_tokens` / `max_completion_tokens` /
# `max_new_tokens` / `num_predict`).  It is a placeholder, not a prediction:
# the hold is settled against the real count when the answer arrives, so this
# only decides how much of the budget a burst ties up in the meantime.
BUDGET_RESERVE_TOKENS = int(
    os.environ.get(f"{_DontChangeMe.MAIN_ENV_PREFIX}BUDGET_RESERVE_TOKENS", "4096")
)

# =============================================================================
# MONITORING DEFINITIONS
# =============================================================================
# Time in seconds between llm-router-services checks
ROUTER_SERVICES_MONITOR_INTERVAL_SECONDS = int(
    os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}SERVICES_MONITOR_INTERVAL_SECONDS", 5
    )
)

# Interval (in seconds) for model keepalive check
KEEPALIVE_MODEL_MONITOR_INTERVAL_SECONDS = int(
    os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}KEEPALIVE_MODEL_MONITOR_INTERVAL_SECONDS", 1
    )
)

# Time in seconds between next checks of models providers
PROVIDER_MONITOR_INTERVAL_SECONDS = int(
    os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}PROVIDER_MONITOR_INTERVAL_SECONDS", 5
    )
)

# Per‑provider health‑check ping timeout (seconds).  Busy LLM hosts
# (e.g. Ollama serving a large model) can take longer than 2 s to accept
# a *new* TCP connection while still serving keep‑alive traffic, so the
# default is generous and operator‑tunable.
PROVIDER_MONITOR_PING_TIMEOUT_SECONDS = float(
    os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}PROVIDER_MONITOR_PING_TIMEOUT_SECONDS",
        5.0,
    )
)

# Number of *consecutive* failed pings required before a provider is
# marked unavailable (hysteresis).  Prevents a single slow/busy ping from
# kicking a live provider out of the active pool.
PROVIDER_MONITOR_MAX_CONSECUTIVE_FAILURES = int(
    os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}PROVIDER_MONITOR_MAX_CONSECUTIVE_FAILURES",
        2,
    )
)

# Lifetime [s] of a single worker slot held by the
# ``first_available_optim_nworkers`` strategy.  A slot is a Redis lease whose
# score is refreshed while the owning router process keeps the request alive;
# when a process dies (OOM kill, container restart) its slots expire on their
# own and the provider's capacity is recovered without a restart.  It must
# comfortably exceed the longest expected request (including streaming), and
# the KeepAlive monitor renews it every ``KEEPALIVE_MODEL_MONITOR_INTERVAL_SECONDS``.
LB_SLOT_LEASE_SECONDS = int(
    os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}LB_SLOT_LEASE_SECONDS",
        120,
    )
)

# Maximum age [s] of a worker slot this process keeps renewing, counted from
# the moment the slot was acquired.  A lease is meant to be released by
# ``put_provider`` when the request ends; a request that forgets its token (an
# abandoned streaming response whose generator is never closed) would otherwise
# be re-advertised forever and permanently shrink the provider's capacity,
# because lease expiry alone only covers a *dead* process.  Slots older than
# this stop being renewed and expire within one ``LB_SLOT_LEASE_SECONDS``, so a
# running request may briefly share a slot instead of monopolising it.
# ``0`` or a negative value disables the cap (renew until released).
LB_SLOT_MAX_AGE_SECONDS = int(
    os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}LB_SLOT_MAX_AGE_SECONDS",
        1800,
    )
)

# Lifetime [s] of the “this host serves this model” pin (Redis key
# ``host:<host>``, field ``model``) used by the ``first_available_optim*``
# strategies.  The pin is refreshed on every selection, so a host that keeps
# receiving traffic stays reserved for its model indefinitely; only a host that
# nothing has selected for this long becomes available to another model again.
# Keep it well above the model reload time and above any traffic gap you expect
# – reloading a model costs minutes, and re-pinning is free.
LB_HOST_PIN_TTL_SECONDS = int(
    os.environ.get(
        f"{_DontChangeMe.MAIN_ENV_PREFIX}LB_HOST_PIN_TTL_SECONDS",
        3600,
    )
)


# =============================================================================
# STARTUP VALIDATION
# =============================================================================


class _StartAppVerificator:
    """
    Validate the startup configuration.

        The ``dont_run_if_something_is_wrong`` method raises informative
        exceptions when required environment variables are missing or contain
        invalid values.
    """

    @staticmethod
    def __verify_is_able_to_init() -> None:
        if not SERVICE_AS_PROXY:
            raise ValueError(
                f"Currently llm-proxy-api only supports service-as-proxy mode!\n"
                f"Environment: {_DontChangeMe.MAIN_ENV_PREFIX}MINIMUM "
                f"must be set as True/1/yes/t\n\n"
                ">> LLM_ROUTER_MINIMUM=1 python3 -m llm_router_api.rest_api\n\n"
            )

    @staticmethod
    def __verify_balancing_strategy() -> None:
        if SERVER_BALANCE_STRATEGY not in POSSIBLE_BALANCE_STRATEGIES:
            raise ValueError(
                f"{SERVER_BALANCE_STRATEGY} is not a valid strategy for balancing.\n"
                f"Available strategies: {POSSIBLE_BALANCE_STRATEGIES}\n\n"
            )

    @staticmethod
    def __verify_default_masking_strategy() -> None:
        if FORCE_MASKING and not MASKING_STRATEGY_PIPELINE:
            raise ValueError(
                "When FORCE_MASKING is set to `True`, you must specify the "
                "pipeline of masking strategies"
            )

    @staticmethod
    def __verify_default_request_guardrails() -> None:
        if GUARDRAIL_WITH_AUDIT_REQUEST:
            if not FORCE_GUARDRAIL_REQUEST:
                raise ValueError(
                    "`export LLM_ROUTER_FORCE_GUARDRAIL_REQUEST=1` environment is "
                    "required when `LLM_ROUTER_GUARDRAIL_WITH_AUDIT_REQUEST=1`\n\n"
                )

        if FORCE_GUARDRAIL_REQUEST and not GUARDRAIL_STRATEGY_PIPELINE_REQUEST:
            raise ValueError(
                "When FORCE_GUARDRAIL_REQUEST is set to `True`, you must specify the "
                "pipeline of guardrail strategies for each user request"
            )

    @staticmethod
    def __verify_default_response_guardrails() -> None:
        if GUARDRAIL_WITH_AUDIT_RESPONSE:
            if not FORCE_GUARDRAIL_RESPONSE:
                raise ValueError(
                    "`export LLM_ROUTER_FORCE_GUARDRAIL_RESPONSE=1` environment is "
                    "required when `LLM_ROUTER_GUARDRAIL_WITH_AUDIT_RESPONSE=1`\n\n"
                )
        if FORCE_GUARDRAIL_RESPONSE and not GUARDRAIL_STRATEGY_PIPELINE_RESPONSE:
            raise ValueError(
                "When FORCE_GUARDRAIL_RESPONSE is set to `True`, you must specify the "
                "pipeline of guardrail strategies for each response"
            )

    @staticmethod
    def __verify_utils_plugins_langchain_rag() -> None:
        from llm_router_plugins.utils.rag.langchain_plugin import LangchainRAGPlugin

        if LangchainRAGPlugin.name in UTILS_PLUGINS_PIPELINE:
            _lp_name = LangchainRAGPlugin.name
            from llm_router_plugins.utils.rag.engine.langchain import (
                LANGCHAIN_RAG_COLLECTION,
                LANGCHAIN_RAG_EMBEDDER,
                LANGCHAIN_RAG_DEVICE,
                LANGCHAIN_RAG_CHUNK_SIZE,
                LANGCHAIN_RAG_CHUNK_OVERLAP,
            )

            if not LANGCHAIN_RAG_COLLECTION:
                raise ValueError(
                    f"LANGCHAIN_RAG_COLLECTION is required when using "
                    f"{_lp_name} plugin. "
                    f"Export LLM_ROUTER_LANGCHAIN_RAG_COLLECTION "
                    f"with your collection name"
                )
            if not LANGCHAIN_RAG_EMBEDDER:
                raise ValueError(
                    f"LANGCHAIN_RAG_EMBEDDER is required when using "
                    f"{_lp_name} plugin. "
                    f"Export LLM_ROUTER_LANGCHAIN_RAG_EMBEDDER "
                    f"with chosen embedder name/path"
                )
            if not LANGCHAIN_RAG_DEVICE:
                raise ValueError(
                    f"LANGCHAIN_RAG_DEVICE is required when using "
                    f"{_lp_name} plugin. "
                    f"Export LLM_ROUTER_LANGCHAIN_RAG_DEVICE "
                    f"with chosen device (cpu, cuda:0, ...)"
                )
            if not LANGCHAIN_RAG_CHUNK_SIZE:
                raise ValueError(
                    f"LANGCHAIN_RAG_CHUNK_SIZE is required when using "
                    f"{_lp_name} plugin. "
                    f"Export LLM_ROUTER_LANGCHAIN_RAG_CHUNK_SIZE with size "
                    f"(in tokens) of stored chunks in the vector database"
                )
            if not LANGCHAIN_RAG_CHUNK_OVERLAP:
                raise ValueError(
                    f"LANGCHAIN_RAG_CHUNK_OVERLAP is required when using "
                    f"{_lp_name} plugin. "
                    f"Export LLM_ROUTER_LANGCHAIN_RAG_CHUNK_OVERLAP with size (in"
                    f" tokens) of overlapping stored chunks in the vector database"
                )

    def __verify_utils_plugins(self) -> None:
        if not UTILS_PLUGINS_PIPELINE:
            return

        self.__verify_utils_plugins_langchain_rag()

    def dont_run_if_something_is_wrong(self) -> None:
        """
        Verify all startup assumptions and the plugins system.

        Calls through to each individual verification method; if any
        checks fail they will raise before this function returns.
        """
        self.__verify_is_able_to_init()
        self.__verify_balancing_strategy()
        self.__verify_default_masking_strategy()
        self.__verify_default_request_guardrails()
        self.__verify_default_response_guardrails()
        self.__verify_utils_plugins()


def verify_startup_config() -> None:
    """
    Run the startup configuration checks.

    Called by :meth:`~llm_router_api.core.engine.FlaskEngine.prepare_flask_app`
    — every server path (``rest_api``, gunicorn, waitress, embedded engines)
    passes through it, so validation used to sit at import time of *this*
    module and any import of it (CLI, tests, examples) required
    ``LLM_ROUTER_MINIMUM=1`` in the environment.
    """
    _StartAppVerificator().dont_run_if_something_is_wrong()
