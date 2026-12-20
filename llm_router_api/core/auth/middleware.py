"""
Flask before_request auth middleware.

Installed once on the Flask app; inspects every incoming request and
decides whether to allow it to proceed or short-circuit with an error.
"""

from __future__ import annotations

import logging
import time
import threading

import redis

from flask import (
    Flask,
    Request,
    Response,
    request,
    jsonify,
    g,
)
from typing import Any, Dict, Optional, Tuple

from llm_router_api.base.constants import REST_API_LOG_LEVEL

from llm_router_api.core.auth.key_store.interface import KeyStoreInterface
from llm_router_api.core.auth.policies.engine import PermissionEngine
from llm_router_api.core.auth.policies.model import EndpointPermission
from llm_router_api.core.auth.rate_limiter import RedisRateLimiter, RateLimitResult
from llm_router_api.core.auth.errors import (
    AuthResult,
    auth_error_response,
    auth_429_response,
)

#: ``Retry-After`` of the 429 a full reservation answers with.  The hold is
#: released when the request in flight reports, and that is not knowable from
#: here — the value only has to be short enough that a client retries soon and
#: long enough that it does not spin.
BUDGET_RESERVE_RETRY_AFTER = 30

#: How often one key may repeat its "still in use during rotation grace"
#: warning, in seconds.  Once per key is the intent; the cooldown exists so a
#: client that never picks up the new key does not log that on every request.
ROTATION_GRACE_LOG_COOLDOWN = 3600

#: Entries kept in the per‑process rotation‑grace log book.
ROTATION_GRACE_LOG_MAX_KEYS = 1024


class AuthMiddleware:
    """
    Central auth middleware installed via ``@flask_app.before_request``.

    It performs four steps:
    1. **Extract** the API key from headers or query string.
    2. **Authenticate** (hash lookup → key record).
    3. **Authorize** (policy → endpoint permission).
    4. **Rate-limit** (sliding window check).

    Public endpoints (listed in ``LLM_ROUTER_AUTH_PUBLIC_ENDPOINTS``, default
    ``/metrics,/health``) bypass all checks — they are always accessible regardless
    of auth configuration. Matching is done on the raw request path, so an entry only
    matches routes actually registered at that path: endpoints built with
    ``dont_add_api_prefix=False`` live under ``LLM_ROUTER_EP_PREFIX`` (``/api`` by
    default) and need the prefixed entry. See
    :data:`~.policies.engine._ENDPOINT_PERMISSION_MAP`
    for the full mapping of authenticated endpoints
    to their required permission types.
    """

    def __init__(
        self,
        key_store: KeyStoreInterface,
        rate_limiter: RedisRateLimiter,
        perm_engine: PermissionEngine,
        auth_config: Dict[str, Any],
    ) -> None:
        self._store = key_store
        self._limiter = rate_limiter
        self._engine = perm_engine
        self._config = auth_config
        self._logger: Optional[logging.Logger] = None  # lazily initialized
        #: key_id → when the "still in grace" warning was last logged.
        self._rotation_warned: Dict[str, float] = {}
        self._rotation_lock = threading.Lock()

    @property
    def logger(self) -> logging.Logger:
        """
        Lazily initialize and return the logger.
        """

        if self._logger is None:
            from rdl_ml_utils.utils.logger import prepare_logger

            self._logger = prepare_logger(
                "llm_router_api.auth.middleware",
                log_level=REST_API_LOG_LEVEL,
                use_default_config=True,
            )
        return self._logger

    # -- entry point -------------------------------------------------
    def get_auth_result(self, request_obj: Request) -> AuthResult:
        """
        Run the full auth flow and return a result.

        Parameters
        ----------
        request_obj : flask.Request
            The current Flask request object.

        Returns
        -------
        AuthResult
        """
        # 1. Public endpoints — always pass
        if self._is_public_endpoint(request_obj.path):
            return AuthResult(
                allowed=True, reason="public_endpoint", status_code=200
            )

        # 2. Extract key
        key, key_id = self._extract_key(request_obj)
        if key is None:
            lockout = self._throttle_failed_auth(request_obj)
            if lockout is not None:
                return lockout
            return AuthResult(allowed=False, reason="missing_key", status_code=401)

        # 3. Authenticate — plaintext lookup (avoids bcrypt salt mismatch)
        key_record = self._store.get_key_by_plain_sync(key)
        if key_record is None:
            self.logger.warning(
                "Authentication failed: invalid key (prefix=%s)",
                key[:7] if len(key) > 6 else key,
            )
            lockout = self._throttle_failed_auth(request_obj)
            if lockout is not None:
                return lockout
            return AuthResult(allowed=False, reason="invalid_key", status_code=401)

        # 3a. Check key status
        if not key_record.get("is_active", True):
            grace = key_record.get("grace_until")
            if grace and time.time() < grace:
                # In grace period — still allow, but say so: the operator who
                # rotated this key wants to know that the old one is still
                # being used, and a client that never adopts the new key would
                # otherwise keep using it until the window closes silently.
                self._note_rotation_grace(key_record)
            else:
                if key_record.get("rotated_to"):
                    return AuthResult(
                        allowed=False,
                        reason="key_rotated",
                        status_code=401,
                        key_id=key_id,
                    )
                return AuthResult(
                    allowed=False, reason="key_inactive", status_code=401
                )

        # 3b. Check expiry
        expires = key_record.get("expires_at")
        if expires and time.time() > expires:
            return AuthResult(allowed=False, reason="key_expired", status_code=401)

        # Update last_used_at (async — don't block)
        self._update_last_used(key_record)

        # 4. Authorize — policy check (default-deny; type + IP + budget gates)
        endpoint_key = f"{request_obj.method.upper()}:{request_obj.path}"
        model_name = self._get_model_name(request_obj)
        client_ip = self._get_client_ip(request_obj)

        # The budget gate compares against the *ledger*, not against the
        # (never incremented) ``budget_tokens_used`` field of the record: the
        # ledger is what every completed request adds to.  Read before the
        # check, so the gate sees the state as of the last completed request —
        # a handful of concurrent requests can therefore overshoot slightly
        # (``LLM_ROUTER_USAGE_BUDGET_RESERVE`` reserves instead).  Both halves
        # come from one ledger read: the tokens and the money of the same
        # request must not straddle a write.
        budget_key_id = str(key_record.get("key_id") or key_id)
        tokens_used, cost_used = self._usage_used(budget_key_id)

        permission: EndpointPermission = self._engine.resolve(
            key_record=key_record,
            endpoint_key=endpoint_key,
            model_name=model_name,
            client_ip=client_ip,
            tokens_used=tokens_used,
            cost_used=cost_used,
        )

        self._publish_budget(budget_key_id, permission)

        if not permission.allowed:
            self.logger.warning(
                "Authorization failed: key=%s endpoint=%s reason=%s",
                key_id,
                endpoint_key,
                "denied_by_policy",
            )
            return AuthResult(
                allowed=False, reason="endpoint_denied_by_policy", status_code=403
            )

        # 5. Rate limit — use the rate_limit from the resolved policy.
        # Use the real key id from the key store record (not the header
        # prefix) so that each key gets its own rate-limit bucket; the
        # prefix-based key_id is only a display label for unknown keys.
        real_key_id = key_record.get("key_id") or key_id
        rate_limit = getattr(permission, "rate_limit", None) or 60
        rate_result: RateLimitResult = self._limiter.is_allowed(
            key_id=real_key_id,
            ip=client_ip,
            limit=rate_limit,
        )

        if not rate_result.allowed:
            return AuthResult(
                allowed=False,
                reason="rate_limit",
                status_code=429,
                headers={"Retry-After": str(rate_result.retry_after)},
                key_id=real_key_id,
            )

        # 6. Budget reservation — the budget gate above reads the ledger, and
        #    nothing is added to it until the answer comes back, so N concurrent
        #    requests all pass the same check.  This request now *holds* its
        #    slice of the budget until the reporter settles it, which is what
        #    makes the next concurrent request see it.  Deliberately last:
        #    before the rate‑limit check a request that was about to be
        #    rejected would have tied up the budget for nothing.
        reservation = self._reserve_budget(request_obj, real_key_id, permission)
        if reservation is not None and not reservation.allowed:
            # Transient, unlike the gate's 403: the budget is not exhausted,
            # the requests in flight are.  Retry once they settle.
            self.logger.debug(
                "Budget reserved in full: key=%s budget=%s",
                real_key_id,
                getattr(permission, "budget_monthly_tokens", None),
            )
            return AuthResult(
                allowed=False,
                reason="budget_exceeded",
                status_code=429,
                headers={"Retry-After": str(BUDGET_RESERVE_RETRY_AFTER)},
                key_id=real_key_id,
            )

        # All checks passed — allow
        g.api_key_id = real_key_id
        g.api_key_prefix = key_record.get("key_prefix", "")
        g.api_key_policy = key_record.get("policy_name", "developer")
        if reservation is not None:
            # Where the reporter looks for the hold to release.
            g.api_key_reservation = reservation

        self.logger.debug(
            "Auth OK: key=%s endpoint=%s model=%s",
            real_key_id,
            endpoint_key,
            model_name,
        )

        return AuthResult(
            allowed=True,
            reason="authenticated",
            status_code=200,
            key_id=real_key_id,
            headers={"X-RateLimit-Remaining": str(rate_result.remaining)},
        )

    # -- helpers -------------------------------------------------
    def _is_public_endpoint(self, path: str) -> bool:
        """
        Check if a path is on the public endpoints list.
        """

        public_str = self._config.get(
            "public_endpoints", "/ping,/version,/models,/,/metrics,/health"
        )
        public_list = [p.strip() for p in public_str.split(",") if p.strip()]

        # Exact match first
        if path in public_list:
            return True

        # Prefix match for OpenAI-style paths (e.g. /v1/models → /models)
        for pub in public_list:
            v1_path = f"/v1{pub}"
            if path == v1_path:
                return True

        return False

    def _extract_key(self, request_obj: Request) -> Tuple[Optional[str], str]:
        """
        Extract the API key from headers or query string. Returns (key, key_id).
        """

        # Priority 1: Authorization: Bearer <key>
        auth_header = request_obj.headers.get("Authorization")
        if auth_header and auth_header.startswith("Bearer "):
            key = auth_header.split(" ", 1)[1].strip()
            key_id = f"Bearer:{key[:7] if len(key) > 6 else key}"
            return key, key_id

        # Priority 2: x-api-key header
        x_api_key = request_obj.headers.get("x-api-key")
        if x_api_key:
            key = x_api_key.strip()
            key_id = f"x-api-key:{key[:7] if len(key) > 6 else key}"
            return key, key_id

        # Priority 3 (deprecated): reject api_key in query strings but log a warning
        # to help identify clients still using the insecure channel.
        if "api_key" in request_obj.args or "api-key" in request_obj.args:
            self.logger.warning(
                "api_key in query string rejected; "
                "use Authorization or x-api-key header"
            )

        return None, ""

    def _get_model_name(self, request_obj: Request) -> Optional[str]:
        """
        Extract the model name from the request payload.
        """

        if request_obj.is_json:
            data = request_obj.get_json(silent=True)
            if data and isinstance(data, dict):
                return data.get("model") or data.get("engine")
        return None

    def _get_client_ip(self, request_obj: Request) -> str:
        """
        Determine the real client IP.

        ``X-Forwarded-For`` is attacker-controlled and is only honoured when
        the *direct* peer (``remote_addr``) is a configured trusted proxy
        (``LLM_ROUTER_TRUSTED_PROXIES``).  When the peer is not trusted the
        header is ignored and ``remote_addr`` is used — otherwise a client
        could rotate XFF to obtain a fresh rate-limit bucket per request.
        When the peer *is* a trusted proxy, the right-most (last) XFF entry
        is the original client (proxies append, not prepend).
        """

        remote = request_obj.remote_addr or "unknown"
        trusted = self._trusted_proxies()
        if trusted and self._ip_trusted(remote, trusted):
            forwarded = request_obj.headers.get("X-Forwarded-For")
            if forwarded:
                parts = [p.strip() for p in forwarded.split(",") if p.strip()]
                if parts:
                    return parts[-1]
        return remote

    def _trusted_proxies(self) -> list[str]:
        """
        Normalised list of trusted proxy IPs/CIDRs from config (empty = none).
        """
        raw = self._config.get("trusted_proxies")
        if not raw:
            return []
        if isinstance(raw, (list, tuple, set)):
            return [str(p).strip() for p in raw if str(p).strip()]
        return [p.strip() for p in str(raw).split(",") if p.strip()]

    @staticmethod
    def _ip_trusted(ip: str, trusted: list[str]) -> bool:
        """
        Return True if *ip* is in *trusted* (exact IP or CIDR).
        """
        import ipaddress

        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return False
        for entry in trusted:
            try:
                if "/" in entry:
                    if addr in ipaddress.ip_network(entry, strict=False):
                        return True
                elif addr == ipaddress.ip_address(entry):
                    return True
            except ValueError:
                continue
        return False

    def _throttle_failed_auth(self, request_obj: Request) -> Optional[AuthResult]:
        """
        Record a failed-authentication attempt against the client IP and return
        a 429 lockout result once the per-IP failure budget is exceeded.

        Uses the same sliding-window limiter as per-key rate limiting, in a
        dedicated ``__auth_fail__`` bucket, so failed attempts (which never
        reach the key-scoped limiter) are still throttled — protecting the
        lookup path from brute-force / DoS.

        Returns
        -------
        Optional[AuthResult]
            A 429 result when locked out; ``None`` when the attempt is within
            budget (and has been recorded), so the caller returns its own
            specific 401 reason.
        """
        limit = self._config.get("auth_failure_limit", 0)
        if not limit:
            return None
        client_ip = self._get_client_ip(request_obj)
        try:
            result = self._limiter.is_allowed(
                key_id="__auth_fail__",
                ip=client_ip,
                limit=limit,
            )

        except redis.exceptions.ConnectionError as exc:
            self.logger.warning(
                "Authentication failure throttle unavailable: %s",
                exc,
            )
            return None
        if not result.allowed:
            return AuthResult(
                allowed=False,
                reason="rate_limit",
                status_code=429,
                headers={"Retry-After": str(result.retry_after)},
            )
        return None

    def _note_rotation_grace(self, key_record: Dict[str, Any]) -> None:
        """
        Mark a retired key that is still used inside its grace window.

        Logged **once per key per cooldown** (see
        :data:`ROTATION_GRACE_LOG_COOLDOWN`) and stashed on ``flask.g``, so a
        report can tell "this request ran on a key that is being rotated"
        without a second key‑store round trip.

        Parameters
        ----------
        key_record : dict
            The retired key's record.
        """
        key_id = str(key_record.get("key_id") or "?")
        successor = str(key_record.get("rotated_to") or "?")
        now = time.time()
        with self._rotation_lock:
            if len(self._rotation_warned) > ROTATION_GRACE_LOG_MAX_KEYS:
                self._rotation_warned = {
                    found: at
                    for found, at in self._rotation_warned.items()
                    if now - at < ROTATION_GRACE_LOG_COOLDOWN
                }
            last = self._rotation_warned.get(key_id)
            if last is not None and now - last < ROTATION_GRACE_LOG_COOLDOWN:
                return
            self._rotation_warned[key_id] = now
        self.logger.warning(
            "Key %s was rotated to %s and is still in use during its grace "
            "window (until %.0f) — the client should adopt the new key",
            key_id,
            successor,
            float(key_record.get("grace_until") or 0.0),
        )
        from flask import has_request_context

        if has_request_context():
            g.api_key_rotation_grace = key_id
            g.api_key_rotated_to = successor

    def _reserve_budget(
        self,
        request_obj: Any,
        key_id: str,
        permission: EndpointPermission,
    ) -> Optional[Any]:
        """
        Hold a slice of the key's monthly token budget for this request.

        Returns ``None`` — "no hold" — when the policy declares no token
        budget, when reservation is switched off, when the ledger is off or
        broken, or when nothing could be estimated.  A hold that cannot be
        taken is not a failure: the gate above already checked the settled
        usage, and this only closes the concurrent burst.

        Parameters
        ----------
        request_obj : Any
            The request being authorized; ``max_tokens`` decides the hold.
        key_id : str
            Real key id from the key store record.
        permission : EndpointPermission
            Resolved permission, which carries the budget.

        Returns
        -------
        Any
            A :class:`~llm_router_api.core.usage.BudgetReservation` — allowed or
            not — or ``None`` when there is no budget to hold against.
        """
        from llm_router_api.base.constants import (
            BUDGET_RESERVE_TOKENS,
            USAGE_BUDGET_RESERVE,
        )

        total = getattr(permission, "budget_monthly_tokens", None)
        if not total or not USAGE_BUDGET_RESERVE:
            return None
        amount = self._reserve_estimate(request_obj, BUDGET_RESERVE_TOKENS)
        try:
            from llm_router_api.core.usage import get_usage_ledger

            ledger = get_usage_ledger()
            if not ledger.enabled:
                return None
            return ledger.reserve_budget(key_id, int(total), amount)
        except Exception as exc:  # a broken ledger must not block auth
            self.logger.debug("Budget reserve failed for key=%s: %s", key_id, exc)
            return None

    @staticmethod
    def _reserve_estimate(request_obj: Any, default: int) -> int:
        """
        Return the tokens one in‑flight request holds.

        The request's own ceiling when it declares one — every provider names
        it differently — and the configured default otherwise.  It is a
        placeholder rather than a prediction: the hold is settled against the
        real count when the answer arrives.

        Parameters
        ----------
        request_obj : Any
            The request being authorized.
        default : int
            Fallback hold, in tokens.

        Returns
        -------
        int
            Tokens to hold; never negative.
        """
        try:
            if getattr(request_obj, "is_json", False):
                data = request_obj.get_json(silent=True)
                if isinstance(data, dict):
                    for field in (
                        "max_tokens",
                        "max_completion_tokens",
                        "max_new_tokens",
                        "num_predict",
                    ):
                        value = data.get(field)
                        if value is None or isinstance(value, bool):
                            continue
                        number = int(value)
                        if number > 0:
                            return number
        except Exception as exc:  # an unreadable body is not worth failing on
            _ = exc
        return max(0, int(default))

    def _usage_used(self, key_id: str) -> Tuple[Optional[int], Optional[float]]:
        """
        Return what *key_id* has used this month, in tokens and in USD.

        ``None`` for either half means "not looked up" (tracking off, no
        ledger) and lets the policy engine fall back to the stored counters.

        Parameters
        ----------
        key_id : str
            Real key id from the key store record.

        Returns
        -------
        Tuple[Optional[int], Optional[float]]
            ``(tokens_used, cost_used_usd)``, each ``None`` when the ledger
            could not be read.
        """
        try:
            from llm_router_api.core.usage import get_usage_ledger

            ledger = get_usage_ledger()
            if not ledger.enabled:
                return None, None
            tokens, cost = ledger.used_totals(key_id)
            return tokens, cost
        except Exception as exc:  # a broken ledger must not block auth
            self.logger.debug("Usage lookup failed for key=%s: %s", key_id, exc)
            return None, None

    def _publish_budget(self, key_id: str, permission: EndpointPermission) -> None:
        """
        Set the budget gauges for a key that declares a budget.

        Only keys whose policy declares a budget are published, so each gauge
        stays one series per budgeted key instead of one per key.  The two
        dimensions get their own series (``key_budget_usage_tokens`` /
        ``key_budget_usage_cost_usd``) because they are different units, and a
        key may declare either or both.
        """
        tokens_total = getattr(permission, "budget_monthly_tokens", None)
        cost_total = getattr(permission, "budget_monthly_cost_usd", None)
        if not tokens_total and cost_total is None:
            return
        used = int(getattr(permission, "tokens_used", 0) or 0)
        cost_used = float(getattr(permission, "cost_used", 0.0) or 0.0)
        try:
            from flask import current_app, has_app_context

            if not has_app_context():
                return
            # Stashed for ``/api/usage``, which would otherwise have to resolve
            # the key's policy through the (async) key store to learn the limit.
            if tokens_total:
                g.api_key_budget = int(tokens_total)
                g.api_key_tokens_used = used
            if cost_total is not None:
                g.api_key_budget_cost_usd = float(cost_total)
                g.api_key_cost_used = cost_used
            metrics = current_app.extensions.get("auth_metrics")
            if metrics is not None:
                if tokens_total:
                    metrics.set_budget(key_id, used, int(tokens_total))
                if cost_total is not None:
                    metrics.set_budget_cost(key_id, cost_used, float(cost_total))
        except Exception as exc:  # metrics must never break auth
            self.logger.debug(
                "Budget gauge publish failed for key=%s: %s", key_id, exc
            )

    def _update_last_used(self, key_record: Dict[str, Any]) -> None:
        """
        Mark the key as used (async-friendly).
        """

        key_id = key_record.get("key_id")
        if not key_id:
            return
        try:
            import asyncio

            loop = asyncio.get_running_loop()
            loop.create_task(self._update_last_used_async(key_id))
        except RuntimeError:
            # No running event loop — run synchronously in background
            threading.Thread(
                target=self._update_last_used_sync,
                args=(key_id,),
                daemon=True,
            ).start()

    async def _update_last_used_async(self, key_id: str) -> None:
        """
        Async version of last-used update.
        """

        if hasattr(self._store, "update_last_used"):
            await self._store.update_last_used(key_id)

    def _update_last_used_sync(self, key_id: str) -> None:
        """
        Sync version of last-used update.
        """

        if hasattr(self._store, "update_last_used_sync"):
            self._store.update_last_used_sync(key_id)


def install_auth_middleware(
    flask_app: Flask,
    store: KeyStoreInterface,
    auth_config: Dict[str, Any],
    redis_client: Optional[redis.Redis] = None,
) -> None:
    """
    Install the auth middleware on the Flask app.

    This function is called from ``FlaskEngine.prepare_flask_app()``
    when ``LLM_ROUTER_AUTH_ENABLED`` is ``"true"``.

    Public endpoints (listed in ``LLM_ROUTER_AUTH_PUBLIC_ENDPOINTS``, default
    ``/metrics,/health``) bypass all auth checks; the match is against the full
    request path, so prefixed routes need prefixed entries. All other endpoints
    are mapped to required permission types in
    :data:`~llm_router_api.core.auth.policies.engine._ENDPOINT_PERMISSION_MAP`.

    Parameters
    ----------
    flask_app : Flask
        The Flask application to instrument.
    store : KeyStoreInterface
        The key store used for lookups.
    auth_config : Dict
        Authentication configuration dict.
    redis_client : Optional[redis.Redis], optional
        A verified Redis client (from the key store factory). When provided,
        rate limiting shares the same connection as the key store — no second
        bootstrap attempt is needed.  Defaults to ``None`` (falls back to
        reading auth Redis env vars and connecting directly).
    """
    rate_limiter = RedisRateLimiter(redis_client=redis_client)
    perm_engine = PermissionEngine()
    auth = AuthMiddleware(store, rate_limiter, perm_engine, auth_config)

    @flask_app.before_request
    def auth_hook() -> Optional[Response]:
        result = auth.get_auth_result(request)

        # Public endpoint — allow immediately
        if result.allowed and result.reason == "public_endpoint":
            return None

        # Auth failure
        if not result.allowed:
            # Special handling for 429 — the rate limiter and the budget
            # reservation both answer with one, and both want the
            # OpenAI‑shaped body and the ``Retry-After`` header.
            if result.status_code == 429:
                retry_after = result.headers.get("Retry-After", "60")
                response = jsonify(auth_429_response(retry_after))
                response.status_code = 429
                response.headers["Retry-After"] = str(retry_after)
                return response

            response = jsonify(
                auth_error_response(result.reason, result.status_code)
            )
            response.status_code = result.status_code
            for k, v in result.headers.items():
                response.headers[k] = v
            return response

        # Auth success — continue
        if result.key_id:
            g.api_key_id = result.key_id
        return None

    @flask_app.after_request
    def add_auth_headers(response: Response) -> Response:
        """
        Add auth-related headers to every response.
        """

        if hasattr(g, "api_key_id") and g.api_key_id:
            response.headers["X-Auth-Key"] = (
                g.api_key_prefix
            )  # prefix only for security
        return response
