# Request Tracing — the id a request is known by

A request that fails somewhere inside the router is only traceable if the same identifier is in the
client's hands, in the logs of every component it passed through, and — when a tracer is configured
— in the spans of the whole call graph. None of that existed: the endpoint object is built once at
startup and shared by every concurrent request, so a per-request value on `self` belongs to whichever
request wrote it last, and nothing else named a request at all.

| Module | What lives there |
|--------|------------------|
| `llm_router_api/core/request_context.py` | the per-request context variables — the clock and the id |
| `llm_router_api/core/tracing.py` | the HTTP side: header adoption, the response echo, the log filter |

Installed by `FlaskEngine.prepare_flask_app()` — **first**, ahead of the auth and Prometheus hooks,
so an auth failure is already stamped with the id that answers it.

---

## 1. The id

```http
POST /v1/chat/completions
X-Request-ID: my-own-handle-42
```

```http
HTTP/1.1 200 OK
X-Request-ID: my-own-handle-42
```

* **A client that sends one gets it back.** The id of a request is only useful if the system that
  started it can find its way through the router's logs too.
* **A client that does not gets one.** `X-Request-ID` is 32 lowercase hex characters (a UUID without
  the dashes) on every response, success or error — including a `500`, which leaves through the same
  `after_request` hook as a `200`.
* Aliases are accepted on the way in, in this order: `X-Request-ID`,
  `X-Correlation-Id`. Gateways often name the id whatever their gateway calls it.

```python
from llm_router_api.core.request_context import current_request_id
from flask import g

current_request_id()   # "my-own-handle-42", or None outside a request
g.request_id           # the same, stashed by the before_request hook
```

**An id from a client is matched, not trusted.** It ends up in log lines and back out of a response
header, so it must be a string of at most 128 characters matching `[A-Za-z0-9][A-Za-z0-9._-]*` —
anything else (a newline, a tab, a colon, a 4 KiB of `a`) is replaced by a freshly minted id. Without
that check a client could pad a log line or smuggle a field into it.

---

## 2. The logs

`RequestIdFilter` stamps every log record with `record.request_id`, and the install splices
`[request_id=%(request_id)s]` onto the format of every handler of the root logger that does not
carry it yet — which is where `prepare_logger(use_default_config=True)` puts the console and file
handlers. One grep by id then returns the whole request:

```shell
grep 'my-own-handle-42' llm-router.log
```

The attribute is set on **every** record (`-` outside a request), so a custom format can use
`%(request_id)s` without blowing up on a background thread:

```python
logging.Formatter("%(asctime)s %(name)s %(levelname)s [%(request_id)s] %(message)s")
```

Pass `log_format=False` to `install_request_context()` to install the filter without touching the
formats — the attribute is still there, a formatter of your own just has to print it.

---

## 3. Notes

* **The id does not survive a provider failover as a new request.** It is one request; the retries
  and the `fallback_model` hops are the same id, which is what makes the log readable. (Same rule as
  the whole-request deadline in `request_context.request_start_time`.)
* **It is not a metric label.** Cardinality would be one series per request. Use it in logs and
  spans; use `llm_router_provider_calls_total` and friends for the graphs.
* **Concurrent requests cannot see each other's id** — the context variable is per thread/greenlet,
  which is the reason it is a context variable at all.

---

## See Also

* [`AUTHENTICATION.md`](AUTHENTICATION.md) — the auth hooks that run after the id is set
* [`ROUTING_METRICS.md`](ROUTING_METRICS.md) — the metrics that *do* have labels
