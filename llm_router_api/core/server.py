"""
Utility functions to launch the LLM Proxy REST API with various WSGI servers.

The module provides three convenience helpers:

* :func:`run_flask_server` – starts the API with Flask’s built‑in development
  server (useful for local testing).
* :func:`run_gunicorn_server` – runs the API with Gunicorn, offering
  production‑grade performance and streaming support.
* :func:`run_waitress_server` – runs the API with Waitress, a pure‑Python
  server that works well on Windows.

These helpers are used by ``rest_api.py`` to select the appropriate server
based on command‑line flags or the ``SERVER_TYPE`` configuration constant.
"""

import os
import signal
import logging

from flask import Flask

from typing import Any, Dict, Optional

from logging.handlers import RotatingFileHandler

from llm_router_api.core.engine import FlaskEngine
from llm_router_api.base.constants import (
    PROMPTS_DIR,
    MODELS_CONFIG_FILE,
    REST_API_LOG_FILE_NAME,
    REST_API_LOG_LEVEL,
    REST_API_LOG_MAX_BYTES,
    REST_API_LOG_BACKUP_COUNT,
    SERVER_GRACEFUL_TIMEOUT,
    SERVER_MAX_REQUESTS,
    SERVER_MAX_REQUESTS_JITTER,
    SERVER_WORKER_CLASS_DEFAULT,
)

logger = logging.getLogger(__name__)


def install_shutdown_hooks(engine: FlaskEngine) -> None:
    """
    Install a best‑effort graceful‑shutdown hook for *engine*.

    Registers a SIGTERM/SIGINT handler that calls ``engine.stop()`` so the
    background monitor thread is torn down cleanly on signal (in addition to
    the ``atexit`` hook the engine already registers and the ``daemon=True``
    threads as a final safety net).  Safe to call more than once.
    """

    def _handler(signum: int, frame: Optional[Any]) -> None:
        try:
            engine.stop()
        finally:
            # Restore default disposition and re‑raise so the process exits.
            signal.signal(signum, signal.SIG_DFL)
            raise SystemExit(128 + int(signum))

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):  # not in main thread / unsupported
            pass


# ------------------------------------------------------------------ #
# Flask app.logger does not inherit handlers from the root logger
# (Flask creates its own Logger instance).  This helper attaches the
# same file handler that _setup_dual_logging() created on the root so
# request-level logs also land in ``llm-router.log``.
# ------------------------------------------------------------------ #


def _writes_to(handler: logging.Handler, path: str) -> bool:
    """True if *handler* is a file handler already writing to *path*."""
    base = getattr(handler, "baseFilename", None)
    if base is None:
        return False
    try:
        return bool(os.path.realpath(base) == os.path.realpath(path))
    except OSError:
        return False


def _ensure_flask_logger_handlers(app: Flask) -> None:
    """Make sure *app*'s log lines reach the application log file.

    ``rest_api._setup_dual_logging()`` puts a ``RotatingFileHandler`` on the
    root logger when ``LLM_ROUTER_LOG_TO_FILE`` is set, and ``app.logger``
    propagates to root. Attaching a second handler for the *same* file would
    duplicate every line and, worse, let two handlers race through
    ``doRollover()``: each rotation renames the file down and deletes the
    newest backup, so a handler unaware of the other's rollover silently
    discards log data. Only add a dedicated handler when nothing else already
    writes to that path.
    """
    flask_logger = app.logger
    if any(isinstance(h, logging.FileHandler) for h in flask_logger.handlers):
        return
    for handler in logging.getLogger().handlers:
        if _writes_to(handler, REST_API_LOG_FILE_NAME):
            return
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    fh = RotatingFileHandler(
        REST_API_LOG_FILE_NAME,
        maxBytes=REST_API_LOG_MAX_BYTES,
        backupCount=REST_API_LOG_BACKUP_COUNT,
    )
    fh.setFormatter(fmt)
    flask_logger.addHandler(fh)


def run_flask_server(host: str, port: int, debug: bool = False) -> None:
    """
    Run the Flask development server for the LLM Proxy REST API.

    Parameters
    ----------
    host : str,
        Interface address to bind the server to.
    port : int,
        TCP port on which the server will listen to.
    debug : bool, optional
        Enable Flask debug mode. Useful during development. Defaults to ``False``.

    The function creates the Flask application via `_prepare_flask_app`
    and starts it with the supplied configuration.
    """
    logger_level = "DEBUG" if debug else REST_API_LOG_LEVEL

    _engine = FlaskEngine(
        prompts_dir=PROMPTS_DIR,
        models_config_path=MODELS_CONFIG_FILE,
        logger_file_name=REST_API_LOG_FILE_NAME,
        logger_level=logger_level,
    )
    install_shutdown_hooks(_engine)
    flask_app = _engine.prepare_flask_app()
    _ensure_flask_logger_handlers(flask_app)

    try:
        flask_app.run(host=host, port=port, debug=debug)
    except RuntimeError as exc:
        raise RuntimeError(f"Failed to run flask server: {exc}") from exc


def run_gunicorn_server(
    host: str,
    port: int,
    workers: int = 2,
    threads: int = 8,
    timeout: int = 0,
    log_level: str = "info",
    worker_class: Optional[str] = None,
) -> None:
    """
    Run the Flask app with Gunicorn
    (production-ready WSGI server with streaming support).
    """
    try:
        from gunicorn.app.base import BaseApplication
    except ImportError as exc:
        raise ImportError(
            "Gunicorn is not installed. Install it with: pip install gunicorn"
        ) from exc

    class StandaloneApplication(BaseApplication):  # type: ignore[misc]
        """
        Gunicorn ``BaseApplication`` wrapper for a Flask app.

        This subclass configures Gunicorn programmatically using the
        ``options`` dictionary supplied at initialization. It loads the
        Flask application provided via ``app`` and applies the given
        Gunicorn settings when ``run`` is invoked.
        """

        def __init__(
            self, app: Any, options: Optional[Dict[str, Any]] = None
        ) -> None:
            self.options = options or {}
            self.application = app
            super().__init__()

        def load_config(self) -> None:
            for key, value in self.options.items():
                if key in self.cfg.settings and value is not None:
                    self.cfg.set(key.lower(), value)

        def load(self) -> Any:
            return self.application

    logger_level_app = (
        "DEBUG" if log_level.lower() == "debug" else REST_API_LOG_LEVEL
    )

    app = FlaskEngine(
        prompts_dir=PROMPTS_DIR,
        models_config_path=MODELS_CONFIG_FILE,
        logger_file_name=REST_API_LOG_FILE_NAME,
        logger_level=logger_level_app,
    ).prepare_flask_app()
    _ensure_flask_logger_handlers(app)

    # ``sync`` is Gunicorn's own default, and it ignores ``threads``: one
    # worker serves a single request at a time, so a long generation blocks a
    # whole worker and the configured thread count is silently wasted.  A
    # threaded worker is what this service needs, so it is also the fallback.
    configured_worker_class = (worker_class or "").strip()
    resolved_worker_class = configured_worker_class or SERVER_WORKER_CLASS_DEFAULT

    options = {
        "bind": f"{host}:{port}",
        "workers": workers,
        "threads": threads,
        "timeout": timeout,
        "loglevel": log_level,
        "accesslog": "-",
        "errorlog": "-",
        "keepalive": 75,
        "worker_class": resolved_worker_class,
        # Recycle workers to bound long-run memory growth; the jitter keeps a
        # fleet from recycling in lockstep, and ``graceful_timeout`` gives an
        # in-flight generation room to finish (see constants.py).
        "max_requests": SERVER_MAX_REQUESTS,
        "max_requests_jitter": SERVER_MAX_REQUESTS_JITTER,
        "graceful_timeout": SERVER_GRACEFUL_TIMEOUT,
    }

    logger.info(
        "Gunicorn configuration: workers=%s threads=%s worker_class=%s "
        "timeout=%s max_requests=%s(+%s) graceful_timeout=%s",
        workers,
        threads,
        resolved_worker_class,
        timeout,
        SERVER_MAX_REQUESTS,
        SERVER_MAX_REQUESTS_JITTER,
        SERVER_GRACEFUL_TIMEOUT,
    )

    StandaloneApplication(app, options).run()


def run_waitress_server(host: str, port: int, threads: int = 4) -> None:
    """
    Run the Flask app with Waitress
    (pure-Python production server, Windows-friendly).

    Parameters
    ----------
    host : str,
        Interface address.
    port : int,
        TCP port.
    threads : int, optional
        Number of threads for handling requests. Defaults to 4.

    Notes
    -----
    Requires Waitress installed: pip install waitress
    """
    try:
        from waitress import serve
    except ImportError as exc:
        raise ImportError(
            "Waitress is not installed. Install it with: pip install waitress"
        ) from exc

    _engine = FlaskEngine(
        prompts_dir=PROMPTS_DIR,
        models_config_path=MODELS_CONFIG_FILE,
        logger_file_name=REST_API_LOG_FILE_NAME,
        logger_level=REST_API_LOG_LEVEL,
    )
    install_shutdown_hooks(_engine)
    app = _engine.prepare_flask_app()
    _ensure_flask_logger_handlers(app)

    logger.info(
        "Starting Waitress server on %s:%s with %s threads...", host, port, threads
    )
    serve(app, host=host, port=port, threads=threads, channel_timeout=300)
