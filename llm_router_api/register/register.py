"""
FlaskEndpointRegistrar

A tiny helper that wires `llm_router_api.endpoints.endpoint_i.EndpointI`
objects into a Flask application (or Blueprint).
Only the registration logic is kept – validation of required / optional
arguments is left to the endpoint implementation itself.
"""

from __future__ import annotations

import logging

from typing import (
    Callable,
    Iterable,
    Any,
    Dict,
    Literal,
    Set,
    Tuple,
    Optional,
    Generator,
    Iterator,
)
from flask import Flask, Blueprint, request, jsonify, Response, stream_with_context

from rdl_ml_utils.utils.logger import prepare_logger

from llm_router_api.endpoints.endpoint_i import EndpointI
from llm_router_api.core.errors import NoProviderAvailable, sanitize_error_message
from llm_router_api.base.constants import DEFAULT_API_PREFIX


class FlaskEndpointRegistrar:
    """
    Register ``EndpointI`` instances as Flask routes.

    Parameters
    ----------
    app : Flask, optional
        Flask application that will receive the routes.
        Either *app* or *blueprint* must be supplied.
    blueprint : Blueprint, optional
        Blueprint to which the routes will be attached.
    url_prefix : str, optional
        Prefix prepended to every endpoint URL (e.g. ``"/api/v1"``).
    logger : logging.Logger, optional
        Logger used for diagnostic messages.
        If omitted, a module‑level logger is created.
    """

    def __init__(
        self,
        app: Optional[Flask] = None,
        blueprint: Optional[Blueprint] = None,
        url_prefix: str = DEFAULT_API_PREFIX,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        if app is None and blueprint is None:
            raise ValueError("Either `app` or `blueprint` must be provided")

        self._app = app
        self._bp = blueprint

        self._prefix = ""
        if url_prefix and len(url_prefix):
            if not url_prefix.startswith("/"):
                url_prefix = "/" + url_prefix
            self._prefix = url_prefix

        self._logger = logger or prepare_logger(__name__, use_default_config=True)
        self._registered_rules: Set[Tuple[str, str]] = set()

    def register_endpoints(self, endpoints: Iterable[EndpointI]) -> None:
        """
        Register a collection of endpoints.

        Parameters
        ----------
        endpoints : Iterable[EndpointI]
            Any iterable producing concrete ``EndpointI`` objects.
        """
        for ep in endpoints:
            self.register_endpoint(ep)

    def register_endpoint(self, endpoint: EndpointI) -> None:
        """
        Register a single endpoint as a Flask view.

        The view simply extracts request parameters (query string for GET,
        JSON / form data for POST) and forwards them to ``endpoint.run_ep``.
        The result (or an empty dict) is returned as JSON with HTTP 200.

        Parameters
        ----------
        endpoint : EndpointI
            Concrete endpoint implementation.

        Raises
        ------
        RuntimeError
            If a route with the same URL and HTTP method has already been registered.
        """
        url = endpoint.name
        method = endpoint.method.upper()

        # Normalize the rule – ensure it starts with a slash and prepend prefix
        if not url.startswith("/"):
            url = "/" + url

        full_rule = f"{self._prefix}{url}" if endpoint.add_api_prefix else url

        # Detect duplicates
        key = (full_rule, method)
        if key in self._registered_rules:
            raise RuntimeError(f"Duplicate route: {method} {full_rule}")
        self._registered_rules.add(key)

        # Build Flask view and register it
        view = self._make_view(endpoint)
        endpoint_name = f"{endpoint.__class__.__name__}:{method}:{full_rule}"

        if self._bp is not None:
            self._bp.add_url_rule(
                full_rule,
                endpoint=endpoint_name,
                view_func=view,
                methods=[method],
            )
        else:
            if self._app is None:
                raise RuntimeError("App is not defined!")

            self._app.add_url_rule(
                full_rule,
                endpoint=endpoint_name,
                view_func=view,
                methods=[method],
            )

        self._logger.info(
            "Registered endpoint %s %s (%s)",
            method,
            full_rule,
            endpoint.__class__.__name__,
        )

    def _make_view(self, endpoint: EndpointI) -> Callable[[], Any]:
        def handler() -> Any:
            try:
                params = self._extract_params(endpoint.method)
            except Exception as exc:
                return (
                    jsonify(
                        {
                            "error": "bad_request",
                            "details": sanitize_error_message(str(exc)),
                        }
                    ),
                    400,
                )

            try:
                result = endpoint.run_ep(params or {})
                if isinstance(result, (Generator, Iterator)):
                    # No chunk counting here: nothing consumed the total, and
                    # wrapping the stream only to count added a generator layer
                    # between the provider and the wire for no benefit.
                    response = Response(
                        stream_with_context(result),
                        # mimetype="application/x-ndjson",
                        mimetype="text/event-stream",
                        headers={
                            "Transfer-Encoding": "chunked",
                            "X-Accel-Buffering": "no",
                            "Connection": "close",
                            "Cache-Control": "no-cache, no-store, must-revalidate",
                            "Pragma": "no-cache",
                            "Expires": "0",
                            "Vary": "Accept-Encoding",
                        },
                    )
                    response.implicit_sequence_conversion = False
                    response.direct_passthrough = True
                    return response
                if isinstance(result, str):
                    return result, 200

                # Handling the tuple (body, status_code) returned by
                # ``EndpointI.return_response_not_ok``
                if isinstance(result, tuple) and len(result) == 2:
                    body, status_code = result
                    if isinstance(status_code, int):
                        return jsonify(body or {}), status_code

                return jsonify(result or {}), 200
            except NoProviderAvailable as npa:
                # Every provider of the requested model *and* of its whole
                # ``fallback_model`` chain was tried or is unavailable.  That is
                # the fleet being full/broken, not the caller's request being
                # wrong, so it must not be reported as a 400 — the client should
                # retry (elsewhere), which is what 503 asks for.
                self._logger.error(str(npa))
                return (
                    jsonify(
                        {
                            "error": {
                                "message": sanitize_error_message(str(npa)),
                                "type": "service_unavailable",
                                "param": None,
                                "code": 503,
                            },
                            "status": False,
                        }
                    ),
                    503,
                )
            except ValueError as ve:
                # Input‑validation error (missing required argument, bad
                # payload, …) → HTTP 400.  The registrar is the *single
                # owner* of the exception→status‑code mapping: endpoints
                # raise :class:`ValueError` (or a subclass such as pydantic's
                # ``ValidationError``) for client‑side input problems and
                # let it propagate out of ``run_ep``.
                return (
                    jsonify(
                        {
                            "error": {
                                "message": sanitize_error_message(str(ve)),
                                "type": "invalid_request_error",
                                "param": None,
                                "code": 400,
                            },
                            "status": False,
                        }
                    ),
                    400,
                )
            except Exception:
                self._logger.exception(
                    "Unhandled exception in endpoint: %s",
                    endpoint.__class__.__name__,
                )
                return (
                    jsonify(
                        {
                            "error": "internal_error",
                            "details": "An internal error occurred",
                        }
                    ),
                    500,
                )

        return handler

    @staticmethod
    def _extract_params(method: str) -> Dict[str, Any]:
        """
        Pull request data from Flask's ``request`` object.

        * **GET** – use ``request.args`` (query string).
        * **DELETE** – use ``request.args``: the methods that carry no body
          in practice (``DELETE /api/usage``) are addressed by their query
          string, the same way their ``GET`` sibling is.
        * **POST** – prefer JSON payload, fall back to ``request.form``.
        """
        method = method.upper()
        if method in ("GET", "DELETE"):
            return dict(request.args)
        if request.is_json:
            return request.get_json(silent=True) or {}
        return dict(request.form)

    def __enter__(self) -> "FlaskEndpointRegistrar":
        """
        Enter the runtime context and return the registrar instance.
        This makes ``FlaskEndpointRegistrar`` usable with the ``with`` statement.
        """
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        """
        Exit the runtime context.

        No special cleanup is required for the registrar, so we simply return
        ``False`` to propagate any exception that occurred inside the `with`
        block.
        """
        return False
