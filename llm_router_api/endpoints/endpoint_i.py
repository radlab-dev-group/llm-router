"""
Endpoint abstraction layer for the LLM‑proxy REST service.

This module defines two abstract base classes that represent a
*single* HTTP endpoint.  Concrete implementations inherit from one of
these classes (selected by the ``SERVICE_AS_PROXY`` flag) and provide
the actual request handling logic.

The classes expose a small public API:

* ``name`` – the URL path of the endpoint.
* ``method`` – the HTTP verb (GET or POST) the endpoint expects.
* ``run_ep`` – the entry point called by the Flask registrar.
* ``prepare_payload`` – conversion of raw request parameters into the
  payload that will be sent to the downstream model or external API.

When ``SERVICE_AS_PROXY`` is ``True`,` the endpoint also contains helper
methods for performing outbound HTTP requests to an external service.
"""

# This module hosts both endpoint base classes plus the shared request
# flow (payload preparation, provider routing, streaming, auth), so it is
# deliberately kept in one place.
# pylint: disable=too-many-lines

import abc
import time
import json
import logging
import datetime

from copy import deepcopy
from flask import current_app
from requests import Response
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union, cast

from rdl_ml_utils.utils.logger import prepare_logger
from rdl_ml_utils.handlers.prompt_handler import PromptHandler

from llm_router_plugins.utils.pipeline import UtilsPipeline
from llm_router_plugins.maskers.pipeline import MaskerPipeline
from llm_router_plugins.guardrails.pipeline import GuardrailPipeline

from llm_router_lib.core.constants import DEFAULT_EP_LANGUAGE
from llm_router_lib.data_models.constants import (
    MODEL_NAME_PARAMS,
    LANGUAGE_PARAM,
    CLEAR_PREDEFINED_PARAMS,
    MCP_TOOL_MAPPING_PAYLOAD_KEY,
)

from llm_router_api.base.constants_base import ALL_PROVIDERS

from llm_router_api.core.errors import NoProviderAvailable, sanitize_error_message
from llm_router_api.core import request_context

from llm_router_api.base.constants import (
    USE_PROMETHEUS,
    REST_API_LOG_LEVEL,
    EXTERNAL_API_TIMEOUT,
    FORCE_MASKING,
    MASKING_WITH_AUDIT,
    MASKING_STRATEGY_PIPELINE,
    FORCE_GUARDRAIL_REQUEST,
    GUARDRAIL_WITH_AUDIT_REQUEST,
    GUARDRAIL_STRATEGY_PIPELINE_REQUEST,
    FORCE_GUARDRAIL_RESPONSE,
    GUARDRAIL_STRATEGY_PIPELINE_RESPONSE,
    GUARDRAIL_WITH_AUDIT_RESPONSE,
    UTILS_PLUGINS_PIPELINE,
    VERBOSE_MODE,
)

from llm_router_api.core.auditor.auditor import AnyRequestAuditor
from llm_router_api.core.model_handler import ModelHandler, ApiModel

from llm_router_api.core.api_types.vllm import VLLMConverters
from llm_router_api.core.api_types.anthropic import AnthropicConverters
from llm_router_api.core.api_types.openai import OPENAI_ACCEPTABLE_PARAMS
from llm_router_api.core.api_types.dispatcher import ApiTypesDispatcher, API_TYPES

from llm_router_api.endpoints.httprequest import HttpRequestExecutor
from llm_router_api.endpoints import http_dispatch, message_normalizer

if USE_PROMETHEUS:
    try:
        from llm_router_api.core.router_metrics import (
            RouterMetrics as _RouterMetrics,
        )
    except ImportError:
        _RouterMetrics = None  # type: ignore


#: What ``run_ep`` may hand back to Flask: a JSON payload, a streaming
#: iterator, an error ``(body, status_code)`` tuple or ``None``.  The
#: dispatch helpers return ``Any`` — the casts in ``run_ep`` assert the
#: declared shape, once per exit path.
RunEpResult = Optional[Union[Dict[str, Any], Iterable[Union[str, bytes]]]]


class SecureEndpointI(abc.ABC):
    """
    Base class that equips an endpoint with security‑related utilities.

    The class centralises common functionality required by all concrete
    endpoints, namely:

    * **Guardrail pipelines** – enforce content‑safety and policy checks on
      incoming requests and outgoing responses.
    * **Masking pipelines** – optionally anonymize or redact sensitive data
      in the payload before it is forwarded to a downstream model.
    * **Auditing helpers** – create start/end audit records when the relevant
      ``*_WITH_AUDIT`` flags are enabled.
    * **Metrics integration** – increment counters for guardrail or masking
      incidents when Prometheus metrics are active.

    Sub‑classes (e.g.: class:`EndpointI` or: class:`EndpointWithHttpRequestI`)
    inherit these capabilities and can focus on business‑logic handling.
    """

    EP_DONT_NEED_GUARDRAIL_AND_MASKING = False

    def __init__(self, ep_name: str, method: str, logger: logging.Logger):
        """
        Initialise the security scaffolding for a single HTTP endpoint.

        Parameters
        ----------
        ep_name : str
            The raw endpoint name (URL fragment) used by Flask to register the
            route.  It is stored as ``self._ep_name`` and later exposed via the
            ``name`` property.
        method : str
            HTTP verb expected by the endpoint – typically ``"GET"`` or
            ``"POST"``.  The value is stored as ``self._ep_method`` and
            accessed through the ``method`` property.
        logger : logging.Logger
            A configured logger that will be used throughout the class for
            debugging, info, warning, and error messages.

        The constructor also:

        * Sets up an optional Prometheus ``MetricsHandler`` when
          ``USE_PROMETHEUS`` is ``True``.
        * Lazily creates masker and guardrail pipelines according to the
          global configuration flags (e.g. ``FORCE_MASKING``,
          ``FORCE_GUARDRAIL_REQUEST``).
        * Instantiates audit‑log helpers when the corresponding ``*_WITH_AUDIT``
          switches are active.

        No return value; the instance is ready for use after construction.
        """
        self.logger = logger
        self._ep_name = ep_name
        self._ep_method = method
        if USE_PROMETHEUS:
            # Imported here rather than at module level: the guard keeps the
            # prometheus_client first-import behind the PROMETHEUS_MULTIPROC_DIR
            # setup, and a local binding keeps the name out of the module's
            # conditional-assignment path.
            from llm_router_api.core.metrics_handler import MetricsHandler

            self._metrics: Any = MetricsHandler()
        else:
            self._metrics = None
        self._verbose_mode = VERBOSE_MODE

        # --------------------------------------------------------------------------
        # ----------- MASKER SECTION
        # Masker pipeline definition
        self._masker_pipeline = None
        if FORCE_MASKING:
            self._prepare_masker_pipeline(plugins=MASKING_STRATEGY_PIPELINE)
        self._mask_auditor = None
        if MASKING_WITH_AUDIT:
            self._mask_auditor = AnyRequestAuditor(logger=self.logger)

        # --------------------------------------------------------------------------
        # ----------- GUARDRAILS SECTION
        # Guardrails (request) pipeline definition
        self._guardrails_pipeline_request = None
        if FORCE_GUARDRAIL_REQUEST:
            self._prepare_guardrails_pipeline(
                plugins=GUARDRAIL_STRATEGY_PIPELINE_REQUEST, for_response_mode=False
            )
        self._guardrail_auditor_request = None
        if GUARDRAIL_WITH_AUDIT_REQUEST:
            self._guardrail_auditor_request = AnyRequestAuditor(logger=self.logger)
        # --------------------------------------------------------------------------
        # Guardrails (response) pipeline definition
        self._guardrails_pipeline_response = None
        if FORCE_GUARDRAIL_RESPONSE:
            self._prepare_guardrails_pipeline(
                plugins=GUARDRAIL_STRATEGY_PIPELINE_RESPONSE,
                for_response_mode=True,
            )
        self._guardrail_auditor_response = None
        if GUARDRAIL_WITH_AUDIT_RESPONSE:
            self._guardrail_auditor_response = AnyRequestAuditor(logger=self.logger)

    # ------------------------------------------------------------------
    # Public read‑only properties
    # ------------------------------------------------------------------
    @property
    def name(self) -> str:
        """
        Return the raw endpoint name as supplied to the constructor.

        The value is used by the Flask registrar to build the final route.
        """
        return self._ep_name

    @property
    def method(self) -> str:
        """
        Return the HTTP verb this endpoint expects (``"GET"`` or ``"POST"``).
        """
        return self._ep_method

    # ------------------------------------------------------------------
    def _prepare_masker_pipeline(self, plugins: List[str]) -> None:
        """
        Initialize the :class:`MaskerPipeline` used for payload anonymization.

        This helper lazily creates a ``MaskerPipeline`` instance the first time it
        is required. Subsequent calls are no‑ops, preventing duplicate
        pipeline construction and ensuring that the same pipeline (with the
        same configuration) is reused throughout the request lifecycle.

        Parameters
        ----------
        plugins : List[str]
            Ordered list of plugin identifiers that should be loaded into the
            pipeline. The plugins define the masking strategies (e.g., redaction,
            hashing, tokenization) applied to the payload.

        Returns
        -------
        None
            The method mutates ``self._masker_pipeline`` as a side effect.
        """
        if self._masker_pipeline:
            return

        self._masker_pipeline = MaskerPipeline(
            plugin_names=plugins, logger=self.logger
        )
        self.logger.debug(
            f"llm-router pipeline which will be used to masking: {plugins}"
        )

    def _prepare_guardrails_pipeline(
        self, plugins: List[str], for_response_mode: bool
    ) -> None:
        """
        Initialize a :class:`GuardrailPipeline` for request or response validation.

        Guardrails enforce policy checks (e.g., profanity filtering, content
        safety, limiting) before a request is forwarded to a downstream
        model or before a response is sent back to the client.  The pipeline is
        created lazily; if it already exists, the method returns immediately.

        Parameters
        ----------
        plugins : List[str]
            List of plugin names that implement individual guardrail checks.
        for_response_mode : bool
            ``True`` creates/uses the response‑side guardrail pipeline,
            ``False`` creates/uses the request‑side pipeline.

        Returns
        -------
        None
            The method mutates ``self._guardrails_pipeline_request`` or
            ``self._guardrails_pipeline_response`` as a side effect.
        """
        if for_response_mode and self._guardrails_pipeline_response:
            return
        elif not for_response_mode and self._guardrails_pipeline_request:
            return

        resp_str = "request"
        if for_response_mode:
            resp_str = "response"
            self._guardrails_pipeline_response = GuardrailPipeline(
                plugin_names=plugins, logger=self.logger
            )
        else:
            self._guardrails_pipeline_request = GuardrailPipeline(
                plugin_names=plugins, logger=self.logger
            )

        self.logger.debug(
            f"llm-router pipeline which will be used "
            f"to {resp_str} guardrails: {plugins}"
        )

    def _begin_audit_log_if_needed(
        self, payload: Any, prepare_audit_log: bool, audit_type: str
    ) -> Optional[Dict[str, Any]]:
        """
        Create an audit log entry for the start of a guarded or masked operation.

        The method is invoked only when the corresponding ``*_WITH_AUDIT``
        flag is enabled.  It records the endpoint name, the type of audit
        (e.g. ``"guardrail_request"``, ``"masking"``), a timestamp, and a deep
        copy of the initial payload.  The returned dictionary is later passed
        to :meth:`_end_audit_log_if_needed` to finalize the entry.

        Parameters
        ----------
        payload : Any
            The original request payload that will be audited.
        prepare_audit_log : bool
            Flag indicating whether auditing is enabled for this operation.
        audit_type : str
            Identifier describing the audit purpose (e.g. ``"masking"``).

        Returns
        -------
        Optional[dict]
            A dictionary representing the beginning of the audit log, or
            ``None`` if ``prepare_audit_log`` is ``False``.
        """

        audit_log = None
        if prepare_audit_log:
            audit_log = {
                "endpoint": self.name,
                "audit_type": audit_type,
                "begin": {
                    "timestamp": datetime.datetime.now().timestamp(),
                    "payload": deepcopy(payload),
                },
            }
        return audit_log

    @staticmethod
    def _end_audit_log_if_needed(
        payload: Any,
        mappings: Dict[str, Any],
        audit_log: Optional[Dict[str, Any]],
        auditor: Optional[AnyRequestAuditor],
        force_end: bool,
    ) -> None:
        """
        Finalize an audit log entry and persist it via the provided auditor.

        If an audit log was created by :meth:`_begin_audit_log_if_needed`,
        this method records the ending timestamp and the final payload.
        It then delegates storage to ``auditor.add_log``.  When no audit log
        exists, the call is no‑op unless ``force_end`` is ``True``, in which
        case an exception is raised to indicate a programming error.

        Parameters
        ----------
        payload : Any
            The payload at the end of the operation (may differ from the start).
        audit_log : Optional[dict]
            The dictionary returned by ``_begin_audit_log_if_needed``.
        auditor : AnyRequestAuditor
            Auditor instance responsible for persisting the audit record.
        force_end : bool
            If ``True`` and ``audit_log`` is ``None``, raise an exception.

        Returns
        -------
        None
        """
        if not auditor:
            return

        if not audit_log:
            if force_end:
                raise RuntimeError("Cannot end audit! Audit log is not set!")
            return

        if force_end or audit_log["begin"]["payload"] != payload:
            audit_log["end"] = {
                "timestamp": datetime.datetime.now().timestamp(),
                "payload": deepcopy(payload),
                "mappings": deepcopy(mappings),
            }
            auditor.add_log(audit_log)

    def _is_request_guardrail_safe(self, payload: Dict[str, Any]) -> bool:
        """
        Evaluate the request payload against configured guardrail plugins.

        The method short‑circuits when guardrails are globally disabled or when
        no guardrail pipeline has been instantiated.  Otherwise, it runs the
        request‑side ``GuardrailPipeline`` and, if a violation is detected,
        records an audit entry (when enabled) and updates metrics.

        Parameters
        ----------
        payload : Dict
            Normalised request payload to be checked.

        Returns
        -------
        bool
            ``True`` if the payload passes all guardrail checks, ``False`` otherwise.
        """
        if (
            self.EP_DONT_NEED_GUARDRAIL_AND_MASKING
            or not self._guardrails_pipeline_request
            # or not self._guardrail_auditor_request
        ):
            return True

        audit_log = self._begin_audit_log_if_needed(
            payload=payload,
            prepare_audit_log=GUARDRAIL_WITH_AUDIT_REQUEST,
            audit_type="guardrail_request",
        )

        is_safe, message = self._guardrails_pipeline_request.apply(payload=payload)

        if not is_safe and audit_log:
            self._end_audit_log_if_needed(
                payload=message,
                mappings={},
                audit_log=audit_log,
                auditor=self._guardrail_auditor_request,
                force_end=True,
            )

        if not is_safe and self._metrics:
            self._metrics.inc_guardrail_incident()

        return is_safe

    def _do_masking_if_needed(
        self, payload: Optional[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Apply masking to the payload when required by configuration or request.

        Masking is performed if ``FORCE_MASKING`` is enabled globally or if the
        incoming payload contains the ``"anonymize": True`` flag.  The method
        creates an audit log (when ``MASKING_WITH_AUDIT`` is ``True``), runs the
        masker pipeline, updates metrics on changes, and finalizes the audit
        entry.

        Parameters
        ----------
        payload : Dict[str, Any]
            The request payload that may need to be anonymized.

        Returns
        -------
        Dict[str, Any]
            The (potentially) masked payload.  If masking is not required,
            the original payload is returned unchanged.
        """
        if payload is None:
            return {}, {}
        if (
            self.EP_DONT_NEED_GUARDRAIL_AND_MASKING
            or not payload
            or not isinstance(payload, dict)
        ):
            return payload, {}

        do_masking = FORCE_MASKING or bool(payload.get("anonymize", False))
        if not do_masking:
            return payload, {}

        audit_log = self._begin_audit_log_if_needed(
            payload=payload,
            prepare_audit_log=MASKING_WITH_AUDIT,
            audit_type="masking",
        )
        masked_payload, mappings = self._mask_whole_payload(
            payload=payload,
            algorithms=MASKING_STRATEGY_PIPELINE,
        )

        if masked_payload != payload and self._metrics:
            self._metrics.inc_masker_incident()

        payload = masked_payload

        if self._mask_auditor:
            self._end_audit_log_if_needed(
                payload=payload,
                mappings=mappings,
                audit_log=audit_log,
                auditor=self._mask_auditor,
                force_end=False,
            )

        return payload, mappings

    def _mask_whole_payload(
        self,
        payload: Any,
        algorithms: Optional[List[str]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Apply the :class:`MaskerPipeline` to the supplied payload.

        The method lazily creates a MaskerPipeline

        Parameters
        ----------
        payload : Union[Dict, str, List, Any]
            The data to be masked.

        Returns
        -------
        Dict[Any, Any]
            The masked representation of *payload*.
        """
        self._prepare_masker_pipeline(plugins=algorithms or [])
        assert self._masker_pipeline is not None
        _p, _m = self._masker_pipeline.apply(payload=payload)
        return _p, _m


# ----------------------------------------------------------------------
# Public abstract base class – used when the service runs *not* as a proxy.
# ----------------------------------------------------------------------
class EndpointI(SecureEndpointI, abc.ABC):
    """
    Abstract representation of a single REST endpoint.

    The class supplies a rich set of utilities for validation, logging,
    and standardized response formatting.

    Attributes
    ----------
    _ep_name: str
        Relative URL path of the endpoint (e.g. ``"chat/completions"``).
    _ep_method: str
        HTTP method this endpoint expects – ``"GET"`` or ``"POST"``.
    logger: logging.Logger
        Module‑level logger configured with the supplied log file and level.
    _model_handler: Optional[ModelHandler]
        Optional handler used to resolve model names to concrete
        :class:`~llm_router_api.core.model_handler.ApiModel` objects.
    _prompt_handler: Optional[PromptHandler]
        Optional handler used to retrieve prompt templates.
    _dont_add_api_prefix: bool
        When ``True`` the endpoint URL is registered without the global
        API prefix (``/api/v1`` by default).
    _ep_types_str: List[str]
        List of API types.
    _api_type_dispatcher: ApiTypesDispatcher
        Helper used to map a model's API type to concrete endpoint URLs.
    """

    METHODS = ["GET", "POST"]
    """
    Supported HTTP methods for any endpoint.
    """

    REQUIRED_ARGS: Optional[List[str]] = []
    """
    Names of parameters that **must** be supplied by the client.
    """

    OPTIONAL_ARGS: Optional[List[str]] = []
    """
    Names of parameters that are accepted but not required.
    """

    SYSTEM_PROMPT_NAME: Optional[Dict[str, Any]] = {"pl": None, "en": None}
    """
    Mapping of language codes to system‑prompt identifiers.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(
        self,
        ep_name: str,
        api_types: List[str],
        method: str = "POST",
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        logger_file_name: Optional[str] = None,
        model_handler: Optional[ModelHandler] = None,
        prompt_handler: Optional[PromptHandler] = None,
        dont_add_api_prefix: bool = False,
        direct_return: bool = False,
        call_for_each_user_msg: bool = False,
    ):
        """
        Initialise an endpoint definition.

        Parameters
        ----------
        ep_name :
            URL fragment that identifies this endpoint (e.g. ``"chat"``).
        method :
            HTTP verb the endpoint will respond to; defaults to ``"POST"``.
            Must be one of :attr:`METHODS`.
        logger_level :
            Logging level name (``"INFO"``, ``"DEBUG"``, …).  If omitted,
            the library default is used.
        logger_file_name :
            Path to a file where log records will be written.  When
            ``None`` the default ``llm-router.log`` is used.
        model_handler :
            Optional :class:`~llm_router_api.core.model_handler.ModelHandler`
            instance used to resolve model identifiers supplied by the
            client.
        prompt_handler :
            Optional :class:`~rdl_ml_utils.handlers.prompt_handler.PromptHandler`
            used to fetch or render system prompts.
        dont_add_api_prefix :
            If ``True`` the endpoint URL will be registered without the
            global ``DEFAULT_API_PREFIX`` prefix.
        direct_return:
            If ``True`` the payload is returned

        Raises
        ------
        RuntimeError
            If the endpoint does not declare any supported API types or
            if the declared types are not present in the global
            ``API_TYPES`` constant.
        ValueError
            If ``method`` is not listed in :attr:`METHODS`.
        """
        super().__init__(
            ep_name=ep_name,
            method=method,
            logger=prepare_logger(
                logger_name=__name__,
                logger_file_name=logger_file_name or "llm-router.log",
                log_level=logger_level,
                use_default_config=True,
            ),
        )

        # --------------------------------------------------------------------------
        # Add utils pipeline if needed
        self._utils_pipeline = None
        if UTILS_PLUGINS_PIPELINE:
            self._prepare_utils_pipeline(plugins=UTILS_PLUGINS_PIPELINE)

        # --------------------------------------------------------------------------
        self._model_handler = model_handler

        self.direct_return = direct_return
        self._prompt_handler = prompt_handler
        self._dont_add_api_prefix = dont_add_api_prefix

        self._call_for_each_user_msg = call_for_each_user_msg

        self._ep_types_str = api_types
        if self._ep_types_str is None or not self._ep_types_str:
            raise RuntimeError("Endpoint api type is required!")

        if not set(self._ep_types_str).intersection(set(API_TYPES)):
            raise RuntimeError(f"Supported api types are [{', '.join(API_TYPES)}]!")

        self._api_type_dispatcher = ApiTypesDispatcher()
        self._check_method_is_allowed(method=method)

        # Hook function to prepare response
        self._prepare_response_function: Optional[Callable[..., Any]] = None

        # NOTE: no request start timestamp is kept on ``self`` — this object is
        # a singleton shared by every concurrent request, so such an attribute
        # would be read as whichever request wrote it last.  The per-request
        # clock lives in :mod:`llm_router_api.core.request_context`.

    # ------------------------------------------------------------------
    # Public read‑only properties
    # ------------------------------------------------------------------
    @property
    def add_api_prefix(self) -> bool:
        """
        Indicate whether the global API prefix (``DEFAULT_API_PREFIX``) should
        be prepended to the endpoint's URL when it is registered.

        ``True`` means *do not* add the prefix (i.e., the endpoint opts out).
        """
        return not self._dont_add_api_prefix

    @property
    def prepare_response_function(self) -> Optional[Callable[..., Any]]:
        """
        Getter method for retrieving the function responsible for preparing responses.

        It provides access to the internal functionality that processes and returns
        structured response data.

        Returns
        -------
        Callable
            A function that encapsulates the logic for preparing and formatting
            response outputs.
        """
        return self._prepare_response_function

    @property
    def model_handler(self) -> Optional[ModelHandler]:
        """
        Return the :class:`ModelHandler` instance associated with this endpoint.

        The handler is responsible for resolving model identifiers supplied by
        the client into concrete :class:`ApiModel` objects.  It may be ``None``
        when the endpoint does not interact with a model (e.g., a health check
        endpoint).
        """
        return self._model_handler

    @property
    def call_for_each_user_msg(self) -> bool:
        """
        Indicates whether a specific action should be executed for each user message.

        This property provides a way to access the internal flag that determines
        if certain actions or checks should be performed for every user input message
        within the application.

        Returns
        -------
        bool
            True if the action is set to execute for each user message,
            False otherwise.
        """
        return self._call_for_each_user_msg

    # ------------------------------------------------------------------
    # Core workflow
    # ------------------------------------------------------------------
    def run_ep(
        self, params: Optional[Dict[str, Any]]
    ) -> Optional[Union[Dict[str, Any], Iterable[Union[str, bytes]]]]:
        """
        Execute the endpoint for a given request payload.

        Sub‑classes override this method to implement the complete request
        lifecycle (parameter validation, model resolution, prompt handling,
        external API dispatch, …).  The base implementation raises
        :class:`NotImplementedError` because the default behaviour
        depends on whether the service runs as a proxy or a local model.

        Parameters
        ----------
        params :
            Dictionary of request parameters extracted by the Flask
            registrar.  Maybe ``None`` for endpoints that do not expect
            any input.

        Returns
        -------
        Optional[Union[Dict, Iterable[bytes]]]
            The concrete result that will be JSON‑encoded (or streamed) back
            to the client.

        Raises
        ------
        NotImplementedError
            Always rise in the base class – concrete subclasses must
            provide an implementation.
        """
        raise NotImplementedError(
            "Method `run_ep` is not implemented for local models!"
        )

    @abc.abstractmethod
    def prepare_payload(
        self, params: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """
        Convert raw request parameters into the payload that will be sent to the
        downstream model or external service.

        Sub‑classes implement the business logic that interprets the incoming
        parameters, validates them (or delegates to :meth:`_check_required_params`),
        resolves the model to be used and returns a dictionary that represents
        the endpoint's response body.

        Parameters
        ----------
        params :
            Dictionary of parameters extracted from the HTTP request.
            May be ``None`` when the endpoint does not require input.

        Returns
        -------
        Optional[dict]
            Normalised payload that will be forwarded to the downstream
            service, or ``None`` if the endpoint produces no output.

        Raises
        ------
        Exception
            Any exception raised will be caught by the Flask registrar and
            transformed into an appropriate HTTP error response.
        """
        raise NotImplementedError()

    # ------------------------------------------------------------------
    # Helper utilities for standardised JSON responses
    # ------------------------------------------------------------------
    @staticmethod
    def return_response_ok(body: Any) -> Dict[str, Any]:
        """
        Build a successful response payload.

        The wrapper follows the convention used throughout the project:
        ``{"status": True, "body": <user‑data>}``.

        Parameters
        ----------
        body :
            Arbitrary data that will be placed under the ``"body"`` key.

        Returns
        -------
        Dict
            Mapping ready for JSON serialisation.
        """
        return {"status": True, "body": body}

    def return_response_not_ok(
        self, body: Any, status_code: Optional[int] = None
    ) -> Any:
        """
        Build an error response payload with an appropriate HTTP status code.

        Parameters
        ----------
        body : Optional[Any]
            The error information that may be an exception instance, a string,
            a dictionary, or ``None``. The function attempts to extract an HTTP
            status code from known exception attributes and falls back to heuristics.
        status_code : Optional[int], default ``None``
            Explicit status code, used verbatim. Needed when the condition is
            known from context rather than from the payload — e.g. a provider
            selection timeout, which carries no status of its own and would
            otherwise be reported as a bare 500.

        Returns
        -------
        Tuple[dict, int]
            A tuple where the first element is a JSON‑serializable dictionary
            representing the error payload and the second element is the HTTP
            status code. Flask interprets this as ``(Response, Status)``.
        """
        # Attempt to extract a status code from an exception object (if body is one)
        if status_code is None:
            status_code = 500
        if hasattr(body, "response") and hasattr(body.response, "status_code"):
            # e.g., for ``requests.exceptions.HTTPError``
            status_code = body.response.status_code
        elif hasattr(body, "status_code") and isinstance(body.status_code, int):
            # e.g., for OpenAI ``APIError`` exceptions
            status_code = body.status_code
        elif str(body).lower().find("not found") != -1:
            # Heuristic for plain text (if the body is a string)
            status_code = 404

        error_message = (
            sanitize_error_message(str(body)) if body else "Error while processing"
        )
        is_provider = any(t in self._ep_types_str for t in ALL_PROVIDERS)
        error_body = {
            "error": {
                "message": error_message,
                "type": "api_error" if is_provider else "builtin_error",
                "param": None,
                "code": status_code,
            },
            "status": False,
        }
        return error_body, status_code

    # ------------------------------------------------------------------
    # Model‑related helpers (used by proxy endpoints)
    # ------------------------------------------------------------------
    def get_model_provider(
        self,
        params: Dict[str, Any],
        options: Optional[Dict[str, Any]] = None,
        fake: bool = False,
    ) -> ApiModel:
        """
        Resolve the model identifier from *params* and store the matching
        :class:`ApiModel` instance.

        The method looks for any of the keys listed in
        :data:`MODEL_NAME_PARAMS` (e.g. ``"model"``, ``"engine"``, …).  If a
        matching model cannot be found, a :class:`ValueError` is raised.

        Parameters
        ----------
        params :
            Request payload from which the model name is extracted.

        options: Default: ``None``
            Options to use into the strategy

        fake: Default: ``False``
            If ``True``, a fake model will be returned, LB strategy does not matter

        Raises
        ------
        ValueError
            If the payload does not contain a recognized model key or the
            model name cannot be resolved via ``self._model_handler``.
        """
        # if self.REQUIRED_ARGS is None or not len(self.REQUIRED_ARGS):
        #     return
        model_name = self._model_name_from_params_or_model(params=params)
        if model_name is None:
            raise ValueError("model_name cannot be None!")

        if self._model_handler is None:
            raise RuntimeError("Model handler must be initialized!")

        api_model = self._model_handler.get_model_provider(
            model_name=model_name, options=options, fake=fake
        )
        if api_model is None:
            # An unknown model already failed loudly with ``KeyError`` inside the
            # handler, so ``None`` can only mean the whole ``fallback_model``
            # chain had no provider left — a capacity failure, not a bad request.
            raise NoProviderAvailable(
                model_name, detail="all providers already tried or unavailable"
            )
        return api_model

    def unset_model(
        self,
        api_model_provider: Optional[ApiModel],
        params: Dict[str, Any],
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Release a previously‑acquired model provider back to the pool.

        This method is a thin wrapper around :meth:`ModelHandler.put_model_provider`
        that ensures the model is correctly deregistered even if the request
        processing raised an exception.

        Parameters
        ----------
        api_model_provider : ApiModel
            The model provider that was previously obtained via
            :meth:`get_model_provider`.
        params : Dict[str, Any]
            The request payload that was used to obtain the model.  It is used to
            re‑derive the model name if necessary.
        options : Optional[Dict[str, Any]], default ``None``
            Additional options that were passed to the model handler when the
            model was fetched.  They are forwarded unchanged to the ``put`` call.
        """
        if not api_model_provider:
            return
        # A provider resolved with ``fake=True`` (a guardrail-blocked response)
        # was never locked, so there is nothing to release — and the redis
        # strategies release by field rather than by owner, so calling through
        # would clear a lock a concurrent request is holding.
        if getattr(api_model_provider, "fake", False):
            return
        model_name = self._model_name_from_params_or_model(
            params=params, api_model_provider=api_model_provider
        )

        if not model_name or not self._model_handler:
            return

        self._model_handler.put_model_provider(
            model_name=model_name,
            provider=api_model_provider.as_dict(),
            options=options,
        )

    # ------------------------------------------------------------------
    # Pipelines creation and handling
    # ------------------------------------------------------------------
    def _prepare_utils_pipeline(self, plugins: List[str]) -> None:
        """
        Prepare the util pipeline if it has not been initialized.

        The method verifies whether the internal utils pipeline has already
        been created. If it exists, the function returns immediately. Otherwise,
        it creates a new ``UtilsPipeline`` using the supplied plugin names and
        the instance logger and logs the configured plugins at debug level.

        :param plugins: List of plugin identifiers to be loaded into the utils
            pipeline.
        :return: ``None`` – the method modifies the instance state as a side effect.
        """
        if self._utils_pipeline:
            return

        try:
            self._utils_pipeline = UtilsPipeline(
                plugin_names=plugins, logger=self.logger
            )
        except Exception as e:
            raise e

        self.logger.debug(f"llm-router utils pipeline: {plugins}")

    def _run_utils_plugins(
        self, payload: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """
        Run the optional *utils* pipeline on the request payload.

        The ``UTILS_PLUGINS_PIPELINE`` setting can wire a series of
        plug‑ins that perform generic preprocessing (e.g. enrichment,
        validation, transformation).  If such a pipeline has been created
        by ``_prepare_utils_pipeline`` this method forwards the payload to
        it; otherwise the payload is returned untouched.

        Parameters
        ----------
        payload : Dict
            The normalized request payload produced by ``prepare_payload``
            and possibly altered by guard‑rail or masking steps.

        Returns
        -------
        Dict
            The payload after all util plugins have been applied, or the
            original payload when no util pipeline is configured.
        """
        if not self._utils_pipeline:
            return payload

        _cfg = None
        _handler = self.model_handler
        if _handler and _handler.api_model_config:
            _cfg = _handler.api_model_config.safe_active_models_config

        injected_model = False
        if (
            isinstance(payload, dict)
            and "model" not in payload
            and isinstance(payload.get("model_name"), str)
        ):
            payload["model"] = payload["model_name"]
            injected_model = True

        result = self._utils_pipeline.apply(payload, model_config=_cfg)
        if isinstance(result, dict):
            if "routing" in result and "model" in result:
                if "model_name" in result:
                    result["model_name"] = result["model"]
            elif injected_model:
                result.pop("model", None)
        return result

    # ------------------------------------------------------------------
    # Parameter validation and helper methods
    # ------------------------------------------------------------------
    @staticmethod
    def _get_choices_from_response(response: Any) -> Tuple[Any, List[Any], str]:
        j_response = response.json()
        choices = j_response.get("choices", [])
        if not choices:
            if "message" in j_response:
                choices = [j_response]

        assistant_response = ""
        if len(choices):
            assistant_response = choices[0].get("message", {}).get("content")

        return j_response, choices, assistant_response

    def _check_required_params(self, params: Optional[Dict[str, Any]]) -> None:
        """
        Verify that all keys listed in :attr:`REQUIRED_ARGS` are present.

        Parameters
        ----------
        params :
            Dictionary of request parameters to validate.  ``None`` is treated
            as an empty mapping.

        Raises
        ------
        ValueError
            If any required key is missing from *params*.
        """
        if params is None or self.REQUIRED_ARGS is None or not self.REQUIRED_ARGS:
            return

        missing = [arg for arg in self.REQUIRED_ARGS if arg not in params]
        if missing:
            raise ValueError(
                f"Missing required argument(s) {missing} "
                f"for endpoint {self._ep_name}"
            )

    def _check_method_is_allowed(self, method: str) -> None:
        """
        Ensure that *method* is one of the supported HTTP verbs.

        Parameters
        ----------
        method :
            HTTP method name to validate.

        Raises
        ------
        ValueError
            If *method* is not present in :attr:`METHODS`.
        """
        if method not in self.METHODS:
            _m_str = ", ".join(self.METHODS)
            raise ValueError(
                f"Unknown method {method}. Method must be one of {_m_str}"
            )

    @staticmethod
    def _model_name_from_params_or_model(
        params: Dict[str, Any], api_model_provider: Optional[ApiModel] = None
    ) -> Optional[str]:
        model_name = None
        if api_model_provider:
            return api_model_provider.name

        for m_name in MODEL_NAME_PARAMS:
            model_name = params.get(m_name)
            if model_name is not None:
                break

        if model_name is None:
            raise ValueError(
                f"Model name [{', '.join(MODEL_NAME_PARAMS)}] is required!"
            )
        return str(model_name)

    def _resolve_prompt_name(
        self,
        params: Dict[str, Any],
        map_prompt: Optional[Dict[str, str]],
        prompt_str_force: Optional[str] = None,
        prompt_str_postfix: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        prompt_str = None
        prompt_name: Optional[str] = None
        if self.SYSTEM_PROMPT_NAME is not None:
            lang_str = self.__get_language(params=params)
            prompt_name = self.SYSTEM_PROMPT_NAME[lang_str]

        if prompt_str_force and len(prompt_str_force):
            prompt_str = prompt_str_force
        elif prompt_name and self._prompt_handler:
            prompt_str = self._prompt_handler.get_prompt(prompt_name)

        if prompt_str and map_prompt:
            for _c, _t in map_prompt.items():
                prompt_str = prompt_str.replace(_c, _t)

        if prompt_str and prompt_str_postfix:
            prompt_str += "\n\n" + prompt_str_postfix

        if prompt_str:
            prompt_str = prompt_str.strip()
        return prompt_name, prompt_str

    @staticmethod
    def __get_language(params: Dict[str, Any]) -> str:
        """
        Extract the language code from a request payload.

        The function looks for the ``LANGUAGE_PARAM`` key and falls back to
        :data:`DEFAULT_EP_LANGUAGE` when the parameter is absent.

        Parameters
        ----------
        params :
            Request payload.

        Returns
        -------
        str
            Language identifier (e.g. ``"en"`` or ``"pl"``).
        """
        return str(params.get(LANGUAGE_PARAM) or DEFAULT_EP_LANGUAGE)


# ----------------------------------------------------------------------
# Proxy‑enabled endpoint – performs outbound HTTP calls.
# ----------------------------------------------------------------------

# Per‑request wall‑clock start lives in a shared, dependency‑free module so the
# HTTP dispatcher can read the same clock to bound failover (see
# :mod:`llm_router_api.core.request_context`).  The endpoint object is
# instantiated once at startup and shared by every concurrent request, so a
# start timestamp kept on ``self`` belongs to whichever request wrote it last —
# which is exactly why it is a ContextVar and not an attribute.
_request_start_time = request_context.request_start_time


class EndpointWithHttpRequestI(EndpointI, abc.ABC):
    """
    Abstract endpoint that forwards a request to an external LLM service.

    The class builds on :class:`EndpointI` by adding utilities for
    * validating required/optional parameters,
    * filtering out unknown keys,
    * constructing the final URL (optionally prefixed with the global API
      prefix), and
    * issuing the appropriate ``GET`` or ``POST`` request via the
      :mod:`requests` library.
    """

    class RetryResponse(http_dispatch.RetryPolicy):
        """
        Configuration for automatic retry handling when an outbound HTTP
        request fails with a transient error.

        Backward‑compatible alias of
        :class:`llm_router_api.endpoints.http_dispatch.RetryPolicy`, which is
        the canonical home of the retry constants.
        """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(
        self,
        ep_name: str,
        api_types: List[str],
        method: str = "POST",
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        logger_file_name: Optional[str] = None,
        prompt_handler: Optional[PromptHandler] = None,
        model_handler: Optional[ModelHandler] = None,
        dont_add_api_prefix: bool = False,
        direct_return: bool = False,
        timeout: int = EXTERNAL_API_TIMEOUT,
        call_for_each_user_msg: bool = False,
    ):
        """
        Initialize the HTTP‑request‑enabled endpoint.

        All arguments are forwarded to :class:`EndpointI`.  In addition,
        the constructor creates a few attributes used for dispatching chat
        and completion endpoints and stores the request timeout.

        Parameters
        ----------
        ep_name :
            URL fragment that identifies the endpoint.
        method :
            HTTP verb; defaults to ``"POST"``.
        logger_level :
            Desired logging level; falls back to the library default.
        logger_file_name :
            Path to a file where log records will be written.
        prompt_handler :
            Optional handler for system prompts.
        model_handler :
            Optional handler for model configuration.
        dont_add_api_prefix :
            When ``True`` the global API prefix is omitted for this
            endpoint.
        direct_return:
            When ``True`` the payload is returned
        timeout :
            Number of seconds after which outbound HTTP calls will be
            aborted.
        """
        super().__init__(
            ep_name=ep_name,
            api_types=api_types,
            method=method,
            logger_level=logger_level,
            logger_file_name=logger_file_name,
            model_handler=model_handler,
            prompt_handler=prompt_handler,
            dont_add_api_prefix=dont_add_api_prefix,
            direct_return=direct_return,
            call_for_each_user_msg=call_for_each_user_msg,
        )

        self._timeout = timeout
        self._http_executor = HttpRequestExecutor(self)

        # Outbound HTTP dispatch + retry orchestration (see http_dispatch.py)
        self._http_dispatch = http_dispatch.HttpDispatch(self)

    # ------------------------------------------------------------------
    # Router metrics helpers (no-op safe — silently skipped when disabled)
    # ------------------------------------------------------------------
    def _get_router_metrics(self) -> Optional[Any]:
        """
        Return the ``RouterMetrics`` instance from Flask extensions.

        Uses lazy caching so that repeated calls during a single request do not
        repeatedly hit Flask's application context.  Returns ``None`` gracefully
        when outside a request context or Prometheus is disabled.

        ``None`` is never cached: outside a request context the lookup fails for
        environmental reasons, and poisoning the cache would keep every later
        call blind even once a context exists.
        """
        cached = getattr(self, "_rm_cache", None)
        if cached is not None:
            return cached
        try:
            ext = getattr(current_app, "extensions", {})
            if isinstance(ext, dict):
                val = ext.get("router_metrics")
                if val is not None:
                    self._rm_cache = val
                    return val
        except RuntimeError:
            pass  # outside request context
        return None

    def _generation_time(self) -> float:
        """
        Seconds since this request started.

        Reads the per‑request ContextVar and falls back to an explicit
        ``self._start_time`` override, so callers that set the attribute
        directly (tests, programmatic use) keep working.  The request path
        itself never writes that attribute: this object is shared by every
        concurrent request, so the value would be whichever request wrote it
        last.  Returns ``0.0`` when neither is known, instead of raising
        ``TypeError`` on ``time.time() - None``.
        """
        start = _request_start_time.get()
        if start is None:
            start = getattr(self, "_start_time", None)
        if start is None:
            return 0.0
        return time.time() - start

    def _record_provider_latency(self, start_ns: float) -> Optional[float]:
        """
        Measure and record provider latency; returns elapsed seconds or ``None``.
        """
        rm = self._get_router_metrics()
        if rm is None:
            return None
        elapsed = time.time() - start_ns
        self.logger.debug("[metrics] provider_latency=%.4f s", elapsed)
        return elapsed

    @property
    def timeout(self) -> float:
        """
        Return the request timeout (in seconds) configured for outbound
        HTTP calls made by this endpoint.

        The value is used by the internal :class:`HttpRequestExecutor` when
        performing ``GET``/``POST`` requests to external LLM services.
        """
        return self._timeout

    @property
    def http_executor(self) -> HttpRequestExecutor:
        """
        Provides access to the HTTP executor responsible for executing HTTP requests.

        This property allows retrieval of the current HTTP executor instance used
        for managing and executing HTTP operations.

        Returns
        -------
        object
            HttpRequestExecutor instance.
        """
        return self._http_executor

    # ------------------------------------------------------------------
    # Core execution flow
    # ------------------------------------------------------------------
    def run_ep(
        self,
        params: Optional[Dict[str, Any]],
        reconnect_number: Optional[int] = 0,
        options: Optional[Dict[str, Any]] = None,
    ) -> Optional[Union[Dict[str, Any], Iterable[Union[str, bytes]]]]:
        """
        Execute the endpoint logic for a request.

        The method first normalizes the incoming parameters via
        :meth:`prepare_payload`.  When ``self.direct_return`` is set, the
        normalized payload is returned verbatim.  Otherwise, the method
        attempts to act as a *simple proxy*: if the endpoint's API type
        matches the model's API type, the request is forwarded to the
        downstream service (optionally as a streaming request).

        Parameters
        ----------
        params :
            Dictionary of request arguments extracted by the Flask registrar.

        reconnect_number: Defaults to ``0``.
            Number of times when the endpoint is trying to reconnect to the
            external host chosen by the provider.

        options: Defaults to ``None``.
            Additional options which may be passed f.e. to strategy

        Returns
        -------
        Optional[Union[Dict, Iterator[bytes]]]
            Either a normal JSON‑serializable dictionary, a streaming NDJSON
            iterator, or ``None`` when the endpoint does not produce a
            response.

        Raises
        ------
        Exception
            Propagates any unexpected error; the Flask registrar will
            translate it into a 500 response.
        """
        # ``params or {}`` rather than ``params.copy()``: a caller passing None
        # must not raise AttributeError before the try block can map it to a
        # response.
        orig_params = dict(params or {})
        api_model_provider = None
        clear_chosen_provider_finally = False
        # Set once the dispatcher owns the provider release.  Until then this
        # frame must release it itself — including when the failure happens
        # between resolving the provider and actually dispatching it.
        provider_dispatched = False
        use_streaming = bool((params or {}).get("stream", False))

        self.logger.debug(
            f"[{self._ep_method}] {self._ep_name} => {self._ep_types_str}"
        )

        if self._verbose_mode:
            self.logger.info(
                json.dumps(orig_params or {}, indent=2, ensure_ascii=False)
            )

        # Per request, not per (shared) instance — see ``_request_start_time``.
        # Only the first attempt starts the clock: a provider failover re-enters
        # this method, and both ``generation_time`` and the whole-request
        # deadline (``REQUEST_DEADLINE_SECONDS``) must span the full chain of
        # attempts, not just the last one.  The timestamp is never written to
        # ``self`` — this object is shared by every concurrent request, so such
        # an attribute would be read as another request's start time.
        if not reconnect_number:
            request_context.start_request()
        try:
            # 1. Prepare the payload (endpoint logic, then utils plugins)
            params = self._prepare_incoming_payload(params)
            if params is None:
                params = {}

            # 2. Secure section: guardrails, masking, cleanup
            if not self._is_request_guardrail_safe(payload=params):
                return cast(
                    RunEpResult,
                    self._guardrail_blocked_response(
                        payload=params, options=options, use_streaming=use_streaming
                    ),
                )
            params = self._secure_payload(params)

            # 3. Extract internal prompt overrides
            map_prompt, prompt_str_force, prompt_str_postfix = (
                self._extract_prompt_overrides(params)
            )

            if self.direct_return:
                return params

            # 4. Resolve the provider and prepare the payload for it
            api_model_provider = self._resolve_provider(
                params=params, options=options
            )
            clear_chosen_provider_finally = True

            params = self._prepare_params_for_provider(
                params=params, model_provider=api_model_provider
            )
            if not self._call_for_each_user_msg:
                # ``call_for_each_user_msg`` endpoints deliberately build one
                # consecutive ``user`` message per source text; the HTTP
                # executor dispatches each of them as its own
                # ``[system, user]`` call, so the role normalizer (which merges
                # consecutive same‑role messages) must not run on them.
                # Provider types that translate the message list themselves
                # (e.g. Vertex AI, whose turns must stay ``user``/``model``
                # alternating while keeping ``tool_call_id``) own the
                # normalisation as well.
                if not self._api_type_dispatcher.owns_message_normalization(
                    api_model_provider.api_type
                ):
                    params = self._ensure_alternating_roles(params=params)

            self.logger.debug(
                f"Request model {api_model_provider.name} "
                f"with config id: {api_model_provider.id} "
                f"[{api_model_provider.api_type}: {api_model_provider.api_host}]"
            )

            # When the endpoint does not declare required arguments, we treat
            # it as a proxy that forwards the request to the model's own
            # endpoint.
            simple_proxy = (
                not self.REQUIRED_ARGS
                and api_model_provider.api_type.lower() in self._ep_types_str
            )

            prompt_name, prompt_str = self._resolve_prompt_name(
                params=params or {},
                map_prompt=map_prompt,
                prompt_str_force=prompt_str_force,
                prompt_str_postfix=prompt_str_postfix,
            )

            # Prepare proper endpoint url – provider‑aware: types whose
            # backend path depends on the provider (e.g. Vertex AI resource
            # paths) receive the descriptor; ``stream`` selects the
            # streaming operation when the type has one.
            ep_url = self._api_type_dispatcher.get_proper_endpoint(
                api_type=api_model_provider.api_type,
                endpoint_url=self.name,
                provider=api_model_provider,
                stream=use_streaming,
            )

            # 5. Dispatch
            if simple_proxy and not use_streaming:
                # ``return_response_or_rerun`` releases the provider itself,
                # before deciding whether to fail over (the next attempt must be
                # able to acquire it again).  Hand the ownership over so this
                # frame's ``finally`` does not release it a second time and clear
                # a lock a concurrent request took in the meantime.
                clear_chosen_provider_finally = False
                provider_dispatched = True
                return cast(
                    RunEpResult,
                    self._return_response_or_rerun(
                        api_model_provider=api_model_provider,
                        ep_url=ep_url,
                        prompt_str=prompt_str or "",
                        orig_params=orig_params,
                        params=params or {},
                        options=options or {},
                        reconnect_number=reconnect_number or 0,
                    ),
                )

            if prompt_name is not None:
                self.logger.debug(f" -> prompt_name: {prompt_name}")
                self.logger.debug(f" -> prompt_str: {str(prompt_str)[:40]}...")

            if api_model_provider.api_type in ["openai"]:
                params = self._filter_params_to_acceptable(
                    api_type=api_model_provider.api_type, params=params or {}
                )

            if use_streaming:
                # Streaming releases the provider in the stream generator's own
                # ``finally`` (``StreamHandler._model_unsetter``), not here, so
                # that the release happens when the client stops consuming
                # rather than when this frame returns.
                if self._call_for_each_user_msg:
                    raise ValueError(
                        "Streaming is available only for single message"
                    )
                clear_chosen_provider_finally = False
                provider_dispatched = True
                return cast(
                    RunEpResult,
                    self._dispatch_streaming(
                        api_model_provider=api_model_provider,
                        ep_url=ep_url,
                        params=params or {},
                        options=options,
                        orig_params=orig_params,
                        reconnect_number=reconnect_number or 0,
                    ),
                )

            # Ownership of the provider release moves to the dispatcher, which
            # releases before deciding on a failover (see the note above).
            clear_chosen_provider_finally = False
            provider_dispatched = True
            return cast(
                RunEpResult,
                self._dispatch_non_streaming(
                    api_model_provider=api_model_provider,
                    ep_url=ep_url,
                    prompt_str=prompt_str or "",
                    orig_params=orig_params,
                    params=params or {},
                    options=options or {},
                    reconnect_number=reconnect_number or 0,
                ),
            )
        except ValueError:
            # Input‑validation failure (e.g. missing required argument):
            # propagate to the Flask registrar, which is the single owner of
            # the exception→HTTP‑code mapping and maps ``ValueError`` to a
            # 400 response carrying the exception message.  Release only if the
            # dispatcher has not taken ownership, otherwise the provider would
            # be released a second time.
            clear_chosen_provider_finally = not provider_dispatched
            raise
        except NoProviderAvailable:
            # A drained fallback chain is a capacity failure, not a client
            # error: let it reach the registrar, which answers 503. Swallowing
            # it here would turn it into the generic 500 below.
            clear_chosen_provider_finally = not provider_dispatched
            raise
        except TimeoutError as te:
            # Every provider of the chain was busy for longer than the strategy
            # timeout.  The request was never sent, so this is a gateway
            # timeout — reporting it as a bare 500 lost both the distinction and
            # the retryable nature of the condition.
            self.logger.error("Provider selection timed out: %s", te)
            clear_chosen_provider_finally = not provider_dispatched
            return cast(
                RunEpResult, self.return_response_not_ok(te, status_code=504)
            )
        except Exception as e:
            self.logger.exception(e)
            clear_chosen_provider_finally = not provider_dispatched
            return cast(RunEpResult, self.return_response_not_ok(e))
        finally:
            if clear_chosen_provider_finally and api_model_provider is not None:
                self.unset_model(
                    api_model_provider=api_model_provider,
                    params=params or {},
                    options=options,
                )

    # ------------------------------------------------------------------
    # run_ep sequence helpers (extracted for readability — no behavior change)
    # ------------------------------------------------------------------
    def _prepare_incoming_payload(
        self, params: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """
        Run the endpoint's own ``prepare_payload`` and then the utils plugins.
        """
        params = self.prepare_payload(params)
        params = self._run_utils_plugins(payload=params)
        return self._capture_mcp_tool_mapping(params)

    def _capture_mcp_tool_mapping(
        self, params: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """
        Lift the MCP tool mapping out of the payload into the request scope.

        The ``codex_mcp_compat`` utils plugin stashes the flat → (namespace,
        name) mapping under the internal ``_mcp_tool_mapping`` key when it
        flattens the namespaced MCP tools of a Responses API request.  The
        key is popped here — right after the utils pipeline, before
        guardrails, masking and dispatch — and kept in
        :mod:`~llm_router_api.core.request_context`, so the key never
        reaches the provider and the response side (the non-streaming
        restore and the stream filter) finds the mapping of *this* request
        rather than a global one: concurrent Codex sessions may use
        different tool sets.

        Setting is sticky — only a mapping that is present and non-empty is
        written, and :func:`~llm_router_api.core.request_context
        .start_request` clears the slot for every fresh request — so a
        provider failover that re-enters the pipeline with the original
        payload re-flattens it and re-writes the same mapping without the
        response side ever losing it.

        Parameters
        ----------
        params : Optional[Dict[str, Any]]
            The payload the utils pipeline returned.

        Returns
        -------
        Optional[Dict[str, Any]]
            The same payload, without the internal key.
        """
        if not isinstance(params, dict):
            return params

        mapping = params.pop(MCP_TOOL_MAPPING_PAYLOAD_KEY, None)

        if mapping:
            request_context.set_mcp_tool_mapping(mapping)

        return params

    def _restore_mcp_tool_identities(self, result: Any) -> Any:
        """
        Restore MCP tool identities in one non-streaming response body.

        The return leg of the compatibility layer: the backend echoed the
        flat function names it was given, and the mapping the request's
        flatten step stashed says which MCP identity each flat name came
        from.  The utils pipeline's ``restore_response`` hook does the
        renaming; a body without namespace tools — no mapping in the request
        scope — is returned untouched, and a hook that raises leaves the
        names the backend echoed rather than failing the request.

        Parameters
        ----------
        result : Any
            The parsed response body.

        Returns
        -------
        Any
            The restored body — or *result* itself when there was nothing
            to restore.
        """
        mapping = request_context.get_mcp_tool_mapping()

        if not mapping or not isinstance(result, dict):
            return result

        pipeline = self._utils_pipeline

        if pipeline is None:
            return result

        restore = getattr(pipeline, "restore_response", None)

        if not callable(restore):
            return result

        try:
            # The hook is contributed by the plugin, not declared on the
            # pipeline class, so pylint only ever infers the ``None`` default.
            # pylint: disable=not-callable
            return restore(response=result, mapping=mapping)
        except Exception as e:
            self.logger.warning(
                "MCP identity restore failed — the response is returned "
                "with the names the backend echoed: %s",
                e,
            )
            return result

    def _guardrail_blocked_response(
        self,
        payload: Dict[str, Any],
        options: Optional[Dict[str, Any]],
        use_streaming: bool,
    ) -> Any:
        """
        Build the response returned when the request is blocked by guardrails.
        """
        if use_streaming:
            api_model_provider = self.get_model_provider(
                params=payload, options=options, fake=True
            )
            stream_type = self._http_executor.stream_handler.resolve_stream_type(
                endpoint_ep_types=self._ep_types_str,
                api_model_provider=api_model_provider,
            )
            return self._http_executor.stream_response(
                ep_url="",
                params=payload,
                options=options,
                stream_type=stream_type,
                api_model_provider=api_model_provider,
                force_text="Content blocked by guardrail. "
                "Reason: Not safe content!",
            )
        return self.return_response_not_ok(
            body={"reason": "guardrail", "error": "Not safe content!"}
        )

    def _secure_payload(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Mask the whole payload (if needed) and strip internal‑only parameters.
        """
        params, mappings = self._do_masking_if_needed(payload=params)

        # ...and show existing mappings
        self.logger.debug(
            "Masking mappings: %s",
            json.dumps(mappings, indent=2, ensure_ascii=False),
        )

        params = self._clear_payload(payload=params)
        return params

    @staticmethod
    def _extract_prompt_overrides(
        params: Optional[Dict[str, Any]],
    ) -> Tuple[Any, Any, Any]:
        """
        Pop the internal prompt‑override keys (``map_prompt``,
        ``prompt_str_force``, ``prompt_str_postfix``) from *params* and return
        them as a 3‑tuple.
        """
        map_prompt = None
        prompt_str_force = None
        prompt_str_postfix = None
        if isinstance(params, dict):
            map_prompt = params.pop("map_prompt", {})
            prompt_str_force = params.pop("prompt_str_force", "")
            prompt_str_postfix = params.pop("prompt_str_postfix", "")
        return map_prompt, prompt_str_force, prompt_str_postfix

    def _resolve_provider(
        self, params: Dict[str, Any], options: Optional[Dict[str, Any]]
    ) -> ApiModel:
        """
        Resolve the model provider for *params* and record the
        ``provider_resolved`` pipeline stage in Prometheus.
        """
        api_model_provider = self.get_model_provider(params=params, options=options)
        if api_model_provider is None:
            raise ValueError(f"API model isn't found in params {params}")

        # ---- Prometheus: record provider & pipeline stage --------------------
        rm = self._get_router_metrics()
        if rm is not None and api_model_provider is not None:
            try:
                rm.record_pipeline_stage("provider_resolved", "success")
                rm.record_provider_call(
                    provider_type=api_model_provider.api_type,
                    model_name=api_model_provider.name,
                )
            except Exception:  # pylint: disable=broad-exception-caught
                # intentional: metrics must never break the response path.
                pass  # metrics must never break the request
        return api_model_provider

    def _record_response_format(
        self, fmt: str, api_model_provider: Optional[ApiModel]
    ) -> None:
        """
        Record the response format (``"streamed"``/``"non_streamed"``) in
        Prometheus.  Silently skipped when metrics are unavailable.
        """
        rm = self._get_router_metrics()
        if rm is not None and api_model_provider is not None:
            try:
                rm.record_response_format(
                    fmt=fmt,
                    model_name=api_model_provider.name,
                    provider_type=api_model_provider.api_type,
                )
            except Exception:  # pylint: disable=broad-exception-caught
                # intentional: metrics must never break the response path.
                pass

    def _dispatch_streaming(
        self,
        api_model_provider: ApiModel,
        ep_url: str,
        params: Dict[str, Any],
        options: Optional[Dict[str, Any]],
        orig_params: Optional[Dict[str, Any]] = None,
        reconnect_number: int = 0,
    ) -> Any:
        """
        Dispatch a streaming response (format metrics + executor).

        The dispatcher opens the stream and inspects its first chunk, so a
        provider that answers the stream request with an error status is
        swapped for another one (and only then for the ``fallback_model``)
        before anything reaches the client.
        """
        # ---- Prometheus: response format (streamed) -------------------
        self._record_response_format(
            fmt="streamed", api_model_provider=api_model_provider
        )

        stream_type = self._http_executor.stream_handler.resolve_stream_type(
            endpoint_ep_types=self._ep_types_str,
            api_model_provider=api_model_provider,
        )

        return self._http_dispatch.stream_or_rerun(
            api_model_provider=api_model_provider,
            ep_url=ep_url,
            params=params,
            options=options,
            stream_type=stream_type,
            orig_params=orig_params,
            reconnect_number=reconnect_number,
        )

    def _dispatch_non_streaming(
        self,
        api_model_provider: ApiModel,
        ep_url: str,
        prompt_str: str,
        orig_params: Dict[str, Any],
        params: Dict[str, Any],
        options: Dict[str, Any],
        reconnect_number: int,
    ) -> Any:
        """
        Dispatch a non‑streaming request, possibly with retries.
        """
        # ---- Prometheus: response format (non_streamed) ----------------
        self._record_response_format(
            fmt="non_streamed", api_model_provider=api_model_provider
        )

        return self._return_response_or_rerun(
            api_model_provider=api_model_provider,
            ep_url=ep_url,
            prompt_str=prompt_str,
            orig_params=orig_params,
            params=params,
            options=options,
            reconnect_number=reconnect_number,
        )

    def return_http_response(
        self,
        response: Any,
        api_model_provider: Optional[ApiModel] = None,
    ) -> Optional[Dict[str, Any] | Response]:
        """
        Normalize an HTTP response object into a Python dictionary.

        On success the body is parsed as JSON (or passed through
        ``prepare_response_function``).  When the body cannot be parsed as
        JSON, a ``{"raw_response": <text>}`` mapping is returned instead.

        Parameters
        ----------
        response:
            ``requests.Response`` object obtained from a ``GET`` or ``POST``
            call.
        api_model_provider:
            Optional provider metadata used in error messages (never leaked
            to the client in raw form — only the non-sensitive ``.id`` field
            is used).

        Returns
        -------
        Union[Dict, requests.Response]
            On success a JSON payload (or raw‑response wrapper).  On a
            non‑OK response the **raw** ``requests.Response`` object is
            returned so that the dispatch layer
            (:mod:`llm_router_api.endpoints.http_dispatch`) can inspect
            ``status_code``, retry on another provider, or translate the
            status into an error payload for the client.

        .. note::
            Raising here (the previous behaviour) would mask the provider
            status code from the retry logic in ``http_dispatch``.  Returning
            the response object instead keeps the streaming body intact and
            lets the dispatch layer own the 2xx vs non‑2xx decision.
        """
        if not response.ok:
            provider_id = api_model_provider.id if api_model_provider else "unknown"
            self.logger.warning(
                "Provider [%s] HTTP %d — response body: %s",
                provider_id,
                response.status_code,
                response.text,
            )
            # Do NOT raise: return the raw response (carrying ``status_code``)
            # so the dispatch layer can retry or surface the provider status.
            return cast(Optional[Dict[str, Any] | Response], response)
        try:
            if self._prepare_response_function is not None:
                result = self._prepare_response_function(response)
            else:
                result = response.json()
            return cast(
                Optional[Dict[str, Any] | Response],
                self._restore_mcp_tool_identities(result),
            )
        except json.JSONDecodeError:
            provider_id = api_model_provider.id if api_model_provider else "unknown"
            self.logger.error(
                "Provider [%s] response is not valid JSON — body: %s",
                provider_id,
                response.text,
            )
            return {"raw_response": response.text}

    # ==============================================================================
    # Private helpers
    @staticmethod
    def _clear_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Remove internal‑only keys from the payload before it is sent to the
        downstream model.

        Currently, the method strips the ``response_time`` key, which is used
        internally for logging and should not be forwarded.

        Parameters
        ----------
        payload : Dict[str, Any]
            The payload dictionary possibly containing internal keys.

        Returns
        -------
        Dict[str, Any]
            The payload with internal keys removed.
        """
        if type(payload) in [str, tuple] or not payload:
            return payload

        for k in CLEAR_PREDEFINED_PARAMS:
            payload.pop(k, None)

        # If stream param is not given, then set as False
        payload["stream"] = payload.get("stream", False)
        return payload

    @classmethod
    def _ensure_alternating_roles(
        cls, params: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """
        Normalise the ``messages`` payload into an alternating
        ``system`` → ``user`` → ``assistant`` sequence.

        The implementation lives in
        :mod:`llm_router_api.endpoints.message_normalizer`; this method is a
        thin delegate kept for backward compatibility.
        """
        return message_normalizer.ensure_alternating_roles(params)

    @staticmethod
    def _messages_need_fix(messages: List[Any]) -> bool:
        """
        Return ``True`` when *messages* need to be rebuilt.
        """
        return message_normalizer.messages_need_fix(messages)

    @classmethod
    def _build_alternating_messages(
        cls, messages: List[Any]
    ) -> List[Dict[str, Any]]:
        """
        Rebuild *messages* into a correctly ordered alternating list.
        """
        return message_normalizer.build_alternating_messages(messages)

    @staticmethod
    def _merge_message_contents(content_a: Any, content_b: Any) -> Any:
        """
        Join the contents of two messages into a single content value.
        """
        return message_normalizer.merge_message_contents(content_a, content_b)

    def _return_response_or_rerun(
        self,
        api_model_provider: ApiModel,
        ep_url: str,
        prompt_str: str,
        orig_params: Dict[str, Any],
        params: Dict[str, Any],
        options: Dict[str, Any],
        reconnect_number: int,
    ) -> Any:
        """
        Send the prepared request to the external service and optionally retry
        on transient failures.

        Thin delegate — the implementation lives in
        :mod:`llm_router_api.endpoints.http_dispatch`
        (:meth:`http_dispatch.HttpDispatch.return_response_or_rerun`) and is
        kept here for backward compatibility.
        """
        return self._http_dispatch.return_response_or_rerun(
            api_model_provider=api_model_provider,
            ep_url=ep_url,
            prompt_str=prompt_str,
            orig_params=orig_params,
            params=params,
            options=options,
            reconnect_number=reconnect_number,
        )

    @staticmethod
    def _filter_params_to_acceptable(
        api_type: str, params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Filter a request payload so that it contains only the parameters
        accepted by the downstream LLM provider.

        Each provider (e.g. OpenAI) defines a whitelist of keys that it
        understands.  Supplying unknown keys can lead to ``400 Bad Request``
        errors from the external service.  This helper builds a new
        dictionary containing **only** those keys that are part of the
        provider‑specific whitelist.

        Parameters
        ----------
        api_type: str
            Identifier of the target provider (currently ``"openai"`` is
            supported).  An unknown ``api_type`` raises an :class:`Exception`.

        params: Dict[str, Any]
            The original request payload supplied by the client.  It may
            contain arbitrary keys.

        Returns
        -------
        Dict[str, Any]
            A dictionary with the subset of ``params`` that is listed in
            :data:`OPENAI_ACCEPTABLE_PARAMS` when ``api_type`` is
            ``"openai"``.  Keys not in the whitelist are omitted.

        Raises
        ------
        Exception
            If ``api_type`` is not recognised.

        Notes
        -----
        The input ``params`` mapping is **not** mutated; a fresh dictionary
        ``_params`` is constructed and returned.  This makes the function
        safe to use in logging or audit trails where the original payload
        must remain unchanged.
        """
        _params = {}
        if api_type == "openai":
            for p in OPENAI_ACCEPTABLE_PARAMS:
                if p in params:
                    # Some clients (e.g. LiteLLM) send ``max_tokens: -1`` as
                    # "no limit"; providers such as Google reject non‑positive
                    # values with HTTP 400, so drop them instead of forwarding.
                    if (
                        p in ("max_tokens", "max_completion_tokens")
                        # and isinstance(params[p], (int, float))
                        # and not isinstance(params[p], bool)
                        and int(params[p]) < 1
                    ):
                        continue
                    _params[p] = params[p]
        else:
            raise ValueError(f"Unsupported API type: {api_type}")
        return _params

    @staticmethod
    def _prepare_params_for_provider(
        params: Optional[Dict[str, Any]], model_provider: ApiModel
    ) -> Optional[Dict[str, Any]]:
        """
        Adjust the payload according to the capabilities of the selected
        ``model_provider``.

        Some providers (e.g. OpenAI) support *tool* / *function* calling via the
        ``tools`` and ``functions`` keys.  If the chosen ``model_provider``
        does **not** have ``tool_calling`` enabled, those keys must be
        stripped to avoid validation errors from the downstream API.

        Parameters
        ----------
        params : Optional[Dict[str, Any]]
            The payload that will be sent to the downstream model.  May be
            ``None`` if the endpoint does not require a request body.

        model_provider : ApiModel
            The concrete model configuration object.  Its ``tool_calling``
            attribute indicates whether tool/function specifications are
            expected by the provider.

        Returns
        -------
        Optional[Dict[str, Any]]
            The (potentially mutated) ``params`` dictionary.  If either
            ``params`` or ``model_provider`` is ``None`` the original value
            is returned unchanged.

        Notes
        -----
        The function mutates ``params`` *in‑place* for efficiency; callers
        should treat the returned mapping as the definitive payload to be
        forwarded.
        """
        if model_provider is None or params is None or not isinstance(params, dict):
            return params

        if not model_provider.tool_calling:
            for _fc in ["tools", "functions"]:
                params.pop(_fc, None)

        if model_provider.api_type in ["vllm"]:
            params = VLLMConverters.Payload.convert_payload(params)

        if model_provider.api_type == "anthropic":
            params = AnthropicConverters.Payload.convert_payload(params)

        return params
