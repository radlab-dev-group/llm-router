"""
FastTextMasking endpoint.

This module defines the :class:`FastTextMasking` Flask‑compatible endpoint
that receives a JSON payload containing a ``text`` field, applies the full
set of built‑in masking rules, and returns the masked text.
The endpoint inherits from
:class:`~llm_router_api.endpoints.endpoint_i.EndpointWithHttpRequestI`,
leveraging the generic request‑handling logic while disabling most of the
proxy‑related behaviour (``direct_return=True``).

Typical usage (via the ``@EP`` decorator)::

    POST /fast_text_mask
    {
        "text": "User's phone is 555‑123‑4567 and email john@example.com"
    }

Response::

    {
        "text": "User's phone is <PHONE> and email <EMAIL>"
    }
"""

from typing import Any, Dict, Optional

from rdl_ml_utils.handlers.prompt_handler import PromptHandler

from llm_router_api.core.decorators import EP
from llm_router_api.base.constants import REST_API_LOG_LEVEL
from llm_router_api.core.model_handler import ModelHandler
from llm_router_lib.data_models.masker import FastMaskerModel
from llm_router_api.endpoints.endpoint_i import EndpointWithHttpRequestI

from llm_router_plugins.maskers.fast_masker.core.masker import FastMasker


class FastTextMasking(EndpointWithHttpRequestI):
    """
    Endpoint that masks a plain‑text string using the library's default
    rule set.

    Registered at ``/api/fast_text_mask`` (with default prefix).
    Auth: **optional** — required only when
    ``LLM_ROUTER_AUTH_ENABLED=true`` (``builtin`` permission).

    The endpoint expects a ``text`` field inside the JSON body.  The
    ``direct_return`` flag is enabled so the processed payload is returned
    directly to the client without additional wrapping.
    """

    EP_DONT_NEED_GUARDRAIL_AND_MASKING = True

    REQUIRED_ARGS = ["text"]
    OPTIONAL_ARGS = None

    def __init__(
        self,
        logger_file_name: Optional[str] = None,
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        prompt_handler: Optional[PromptHandler] = None,
        model_handler: Optional[ModelHandler] = None,
        ep_name: str = "fast_text_mask",
    ):
        """
        Initialise the ``fast_text_mask`` endpoint.

        Parameters
        ----------
        logger_file_name : Optional[str], optional
            Destination file for log records.  If ``None`` the default
            ``llm-router.log`` is used.
        logger_level : Optional[str], optional
            Logging verbosity (e.g. ``"INFO"``, ``"DEBUG"``).  Defaults to the
            library‑wide ``REST_API_LOG_LEVEL``.
        prompt_handler : Optional[PromptHandler], optional
            Not used by this endpoint but required by the base class.
        model_handler : Optional[ModelHandler], optional
            Not used by this endpoint but required by the base class.
        ep_name : str, optional
            URL fragment that identifies the endpoint; defaults to
            ``"fast_text_mask"``.
        """
        super().__init__(
            ep_name=ep_name,
            api_types=["builtin"],
            method="POST",
            logger_level=logger_level,
            logger_file_name=logger_file_name,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=False,
            direct_return=True,
        )

        # rules=None means that the all masker rules will be used
        self._fast_masker = FastMasker(rules=None)

    @EP.require_params
    def prepare_payload(
        self, params: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """
        Validate the incoming request and build the response payload.

        The ``@EP.require_params`` decorator ensures that the request body is
        parsed into a dictionary before this method runs.  The method wraps
        the raw ``text`` value in an :class:`FastMaskerModel` (which provides
        type‑checking) and then returns a dictionary containing the
        masked result under the key ``"text"``.

        Parameters
        ----------
        params : Optional[dict]
            Parsed JSON payload from the client.  Expected to contain a
            ``"text"`` key; missing keys will raise a validation error
            earlier in the request pipeline.

        Returns
        -------
        Dict
            ``{"text": <result>}`` where ``<result>`` is the
            masked version of the input text.
        """
        options = FastMaskerModel(**(params or {}))
        text, mappings = self._fast_masker.mask_text(text=options.text)
        return {"text": text, "mappings": mappings}
