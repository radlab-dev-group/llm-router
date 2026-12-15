"""
llm_router_api.endpoints.builtin.ollama
========================================

Implementation of the Ollama provider endpoints and API type.  The module
contains three public classes:

* :class:`OllamaTags` – endpoint that returns the list of model tags.
* :class:`OllamaHome` – simple health‑check endpoint (``/``) used by
  monitoring tools.
* :class:`OllamaType` – concrete implementation of the :class:`ApiTypesI`
  interface that defines Ollama‑specific URL paths and request payload
  conversion logic.
"""

from requests import Response

from typing import Any, Dict, List, Optional

from rdl_ml_utils.handlers.prompt_handler import PromptHandler

from llm_router_api.core.decorators import EP
from llm_router_api.core.model_handler import ModelHandler
from llm_router_api.core.api_types.ollama import OllamaConverters
from llm_router_api.base.constants import REST_API_LOG_LEVEL
from llm_router_api.endpoints.passthrough import PassthroughI
from llm_router_api.endpoints.endpoint_i import EndpointWithHttpRequestI


class OllamaEmbeddingsHandler(PassthroughI):
    """
    Embeddings endpoint that targets the ``/api/embed``
    route of an Ollama‑compatible service.

    Auth: **optional** — required only when
    ``LLM_ROUTER_AUTH_ENABLED=true`` (``embedding`` permission).
    Registered at ``/api/embed`` (with prefix).
    """

    def __init__(
        self,
        logger_file_name: Optional[str] = None,
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        prompt_handler: Optional[PromptHandler] = None,
        model_handler: Optional[ModelHandler] = None,
        ep_name: str = "embed",
        direct_return: bool = False,
    ) -> None:
        """
        Initialize the embed endpoint.
        """
        super().__init__(
            ep_name=ep_name,
            logger_level=logger_level,
            logger_file_name=logger_file_name,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=False,
            api_types=["ollama"],
            direct_return=direct_return,
            method="POST",
        )

    @staticmethod
    def _convert_response(response: Response) -> Dict[str, Any]:
        """
        Convert a raw ``requests.Response`` into the OpenAI‑compatible JSON format.

        The helper checks whether the payload contains a ``"message"`` key – a
        pattern used by Ollama – and, if present, applies the appropriate
        conversion via :class:`OpenAIConverters.FromOllama`.  Otherwise the
        original JSON body is returned unchanged.

        Parameters
        ----------
        response : requests.Response
            The HTTP response object received from the downstream service.

        Returns
        -------
        Dict
            A dictionary ready to be returned to the client in OpenAI‑compatible
            shape.
        """
        resp_json: Dict[str, Any] = response.json()
        if "embeddings" not in resp_json:
            return OllamaConverters.FromOpenAI.convert_embedding(response=resp_json)
        return resp_json


class OllamaHomeHandler(EndpointWithHttpRequestI):
    """
    Simple health‑check endpoint that returns a plain text confirmation that the
    Ollama service is running.

    Registered at ``/`` (no prefix).
    Auth: **public** — in the default ``LLM_ROUTER_AUTH_PUBLIC_ENDPOINTS`` list.
    """

    EP_DONT_NEED_GUARDRAIL_AND_MASKING = True

    REQUIRED_ARGS = []
    OPTIONAL_ARGS = []
    SYSTEM_PROMPT_NAME = None

    def __init__(
        self,
        logger_file_name: Optional[str] = None,
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        model_handler: Optional[ModelHandler] = None,
        prompt_handler: Optional[PromptHandler] = None,
        ep_name: str = "/",
    ):
        """
        Create a ``Ping`` endpoint instance.

        Args:
            logger_file_name: Optional logger file name.
                If not given, then a default logger file name will be used.
            logger_level: Optional logger level. Defaults to ``REST_API_LOG_LEVEL``.
            prompt_handler: Optional prompt handler instance. Defaults to ``None``.
        """
        super().__init__(
            method="GET",
            ep_name=ep_name,
            logger_file_name=logger_file_name,
            logger_level=logger_level,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=True,
            api_types=["ollama"],
        )

    @EP.response_time
    def prepare_payload(
        self, params: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any] | str]:
        """
        Execute the health‑check logic.

        Parameters
        ----------
        params : Optional[Dict[str, Any]]
            Ignored – the endpoint does not process query parameters.

        Returns
        -------
        str
            The string ``\"Ollama is running\"`` indicating
            the successful health check.
        """
        self.direct_return = True
        return "Ollama is running"


class OllamaTagsHandler(EndpointWithHttpRequestI):
    """
    Health‑check endpoint that returns a list of available model tags from the
    Ollama service.

    Registered at ``/api/tags`` (with default prefix).
    Auth: **public** — explicitly listed in
    :data:`~.policies.engine._ENDPOINT_PERMISSION_MAP`
    as ``"_public"``.
    """

    EP_DONT_NEED_GUARDRAIL_AND_MASKING = True

    REQUIRED_ARGS = []
    OPTIONAL_ARGS = []
    SYSTEM_PROMPT_NAME = None

    def __init__(
        self,
        logger_file_name: Optional[str] = None,
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        model_handler: Optional[ModelHandler] = None,
        prompt_handler: Optional[PromptHandler] = None,
        ep_name: str = "tags",
        dont_add_api_prefix: bool = False,
    ) -> None:
        super().__init__(
            ep_name=ep_name,
            method="GET",
            logger_level=logger_level,
            logger_file_name=logger_file_name,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=dont_add_api_prefix,
            api_types=["ollama"],
        )

    @EP.response_time
    @EP.require_params
    def prepare_payload(
        self, params: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        self.direct_return = True
        return {
            "models": self._api_type_dispatcher.tags(
                models_config=(
                    self._model_handler.list_active_models()
                    if self._model_handler
                    else {}
                ),
                merge_to_list=True,
            )
        }


class OllamaChatHandler(PassthroughI):
    """
    Base endpoint for forwarding chat‑style requests to an Ollama compatible API.

    Registered at ``/api/chat`` (with default prefix).
    Auth: **optional** — required only when
    ``LLM_ROUTER_AUTH_ENABLED=true`` (``ollama`` permission).
    """

    REQUIRED_ARGS = None
    OPTIONAL_ARGS = None
    SYSTEM_PROMPT_NAME = None

    def __init__(
        self,
        logger_file_name: Optional[str] = None,
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        prompt_handler: Optional[PromptHandler] = None,
        model_handler: Optional[ModelHandler] = None,
        ep_name: str = "chat",
        method: str = "POST",
        dont_add_api_prefix: bool = False,
        api_types: Optional[List[str]] = None,
        direct_return: bool = False,
    ) -> None:
        """
        Initialize the Ollama chat endpoint.

        Parameters
        ----------
        logger_file_name : Optional[str]
            Log file name; defaults to the library’s standard configuration.
        logger_level : Optional[str]
            Logging level; defaults to :data:`REST_API_LOG_LEVEL`.
        prompt_handler : Optional[PromptHandler]
            Handler for prompt templates (passed through to the backend).
        model_handler : Optional[ModelHandler]
            Handler for model configuration.
        ep_name : str
            Endpoint name; defaults to ``"chat"``.
        method : str
            HTTP method to use; defaults to ``"POST"``.
        dont_add_api_prefix : bool
            If ``True`` the global API prefix is omitted.
        """
        super().__init__(
            ep_name=ep_name,
            api_types=api_types or ["ollama"],
            method=method,
            logger_level=logger_level,
            logger_file_name=logger_file_name,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=dont_add_api_prefix,
            direct_return=direct_return,
        )
