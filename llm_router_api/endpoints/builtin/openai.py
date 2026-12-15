"""
OpenAI‑compatible endpoint implementations.

The module provides a base response handler and concrete endpoint classes for
chat completions, generic completions, and model listing.  All endpoints inherit
common functionality from the ``PassthroughI`` abstract base class.
"""

import abc
import datetime

from requests import Response
from typing import Any, Dict, List, Optional, cast

from rdl_ml_utils.handlers.prompt_handler import PromptHandler

from llm_router_api.core.decorators import EP
from llm_router_api.core.model_handler import ModelHandler
from llm_router_api.core.api_types.openai import OpenAIConverters
from llm_router_api.core.api_types.vertex_ai import VertexAiConverters
from llm_router_api.core.api_types.bedrock import BedrockConverters
from llm_router_api.base.constants import REST_API_LOG_LEVEL
from llm_router_api.base.constants_base import OPENAI_COMPATIBLE_PROVIDERS
from llm_router_api.endpoints.passthrough import PassthroughI


class OpenAIResponseHandler(PassthroughI, abc.ABC):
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
        if "message" in resp_json:
            return OpenAIConverters.FromOllama.convert(response=resp_json)
        if VertexAiConverters.is_gemini_chat_response(resp_json):
            return VertexAiConverters.FromGemini.convert_response(resp_json)
        if BedrockConverters.is_bedrock_converse_response(resp_json):
            return BedrockConverters.FromBedrock.convert_response(resp_json)
        if "content" in resp_json and "role" in resp_json and "id" in resp_json:
            return OpenAIConverters.FromAnthropic.convert_response(resp_json)
        return resp_json


class OpenAIResponsesHandler(OpenAIResponseHandler):
    """
    Responses endpoint that re‑uses the chat implementation but targets the
    ``/responses`` route of an OpenAI‑compatible service.

    Auth: **optional** — required only when ``LLM_ROUTER_AUTH_ENABLED=true``
    (``chat`` permission) — registered at ``/v1/responses`` by
    :data:`~llm_router_api.core.auth.policies.engine._ENDPOINT_PERMISSION_MAP`.
    """

    def __init__(
        self,
        logger_file_name: Optional[str] = None,
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        prompt_handler: Optional[PromptHandler] = None,
        model_handler: Optional[ModelHandler] = None,
        ep_name: str = "responses",
        direct_return: bool = False,
    ) -> None:
        super().__init__(
            ep_name=ep_name,
            logger_level=logger_level,
            logger_file_name=logger_file_name,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=True,
            api_types=OPENAI_COMPATIBLE_PROVIDERS,
            direct_return=direct_return,
            method="POST",
        )

        self._prepare_response_function = self._convert_response


class OpenAIResponsesV1Handler(OpenAIResponseHandler):
    """
    Responses endpoint that re‑uses the chat implementation but targets the
    ``/v1/responses`` route of an OpenAI‑compatible service.

    Auth: **optional** — required only when
    ``LLM_ROUTER_AUTH_ENABLED=true`` (``chat`` permission).
    """

    def __init__(
        self,
        logger_file_name: Optional[str] = None,
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        prompt_handler: Optional[PromptHandler] = None,
        model_handler: Optional[ModelHandler] = None,
        ep_name: str = "v1/responses",
        direct_return: bool = False,
    ) -> None:
        super().__init__(
            ep_name=ep_name,
            logger_level=logger_level,
            logger_file_name=logger_file_name,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=True,
            api_types=OPENAI_COMPATIBLE_PROVIDERS,
            direct_return=direct_return,
            method="POST",
        )

        self._prepare_response_function = self._convert_response


class OpenAICompletionHandler(OpenAIResponseHandler):
    """
    Completion endpoint that re‑uses the chat implementation but targets the
    ``/chat/completions`` route of an OpenAI‑compatible service.

    Auth: **optional** — required only when ``LLM_ROUTER_AUTH_ENABLED=true``
    (``chat`` permission). Registered at ``/api/chat/completions``
    (with default prefix) and ``/chat/completions`` (alt path).
    """

    def __init__(
        self,
        logger_file_name: Optional[str] = None,
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        prompt_handler: Optional[PromptHandler] = None,
        model_handler: Optional[ModelHandler] = None,
        ep_name: str = "chat/completions",
        direct_return: bool = False,
    ) -> None:
        """
        Initialize the completion endpoint.

        Parameters are identical to :class:`OpenAIChat` except
        that the route defaults to ``"chat/completions"``.
        """
        super().__init__(
            ep_name=ep_name,
            logger_level=logger_level,
            logger_file_name=logger_file_name,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=False,
            api_types=OPENAI_COMPATIBLE_PROVIDERS,
            direct_return=direct_return,
            method="POST",
        )

        self._prepare_response_function = self._convert_response


class OpenAIEmbeddingsHandler(PassthroughI):
    """
    Embeddings endpoint that targets the ``/embeddings``
    route of an OpenAI‑compatible service.

    Auth: **optional** — required only when ``LLM_ROUTER_AUTH_ENABLED=true``
    (``embedding`` permission). Registered at ``/api/embeddings``
    (with default prefix) and ``/embeddings`` (base path).
    """

    def __init__(
        self,
        logger_file_name: Optional[str] = None,
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        prompt_handler: Optional[PromptHandler] = None,
        model_handler: Optional[ModelHandler] = None,
        ep_name: str = "embeddings",
        direct_return: bool = False,
    ) -> None:
        """
        Initialize the embeddings endpoint.

        Parameters are identical to :class:`OpenAIChat` except
        that the route defaults to ``"embeddings"``.
        """
        super().__init__(
            ep_name=ep_name,
            logger_level=logger_level,
            logger_file_name=logger_file_name,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=True,
            api_types=OPENAI_COMPATIBLE_PROVIDERS,
            direct_return=direct_return,
            method="POST",
        )

        self._prepare_response_function = self._convert_response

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
        if VertexAiConverters.is_gemini_embedding_response(resp_json):
            return VertexAiConverters.FromGemini.convert_embedding(
                response=resp_json
            )
        if BedrockConverters.is_bedrock_embedding_response(resp_json):
            return BedrockConverters.FromBedrock.convert_embedding(
                response=resp_json
            )
        if "embeddings" in resp_json:
            return OpenAIConverters.FromOllama.convert_embedding(response=resp_json)
        return resp_json


class OpenAIEmbeddingsV1Handler(PassthroughI):
    """
    Embeddings endpoint that targets the ``/v1/embeddings``
    route of an OpenAI‑compatible service.

    Auth: **optional** — required only when
    ``LLM_ROUTER_AUTH_ENABLED=true`` (``embedding`` permission).
    """

    def __init__(
        self,
        logger_file_name: Optional[str] = None,
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        prompt_handler: Optional[PromptHandler] = None,
        model_handler: Optional[ModelHandler] = None,
        ep_name: str = "v1/embeddings",
        direct_return: bool = False,
    ) -> None:
        """
        Initialize the embeddings endpoint.

        Parameters are identical to :class:`OpenAIChat` except
        that the route defaults to ``"v1/embeddings"``.
        """
        super().__init__(
            ep_name=ep_name,
            logger_level=logger_level,
            logger_file_name=logger_file_name,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=True,
            api_types=OPENAI_COMPATIBLE_PROVIDERS + ["anthropic"],
            direct_return=direct_return,
            method="POST",
        )

        self._prepare_response_function = self._convert_response

    @staticmethod
    def _convert_response(response: Response) -> Dict[str, Any]:
        """
        Normalise the downstream embeddings response (Ollama or Vertex AI)
        into the OpenAI embeddings list format.
        """
        resp_json: Dict[str, Any] = response.json()
        if VertexAiConverters.is_gemini_embedding_response(resp_json):
            return VertexAiConverters.FromGemini.convert_embedding(
                response=resp_json
            )
        if BedrockConverters.is_bedrock_embedding_response(resp_json):
            return BedrockConverters.FromBedrock.convert_embedding(
                response=resp_json
            )
        if "embeddings" in resp_json:
            return OpenAIConverters.FromOllama.convert_embedding(response=resp_json)
        return resp_json


class OpenAICompletionHandlerWOApi(OpenAIResponseHandler):
    """
    Completion endpoint that re‑uses the chat implementation but targets the
    ``/chat/completions`` route of an OpenAI‑compatible service.

    Auth: **optional** — required only when ``LLM_ROUTER_AUTH_ENABLED=true``
    (``chat`` permission). Registered at ``/chat/completions``
    (without default prefix — no ``/api`` prefix applied).
    """

    def __init__(
        self,
        logger_file_name: Optional[str] = None,
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        prompt_handler: Optional[PromptHandler] = None,
        model_handler: Optional[ModelHandler] = None,
        ep_name: str = "chat/completions",
        direct_return: bool = False,
    ) -> None:
        """
        Initialize the completion endpoint.

        Parameters are identical to :class:`OpenAIChat` except
        that the route defaults to ``"chat/completions"``.
        """
        super().__init__(
            ep_name=ep_name,
            logger_level=logger_level,
            logger_file_name=logger_file_name,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=True,
            api_types=OPENAI_COMPATIBLE_PROVIDERS,
            direct_return=direct_return,
            method="POST",
        )

        self._prepare_response_function = self._convert_response


class OpenAiV1ChatCompletion(OpenAIResponseHandler):
    """
    OpenAI‑compatible chat endpoin.

    The class inherits the full request‑validation, guard‑rail, and response‑
    handling logic from :class:`OpenAIResponseHandler`.  It only overrides the
    constructor to configure the endpoint name, supported API type, and the
    optional prompt/model handlers.

    Class attributes
    ----------------
    REQUIRED_ARGS : None
        vLLM does not enforce any mandatory request parameters beyond those
        already validated by the base class.
    OPTIONAL_ARGS : None
        No additional optional arguments are defined for this endpoint.
    SYSTEM_PROMPT_NAME : None
        System‑prompt injection is delegated to the base handler; this endpoint
        does not define a specific prompt name.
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
        ep_name: str = "/v1/chat/completions",
        method: str = "POST",
        dont_add_api_prefix: bool = True,
    ) -> None:
        """
        Initialize the OpenAI chat endpoint.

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
            api_types=OPENAI_COMPATIBLE_PROVIDERS,
            method=method,
            logger_level=logger_level,
            logger_file_name=logger_file_name,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=dont_add_api_prefix,
            direct_return=False,
        )

        self._prepare_response_function = self._convert_response


class OpenAIModelsHandler(PassthroughI):
    """
    Endpoint that lists available models from an OpenAI‑compatible service.

    It overrides the HTTP method to ``GET`` and disables the global API
    prefix, exposing the route directly under ``/models``.

    Auth: **not public** — the default ``LLM_ROUTER_AUTH_PUBLIC_ENDPOINTS`` is
    ``/metrics,/health``, and
    :data:`~.policies.engine._ENDPOINT_PERMISSION_MAP` maps ``get:/models`` to the
    ``chat`` permission, so a key is required once ``LLM_ROUTER_AUTH_ENABLED`` is on.
    """

    EP_DONT_NEED_GUARDRAIL_AND_MASKING = True

    def __init__(
        self,
        logger_file_name: Optional[str] = None,
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        model_handler: Optional[ModelHandler] = None,
        prompt_handler: Optional[PromptHandler] = None,
        ep_name: str = "models",
        dont_add_api_prefix: bool = True,
        api_types: Optional[List[str]] = None,
        timestamp_as_int: bool = False,
    ) -> None:
        """
        Initialize the models‑listing endpoint.

        Parameters
        ----------
        logger_file_name : Optional[str]
            Log file name; defaults to the library’s standard configuration.
        logger_level : Optional[str]
            Logging level; defaults to :data:`REST_API_LOG_LEVEL`.
        model_handler : Optional[ModelHandler]
            Handler providing access to model configuration.
        prompt_handler : Optional[PromptHandler]
            Prompt handler (unused for model listing).
        ep_name : str
            Endpoint name; defaults to ``"models"``.
        dont_add_api_prefix : bool
            When ``True`` the global API prefix is omitted.
        timestamp_as_int: bool, defaults as False
            If set to True, then timestamp will be converted as integer
        """
        super().__init__(
            ep_name=ep_name,
            method="GET",
            logger_level=logger_level,
            logger_file_name=logger_file_name,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=dont_add_api_prefix,
            api_types=api_types or OPENAI_COMPATIBLE_PROVIDERS,
            direct_return=True,
        )

        self._timestamp_as_int = timestamp_as_int

    @EP.response_time
    @EP.require_params
    def prepare_payload(
        self, params: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """
        Return a static payload describing the model list.

        The endpoint does not accept any query parameters; ``params`` is ignored.

        Returns
        -------
        Dict
            ``{"object": "list", "data": <list_of_models>}``.
        """
        # self.direct_return = True
        return {"object": "list", "data": self.__proper_models_list_format()}

    def __proper_models_list_format(self) -> List[Dict[str, Any]]:
        """
        Transform the internal model registry into the OpenAI ``/models`` schema.

        The method gathers active model tags from the configured ``ModelHandler``,
        merges them into a flat list, and adds a creation timestamp (optionally
        as an integer) for each model entry.

        Returns
        -------
        List[dict]
            A list of model descriptors containing ``id``, ``object``, ``created``,
            and ``owned_by`` fields.
        """
        _models_data = cast(
            List[Dict[str, Any]],
            self._api_type_dispatcher.tags(
                models_config=(
                    self._model_handler.list_active_models()
                    if self._model_handler
                    else {}
                ),
                merge_to_list=True,
            ),
        )
        proper_models = []
        for m in _models_data:
            _t_stamp = datetime.datetime.now().timestamp()
            if self._timestamp_as_int:
                _t_stamp = int(_t_stamp)

            _model = {
                "id": m["id"],
                "object": m["object"],
                "created": _t_stamp,
                "owned_by": m["owned_by"],
            }
            proper_models.append(_model)
        return proper_models


class OpenAIModelsV1Handler(OpenAIModelsHandler):
    """
    Variant of :class:`OpenAIModelsHandler` that registers at ``/v1/models``.

    Auth: **optional** — required only when ``LLM_ROUTER_AUTH_ENABLED=true``
    (``chat`` permission) — not in the default public endpoints list, though
    it is covered by the prefix‑match logic in
    :meth:`AuthMiddleware._is_public_endpoint` (maps ``/v1/models`` → ``/models``).
    """

    def __init__(
        self,
        logger_file_name: Optional[str] = None,
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        model_handler: Optional[ModelHandler] = None,
        prompt_handler: Optional[PromptHandler] = None,
        ep_name: str = "v1/models",
        dont_add_api_prefix: bool = True,
        api_types: Optional[List[str]] = None,
    ) -> None:
        """
        Initialise the models‑listing endpoint.

        Parameters
        ----------
        logger_file_name : Optional[str]
            Log file name; defaults to the library’s standard configuration.
        logger_level : Optional[str]
            Logging level; defaults to :data:`REST_API_LOG_LEVEL`.
        model_handler : Optional[ModelHandler]
            Handler providing access to model configuration.
        prompt_handler : Optional[PromptHandler]
            Prompt handler (unused for model listing).
        ep_name : str
            Endpoint name; defaults to ``"models"``.
        dont_add_api_prefix : bool
            When ``True`` the global API prefix is omitted.
        """
        super().__init__(
            ep_name=ep_name,
            logger_level=logger_level,
            logger_file_name=logger_file_name,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=dont_add_api_prefix,
            api_types=api_types or OPENAI_COMPATIBLE_PROVIDERS,
            timestamp_as_int=True,
        )
