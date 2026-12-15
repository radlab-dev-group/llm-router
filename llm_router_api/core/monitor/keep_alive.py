"""
Keep‑alive utility module.

Provides a small wrapper around HTTP calls that periodically ping a model
endpoint to keep the underlying service warm.

This module is deliberately split from :mod:`keep_alive_monitor`:
``KeepAlive`` (here) is the stateless *sender* that resolves a provider and
issues one HTTP request, while ``KeepAliveMonitor`` owns the Redis-backed
scheduling state and the background thread that decides *when* to call
:meth:`KeepAlive.send`.  They are complementary, not duplicates, so they are
kept as two cohesive units.  The implementation is
unchanged – only documentation strings and comments have been added or
translated to English.
"""

import logging

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

from llm_router_api.core.api_types.dispatcher import ApiTypesDispatcher
from llm_router_api.core.http_session import get_probe_session

if TYPE_CHECKING:  # pragma: no cover - annotation only
    from llm_router_api.core.model_handler import ApiModel


@dataclass(frozen=True)
class KeepAliveRequest:
    """
    Simple data holder for a keep‑alive request.
    """

    model_name: str
    host: str
    prompt: str


class KeepAlive:
    """
    Encapsulates keep‑alive logic: map ``(model_name, host)`` → provider
    configuration, then send an HTTP request to the provider endpoint.
    """

    def __init__(
        self,
        models_configs: Dict[str, Any],
        logger: Optional[logging.Logger] = None,
        prompt: str = "Send an empty message.",
        max_tokens: int = 56,
        temperature: float = 0.0,
    ) -> None:
        """
        Initialize the keep‑alive helper.

        Parameters
        ----------
        models_configs: dict
            Mapping of model names to their configuration dictionaries.
        logger: logging.Logger, optional
            Logger instance; if omitted, a module‑level logger is created.
        prompt: str, optional
            Prompt sent to the model – by default a short empty message.
        max_tokens: int, optional
            Maximum number of tokens to request from the model.
        temperature: float, optional
            Sampling temperature for the request.
        """
        self._models_configs = models_configs
        self._logger = logger or logging.getLogger(__name__)
        self._prompt = prompt
        self._max_tokens = max_tokens
        self._temperature = temperature

    def send(self, model_name: str, host: str, prompt: Optional[str] = None) -> None:
        """
        Send a keep‑alive request to the given *host* for *model_name*.

        If the provider cannot be located, an error is logged and the method
        returns silently.

        Parameters
        ----------
        model_name: str
            Name of the model.
        host: str
            Host address (e.g. ``http://localhost:8000``).
        prompt: str, optional
            Prompt to use; falls back to the default if ``None``.
        """
        req = KeepAliveRequest(
            model_name=model_name,
            host=host,
            prompt=prompt or self._prompt,
        )
        provider, api_model_name = self._find_provider(req.model_name, req.host)
        if not provider:
            self._logger.error(
                "[keep-alive] provider not found for model=%s host=%s",
                req.model_name,
                req.host,
            )
            return

        api_type = (provider.get("api_type") or "").lower()
        api_host = (provider.get("api_host") or "").rstrip("/")
        provider_id = provider.get("id") or "unknown"

        provider_model = self._provider_model(req.model_name, provider)
        endpoint = self._endpoint_for(api_type, api_host, provider_model)
        if not endpoint:
            self._logger.warning(
                "[keep-alive] unsupported api_type=%s (model=%s)",
                api_type,
                req.model_name,
            )
            return

        payload: Dict[str, Any] = {
            "stream": False,
            "model": api_model_name,
            "messages": [{"role": "user", "content": req.prompt}],
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
        }

        try:
            timeout = payload.pop("timeout", 60)
            # The provider type finalises the body (model name for
            # OpenAI‑style backends, protocol translation otherwise) and
            # builds the authentication headers.
            payload = ApiTypesDispatcher.request_body(
                api_type, payload, provider_model, None
            )
            headers = ApiTypesDispatcher.request_headers(api_type, provider_model)
            response = get_probe_session().post(
                endpoint, json=payload, headers=headers, timeout=timeout
            )
            response.raise_for_status()
            self._logger.debug(
                "[keep-alive] response model=%s id=%s api_type=%s status=%s",
                req.model_name,
                provider_id,
                api_type,
                response.status_code,
            )
        except Exception as exc:
            # The probe target is named in full (model + provider id + host):
            # a failed keep-alive surfaces as a bare connection error deep in
            # urllib3, which on its own says nothing about which provider of
            # which model could not be reached.
            self._logger.error(
                "[keep-alive] request failed model=%s id=%s host=%s "
                "api_type=%s err=%s",
                req.model_name,
                provider_id,
                api_host,
                api_type,
                exc,
            )
            self._logger.exception(exc)
            return

        self._logger.info(
            "[keep-alive] Sending prompt to %s model=%s host=%s",
            api_type,
            req.model_name,
            req.host,
        )

    @staticmethod
    def _provider_model(
        model_name: str, provider: Dict[str, Any]
    ) -> Optional["ApiModel"]:
        """
        Build an :class:`ApiModel` view of a raw provider configuration
        dict (the request adapter hooks accept either shape).

        ``ApiModel`` is imported lazily: the load-balancing strategy
        imports this module, which would create a circular import at
        module level.
        """
        from llm_router_api.core.model_handler import ApiModel

        if not provider.get("api_type"):
            return None
        cfg = dict(provider)
        cfg.setdefault("id", "keep-alive")
        cfg.setdefault("api_host", "")
        cfg.setdefault("api_type", "")
        return ApiModel.from_config(model_name, cfg)

    @staticmethod
    def _endpoint_for(
        api_type: str,
        api_host: str,
        provider_model: Optional["ApiModel"] = None,
    ) -> Optional[str]:
        """
        Resolve the full HTTP endpoint for a given ``api_type``.

        Well‑known local backends (vLLM / OpenAI‑compatible, Ollama) keep
        the historical hardcoded paths; every other registered type is
        resolved through its request adapter (this is how Vertex AI reaches
        its resource URL).

        Parameters
        ----------
        api_type: str
            Provider type identifier.
        api_host: str
            Base URL of the provider.
        provider_model: Optional[ApiModel]
            Provider descriptor; required for types whose path depends on
            the provider (e.g. Vertex AI).

        Returns
        -------
        Optional[str]
            Full endpoint URL or ``None`` if the ``api_type`` is unknown.
        """
        if api_type in ("vllm", "openai"):
            return f"{api_host}/v1/chat/completions"
        if api_type == "ollama":
            return f"{api_host}/api/chat"
        if provider_model is None:
            return None
        try:
            ep_path = ApiTypesDispatcher.get_proper_endpoint(
                api_type,
                "chat/completions",
                provider=provider_model,
                stream=False,
            )
        except ValueError:
            return None
        return f"{api_host}/{str(ep_path).lstrip('/')}"

    def _find_provider(
        self, model_name: str, host: str
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """
        Locate the provider configuration for *model_name* on *host*.

        Returns a tuple ``(provider_dict, api_model_name)`` where ``api_model_name``
        is the name used in the provider's API (may differ from the logical model
        name).

        Parameters
        ----------
        model_name: str
            Logical model name requested by the caller.
        host: str
            Host address to match against the provider's ``api_host`` field.

        Returns
        -------
        (Optional[dict], Optional[str])
            Provider configuration and the concrete API model name, or ``(None,
            None)`` if no matching provider is found.
        """
        normalized_model = (model_name or "").replace("model:", "").strip()

        # ``models_configs`` structure: {model_name: {..., "providers": [...]}}
        for original_model_name, cfg in (self._models_configs or {}).items():
            normalized_cfg_name = (
                str(original_model_name).replace("model:", "").strip()
            )
            if normalized_cfg_name != normalized_model:
                continue

            # ``cfg`` may be a dict; ensure we iterate over its providers safely
            for p in cfg.get("providers", []) if isinstance(cfg, dict) else []:
                if p.get("api_host") == host:
                    api_model_name = p.get("model_path") or original_model_name
                    return p, api_model_name

            # No matching provider for this model
            return None, None
        return None, None
