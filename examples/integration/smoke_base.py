"""
Smoke-test base class for the manual, live-router integration harness in
this directory (see ``smoke_llm_router_client.py``).

Not collected by pytest: these scripts are *smoke scripts*, not unit tests -
they talk to a running router, so they are not part of ``llm_router_lib/tests``.
"""

import abc
import json

from typing import Any, Callable, Optional, TYPE_CHECKING

from llm_router_lib import LLMRouterClient

if TYPE_CHECKING:
    from collections.abc import Callable


class BaseEndpointTest(abc.ABC):
    """
    Abstract base class for endpoint tests.
    """

    # Subclasses set these as class attributes; they shadow the None defaults here.
    payload: Any = None
    payload_model: Optional[type] = None

    def __init__(self, client: LLMRouterClient) -> None:
        self._client = client

    @abc.abstractmethod
    def client_method(self) -> "Callable[..., Any]":
        """
        Return the LLMRouterClient method to invoke for this test.
        """
        raise NotImplementedError

    def run(self, model_name: str) -> Any:
        """
        Execute this test against *model_name* and return the result dict.
        """
        print(f"Running {self.client_method}")
        if self.payload:
            print("- " * 50)
            print(" =========== payload =========== ")
            print(json.dumps(self.payload, indent=2, ensure_ascii=False))

            _p = self.payload.copy()
            _p["model_name"] = model_name
            # Subclasses always set payload_model to a Pydantic model class.
            cls = self.payload_model  # type: ignore[assignment]
            return self.client_method()(payload=cls(**_p))  # pylint: disable=E1102
        return self.client_method()()
