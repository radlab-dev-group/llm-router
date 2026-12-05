"""
Smoke scripts for the health / meta endpoints (``ping``, ``version``).

Used by ``smoke_llm_router_client.py``.  Not collected by pytest.
"""

from smoke_base import BaseEndpointTest


class PingTest(BaseEndpointTest):
    payload = None
    payload_model = None

    def client_method(self):
        return self._client.ping


class VersionTest(BaseEndpointTest):
    payload = None
    payload_model = None

    def client_method(self):
        return self._client.version
