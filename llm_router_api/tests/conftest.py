"""
Suite prelude for the api tests.

``llm_router_api.base.constants`` evaluates its configuration **once per
process**, at import time, and the first test module to import it fixes those
values for the whole session.  ``conftest`` is imported before any test
module, so the prelude lives here instead of being copy-pasted at the top of
every test file: the suite runs as service-as-proxy with auth off, and the
subprocess probes in ``test_constants.py`` build their own environments.
"""

import os

os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")
os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")
