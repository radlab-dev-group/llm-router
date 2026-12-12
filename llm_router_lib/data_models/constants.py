"""
String constants used by data‑model classes to identify field names in API
requests.  All values must match the backend's expected parameter keys exactly.
"""

LANGUAGE_PARAM = "language"
SYSTEM_PROMPT = "system_prompt"
MODEL_NAME_PARAM = "model_name"

MODEL_NAME_PARAMS = [MODEL_NAME_PARAM, "model"]

#: The payload key the ``codex_mcp_compat`` utils plugin stashes the MCP
#: tool-name mapping under.  The endpoint pops it right after the utils
#: pipeline runs and carries the mapping in the request scope, so the key
#: never reaches the provider; it is listed in ``CLEAR_PREDEFINED_PARAMS``
#: as a backstop.  The plugin spells the same string in
#: ``llm_router_plugins.utils.codex_mcp.compat`` - one contract, two
#: literals, changed together.
MCP_TOOL_MAPPING_PAYLOAD_KEY = "_mcp_tool_mapping"

CLEAR_PREDEFINED_PARAMS = [
    "response_time",
    "mask_payload",
    "masker_pipeline",
    MCP_TOOL_MAPPING_PAYLOAD_KEY,
]
