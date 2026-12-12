
"""
Codex MCP namespace compatibility for OpenAI Responses API.

This module belongs to llm-router-plugins.

It converts namespaced MCP tool definitions into flat
function definitions and keeps a mapping for response restoration.

The mapping must live for the lifetime of ONE HTTP request.
Do not store it globally: concurrent Codex sessions may use
different tool sets.
"""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MCPToolMapping:
    # flattened tool name -> (namespace, original tool name)
    tools: dict[str, tuple[str, str]] = field(default_factory=dict)


def flatten_mcp_tools(
    payload: dict[str, Any],
    separator: str = "__",
) -> tuple[dict[str, Any], MCPToolMapping]:
    """
    Flatten namespace tools in a Responses API request.

    Non-namespace tools are preserved unchanged.

    Returns:
        transformed payload,
        mapping required for response restoration.
    """

    result = deepcopy(payload)
    mapping = MCPToolMapping()

    tools = result.get("tools")

    if not isinstance(tools, list):
        return result, mapping

    flattened = []

    for tool in tools:

        if not isinstance(tool, dict):
            flattened.append(tool)
            continue

        if tool.get("type") != "namespace":
            flattened.append(tool)
            continue

        namespace = tool.get("name")
        nested_tools = tool.get("tools")

        if not isinstance(namespace, str):
            flattened.append(tool)
            continue

        if not isinstance(nested_tools, list):
            flattened.append(tool)
            continue

        for nested in nested_tools:

            if not isinstance(nested, dict):
                continue

            original_name = nested.get("name")

            if not isinstance(original_name, str):
                continue

            flat_name = f"{namespace}{separator}{original_name}"

            if flat_name in mapping.tools:
                raise ValueError(
                    f"Duplicate MCP tool: {flat_name}"
                )

            flat_tool = deepcopy(nested)
            flat_tool["type"] = "function"
            flat_tool["name"] = flat_name

            # Remove namespace-only nested structure.
            flat_tool.pop("tools", None)

            flattened.append(flat_tool)

            mapping.tools[flat_name] = (
                namespace,
                original_name,
            )

    result["tools"] = flattened

    return result, mapping


def restore_function_call(
    item: dict[str, Any],
    mapping: MCPToolMapping,
) -> dict[str, Any]:
    """
    Restore the original MCP function identity.

    IMPORTANT:
    The exact response schema expected by the Codex-facing
    Responses API must be verified against a real response.
    """

    result = deepcopy(item)

    if result.get("type") != "function_call":
        return result

    name = result.get("name")

    if not isinstance(name, str):
        return result

    original = mapping.tools.get(name)

    if original is None:
        return result

    namespace, original_name = original

    # Keep the original MCP identity available for the
    # Codex-facing response adapter.
    result["name"] = original_name
    result["namespace"] = namespace

    return result


def restore_response(
    response: dict[str, Any],
    mapping: MCPToolMapping,
) -> dict[str, Any]:
    """
    Restore function calls in a non-streaming Responses API result.
    """

    result = deepcopy(response)

    output = result.get("output")

    if isinstance(output, list):

        result["output"] = [
            restore_function_call(item, mapping)
            if isinstance(item, dict)
            else item
            for item in output
        ]

    return result
