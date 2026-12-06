"""
llm_router_api.core.config_schema
=================================

The shape of ``models-config.json``, checked before a request can fail on it.

:class:`~llm_router_api.core.model_config.ApiModelConfig` already refuses a
config with two providers of one id, or a ``fallback_model`` that closes a
cycle.  Everything else it takes the file's word for: that every provider has
an ``api_type``, that ``input_size`` is a number, that the model
``active_models`` names is defined anywhere at all.  A violation of any of those
is discovered by the first request that reaches it — a ``KeyError`` in a log, a
model that never appears in ``/v1/models``, a ``400`` from a provider with no
idea why.

So the shape is written down once, as a JSON Schema
(``resources/schemas/models-config.schema.json``, which is also what an editor
completes a config against), and checked when the config is loaded:

* the schema is the **structure** — types, required keys, ranges;
* this module adds the rules a JSON Schema cannot express: an ``api_type`` the
  dispatcher does not resolve, an ``api_host`` that a dialled provider does not
  have, and a model ``active_models`` names but its group does not define;
* the result is a list of problems that each name the place, so one startup log
  says what to fix and where.

``jsonschema`` is imported where it is used and the schema file is read from
disk, so neither is fatal: a deployment without either loses the check and
nothing else — the loader's own rules still apply.  ``llm-router config
validate`` runs the same check offline, and
``LLM_ROUTER_MODELS_CONFIG_SCHEMA`` points the loader at another schema (or
turns the check off with ``off``).
"""

from __future__ import annotations

import json
import logging

from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

#: The key that indexes which models of a group the router loads.
ACTIVE_MODELS_KEY = "active_models"

#: The provider lists of a model definition.
PROVIDER_LIST_KEYS = ("providers", "providers_sleep")

#: Values of ``LLM_ROUTER_MODELS_CONFIG_SCHEMA`` that turn the check off.
OFF_VALUES = ("off", "none", "false", "no", "0")

#: How many problems one message spells out; the rest are counted.
MAX_REPORTED_PROBLEMS = 20

#: Api types that answer without dialling a host, so a provider of one of them
#: may leave ``api_host`` out (a ``mock`` one says so through
#: :meth:`~llm_router_api.core.api_types.types_i.ApiTypesI.answers_locally`).
HOSTLESS_API_TYPES = ("builtin",)


class ConfigSchemaError(ValueError):
    """
    A models config that does not have the shape the router needs.

    A :class:`ValueError`, because that is what the loader's other rules raise
    and what the Flask registrar already maps to a ``400`` — the config is the
    operator's, not the client's.
    """


def schema_enabled() -> bool:
    """
    Whether the shape of the config is checked at load time.

    Returns
    -------
    bool
        ``False`` when ``LLM_ROUTER_MODELS_CONFIG_SCHEMA`` holds one of
        :data:`OFF_VALUES`.
    """
    return (schema_path() or "") != ""


def schema_path() -> Optional[str]:
    """
    Return the schema the config is checked against.

    Returns
    -------
    Optional[str]
        The configured path, or ``None`` when the check is switched off or no
        path is configured.
    """
    from llm_router_api.base import constants

    value = str(getattr(constants, "MODELS_CONFIG_SCHEMA", "") or "").strip()
    if value.lower() in OFF_VALUES:
        return None
    return value or None


def load_schema(path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Read the JSON Schema.

    Parameters
    ----------
    path : Optional[str], default None
        Schema to read; defaults to the configured one.

    Returns
    -------
    Optional[Dict[str, Any]]
        The parsed schema, or ``None`` when there is nothing to read — no path,
        no file, or a file that is not a JSON object.  Absent is not an error:
        the structural half of the check simply does not run.
    """
    target = path if path is not None else schema_path()
    if not target:
        return None
    try:
        with open(target, "rt", encoding="utf-8") as handle:
            schema = json.load(handle)
    except FileNotFoundError:
        logger.debug(
            "[config-schema] %s is not there; the structure of the config is "
            "not checked",
            target,
        )
        return None
    except (OSError, ValueError) as exc:
        logger.warning(
            "[config-schema] %s could not be read (%s); the structure of the "
            "config is not checked",
            target,
            exc,
        )
        return None
    if not isinstance(schema, dict):
        logger.warning(
            "[config-schema] %s is not a JSON object; the structure of the "
            "config is not checked",
            target,
        )
        return None
    return schema


def known_api_types() -> List[str]:
    """
    Return every ``api_type`` the dispatcher resolves.

    Both lists are read: the public ``API_TYPES`` and the dispatcher's own
    registry, which knows a couple of identifiers the list does not name
    (``llama.cpp``).  The registry is the one that cannot go stale, because it
    is what a request is resolved through.

    Returns
    -------
    List[str]
        Lower‑cased, trimmed, sorted.
    """
    from llm_router_api.core.api_types.dispatcher import (
        API_TYPES,
        ApiTypesDispatcher,
    )

    names: Set[str] = {str(name).strip().lower() for name in API_TYPES}
    names.update(
        str(name).strip().lower() for name in ApiTypesDispatcher.known_api_types()
    )
    return sorted(names)


def validate_models_config(
    config: Dict[str, Any],
    schema: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """
    Check one models config and return what is wrong with it.

    Parameters
    ----------
    config : Dict[str, Any]
        The parsed configuration.
    schema : Optional[Dict[str, Any]], default None
        The schema to check the structure against; read from the configured
        path when not given.

    Returns
    -------
    List[str]
        One line per problem, each naming the place
        (``openai_models.gpt-4o.providers[0].api_type``).  Empty means the
        config has the shape the router needs.
    """
    problems: List[str] = list(_structural_problems(config, schema))
    if isinstance(config, dict):
        problems.extend(_active_model_problems(config))
        problems.extend(_provider_problems(config))
    return problems


def validate_config_file(path: str) -> List[str]:
    """
    Read one config file and check it.

    Parameters
    ----------
    path : str
        Path to a ``models-config.json``.

    Returns
    -------
    List[str]
        The problems, including a file that cannot be read or is not JSON.
    """
    try:
        with open(path, "rt", encoding="utf-8") as handle:
            config = json.load(handle)
    except FileNotFoundError:
        return [f"{path}: the file does not exist"]
    except OSError as exc:
        return [f"{path}: {exc}"]
    except ValueError as exc:
        return [f"{path}: invalid JSON ({exc})"]
    if not isinstance(config, dict):
        return [f"{path}: the file is not a JSON object"]
    return validate_models_config(config)


def format_problems(problems: List[str], limit: int = MAX_REPORTED_PROBLEMS) -> str:
    """
    Render *problems* as an indented list.

    Parameters
    ----------
    problems : List[str]
        The problems, in the order they were found.
    limit : int, default 20
        How many are spelled out; the rest are counted.

    Returns
    -------
    str
        The rendered list, without a trailing newline.
    """
    shown = problems[:limit]
    lines = [f"  - {problem}" for problem in shown]
    if len(problems) > limit:
        lines.append(f"  - … and {len(problems) - limit} more")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------
def _structural_problems(
    config: Dict[str, Any], schema: Optional[Dict[str, Any]]
) -> List[str]:
    """
    The problems the JSON Schema reports.

    Parameters
    ----------
    config : Dict[str, Any]
        The parsed configuration.
    schema : Optional[Dict[str, Any]]
        Already-read schema, or ``None`` to read the configured one.

    Returns
    -------
    List[str]
        One line per violation, ordered by where it is.
    """
    if schema is None:
        schema = load_schema()
    if schema is None:
        return []
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        logger.debug(
            "[config-schema] jsonschema is not installed; the structure of "
            "the config is not checked"
        )
        return []
    try:
        validator = Draft202012Validator(schema)
    except Exception as exc:  # a schema that does not compile
        logger.warning(
            "[config-schema] the schema is not usable (%s); the structure of "
            "the config is not checked",
            exc,
        )
        return []

    problems: List[str] = []
    errors = sorted(
        validator.iter_errors(config),
        key=lambda error: [str(part) for part in error.absolute_path],
    )
    for error in errors:
        problems.append(f"{_location(error.absolute_path)}: {error.message}")
    return problems


def _active_model_problems(config: Dict[str, Any]) -> List[str]:
    """
    The problems of what ``active_models`` points at.

    A group that is not in the file, and a model name its group does not
    define, are both typos a schema cannot see: the two halves of the file only
    meet when they are compared.

    Parameters
    ----------
    config : Dict[str, Any]
        The parsed configuration.

    Returns
    -------
    List[str]
        One line per problem.
    """
    groups = {
        name: value
        for name, value in config.items()
        if name != ACTIVE_MODELS_KEY and isinstance(value, dict)
    }
    active = config.get(ACTIVE_MODELS_KEY)
    if not isinstance(active, dict):
        return []  # the schema reports it

    problems: List[str] = []
    for group, names in active.items():
        if not isinstance(names, list):
            continue  # the schema reports it
        known = groups.get(group)
        if known is None:
            # An *empty* list of a group that is not in the file is a
            # placeholder, which is a legitimate way to keep a group ready for
            # the models that will go into it.  A non‑empty one is the typo:
            # the loader would die on the first name with a bare ``KeyError``.
            if names:
                problems.append(
                    f"{ACTIVE_MODELS_KEY}.{group}: the group is not defined in "
                    "this file"
                )
            continue
        for name in names:
            if isinstance(name, str) and name not in known:
                problems.append(
                    f"{ACTIVE_MODELS_KEY}.{group}: '{name}' is not defined in "
                    "the group"
                )
    return problems


def _provider_problems(config: Dict[str, Any]) -> List[str]:
    """
    The problems of every provider of every model.

    Two rules, both about a value that is *resolved* rather than typed: the
    ``api_type`` must be one the dispatcher knows, and a provider of a type
    that dials a host must have an address.

    Parameters
    ----------
    config : Dict[str, Any]
        The parsed configuration.

    Returns
    -------
    List[str]
        One line per problem.
    """
    known = known_api_types()
    problems: List[str] = []
    for group, name, model in _iter_models(config):
        for field in PROVIDER_LIST_KEYS:
            providers = model.get(field)
            if not isinstance(providers, list):
                continue
            for index, provider in enumerate(providers):
                if not isinstance(provider, dict):
                    continue  # the schema reports it
                location = f"{group}.{name}.{field}[{index}]"
                api_type = provider.get("api_type")
                key = api_type.strip().lower() if isinstance(api_type, str) else ""
                if key and key not in known:
                    problems.append(
                        f"{location}: unknown api_type '{api_type}' "
                        f"(supported: {', '.join(known)})"
                    )
                if _needs_a_host(key):
                    host = provider.get("api_host")
                    if not isinstance(host, str) or not host.strip():
                        problems.append(
                            f"{location}: api_type '{key}' dials a host and no "
                            "api_host is set"
                        )
    return problems


def _iter_models(
    config: Dict[str, Any],
) -> Iterator[Tuple[str, str, Dict[str, Any]]]:
    """
    Walk every model definition of the file.

    Parameters
    ----------
    config : Dict[str, Any]
        The parsed configuration.

    Yields
    ------
    Tuple[str, str, Dict[str, Any]]
        The group name, the model name and the model definition, skipping
        whatever is not a dict (the schema reports that).
    """
    for group, value in config.items():
        if group == ACTIVE_MODELS_KEY or not isinstance(value, dict):
            continue
        for name, model in value.items():
            if isinstance(model, dict):
                yield str(group), str(name), model


def _needs_a_host(api_type: str) -> bool:
    """
    Whether a provider of *api_type* must declare an address.

    Parameters
    ----------
    api_type : str
        Lower‑cased, trimmed api type; empty when the provider declares none
        (which the schema reports).

    Returns
    -------
    bool
        ``True`` for every type but the ones that answer without a host.
    """
    from llm_router_api.core.api_types.dispatcher import ApiTypesDispatcher

    if not api_type:
        return False
    if api_type in HOSTLESS_API_TYPES:
        return False
    return not ApiTypesDispatcher.answers_locally(api_type)


def _location(parts: Iterable[Any]) -> str:
    """
    Render a JSON pointer as a place a human can grep for.

    Parameters
    ----------
    parts : Iterable[Any]
        The path segments; integers are list indices.

    Returns
    -------
    str
        ``openai_models.gpt-4o.providers[0].api_type``, or ``<root>`` for the
        file itself.
    """
    out = ""
    for part in parts:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += f".{part}" if out else str(part)
    return out or "<root>"
