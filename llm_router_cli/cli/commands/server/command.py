"""
The assembled command: the single class the CLI registers, whose ``dispatch``
routes each subparser to the action object that owns it.  Everything else
lives in the actions and helper modules.
"""

from __future__ import annotations

import argparse

from typing import Any

from .lifecycle import Lifecycle
from .listing import InstanceListing
from .logcmd import LogAction
from .registration import Registration
from .setup import Setup
from .spec import ServerCommandSpec
from .status import StatusView


class ServerCommand(ServerCommandSpec):
    """Manage the LLM-Router REST API server (start / stop / reload / status / log)."""

    @classmethod
    def register_children(
        cls, subparsers: "argparse._SubParsersAction[Any]"
    ) -> None:
        """Register the server sub-commands (incl. list / rm-instance)."""
        Registration(cls).register(subparsers)

    @classmethod
    def dispatch(cls, args: argparse.Namespace) -> int:
        """Route on the parsed namespace (no re-parsing of ``argv``)."""
        action = getattr(args, cls.SUBPARSER_DEST, None)
        if action == cls.START_NAME:
            return Lifecycle(cls).start(args)
        if action == cls.STOP_NAME:
            return Lifecycle(cls).stop(args)
        if action == cls.RELOAD_NAME:
            return Lifecycle(cls).reload(args)
        if action == cls.STATUS_NAME:
            return StatusView(cls).show(args)
        if action == cls.LOG_NAME:
            return LogAction(cls).follow(args)
        if action == cls.LIST_NAME:
            return InstanceListing(cls).show(args)
        if action == cls.RM_INSTANCE_NAME:
            return Setup(cls).rm_instance(args)
        return cls.show_help(0)
