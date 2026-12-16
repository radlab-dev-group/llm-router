"""
The assembled command: the dispatch table that routes each subparser to its
action.  Everything else lives in the mixins and helper modules; this is
the seam a reader enters through.
"""

from __future__ import annotations

import argparse

from .logcmd import LogCommandMixin
from .registration import RegistrationMixin


class ServerCommand(
    RegistrationMixin, LogCommandMixin
):  # pylint: disable=too-many-ancestors

    @classmethod
    def dispatch(cls, args: argparse.Namespace) -> int:
        """Route on the parsed namespace (no re-parsing of ``argv``)."""
        action = getattr(args, cls.SUBPARSER_DEST, None)
        if action == cls.START_NAME:
            return cls._start(args)
        if action == cls.STOP_NAME:
            return cls._stop(args)
        if action == cls.RELOAD_NAME:
            return cls._reload(args)
        if action == cls.STATUS_NAME:
            return cls._status(args)
        if action == cls.LOG_NAME:
            return cls._log(args)
        if action == cls.LIST_NAME:
            return cls._list(args)
        if action == cls.RM_INSTANCE_NAME:
            return cls._rm_instance(args)
        return cls.show_help(0)
