"""
Server lifecycle subcommands for ``llm-router``.

Wraps the REST API entry point (``python -m llm_router_api.rest_api``) in a
managed background daemon with a PID file, so the same lifecycle operations
``run-rest-api-gunicorn.sh`` performs can be driven from the CLI::

    llm-router server start    # start in the background (daemon, PID file)
    llm-router server status   # show whether the server is running
    llm-router server log      # follow the log (tail -f style, colored levels)
    llm-router server stop     # SIGTERM (with grace period), or SIGKILL --force
    llm-router server reload   # stop the running server, then start it again
    llm-router server list     # list every known instance (--json for scripts)
    llm-router server rm-instance NAME  # drop a named instance's state

Several instances can run side by side: ``-i/--instance NAME`` (or
``$LLM_ROUTER_INSTANCE``) gives each one its own state tree under
``~/.llm-router/instances/NAME`` (PID file, run record, daemon log,
``config.env`` overrides, metrics dir, application log). ``stop --all`` and
``status --all`` act on every instance at once. The built-in ``default``
instance keeps the historical single-instance layout in ``~/.llm-router``.

Unless the user's environment already defines them, the command applies the
same ``LLM_ROUTER_*`` defaults as ``run-rest-api-gunicorn.sh``.

The implementation lives in the submodules: the domain objects (``PidFile``,
``ProcessTree``, ``RunRecord``) and the ``/proc`` probes behind them, the
action objects (``Setup``, ``Lifecycle``, ``StatusView``, ``InstanceListing``,
``LogAction``) and the ``Registration`` that wires the argparse tree -- all
assembled by ``ServerCommand``, the single class the CLI registers.  This
package re-exports the public names so ``from ...commands.server import X``
keeps working unchanged.
"""

import signal

from llm_router_cli.cli.env_defaults import DEFAULT_LOG_FILENAME, collect_env

from .command import ServerCommand
from .instances import (
    DEFAULT_INSTANCE,
    DEFAULT_LOG_FILE,
    DEFAULT_PID_FILE,
    INSTANCE_ENV_VAR,
    InstancePaths,
    _remove_quietly,
    acquire_start_lock,
    check_port_free,
    discover_instances,
    instance_name_from,
    instances_dir,
    release_start_lock,
    resolve_instance,
)
from .lifecycle import Lifecycle, _redirect_stdio
from .listing import InstanceListing
from .logcmd import LogAction
from .logtail import RotatingLogFollower, colorize_line, tail_lines
from .pidfile import (
    PidFile,
    _wait_for_pid,
    get_alive_pid,
    pid_alive,
    read_pid_file,
    remove_pid_file,
    write_pid_file,
)
from .proctree import (
    ProcessTree,
    TrackedPid,
    _children_by_ppid,
    _direct_children,
    _has_exited,
    _proc_ppid,
    _proc_start_ticks,
    _proc_stat_tail,
    _proc_state,
    _signal_tracked,
    process_tree,
)
from .registration import Registration
from .runrecord import (
    RunRecord,
    anchor_log_name,
    log_file_for,
    read_run_file,
    resolve_app_log_path,
    resolve_instance_app_log,
    resolve_models_config_path,
    resolve_start_log_file,
    run_file_for,
    write_run_file,
)
from .setup import Setup
from .spec import ServerCommandSpec
from .status import StatusView, _is_sensitive, _paint, _resolve_color

__all__ = [
    "DEFAULT_INSTANCE",
    "DEFAULT_LOG_FILE",
    "DEFAULT_LOG_FILENAME",
    "DEFAULT_PID_FILE",
    "INSTANCE_ENV_VAR",
    "InstanceListing",
    "InstancePaths",
    "Lifecycle",
    "LogAction",
    "PidFile",
    "ProcessTree",
    "Registration",
    "RotatingLogFollower",
    "RunRecord",
    "ServerCommand",
    "ServerCommandSpec",
    "Setup",
    "StatusView",
    "TrackedPid",
    "_children_by_ppid",
    "_direct_children",
    "_has_exited",
    "_is_sensitive",
    "_paint",
    "_proc_ppid",
    "_proc_start_ticks",
    "_proc_stat_tail",
    "_proc_state",
    "_redirect_stdio",
    "_remove_quietly",
    "_resolve_color",
    "_signal_tracked",
    "_wait_for_pid",
    "acquire_start_lock",
    "anchor_log_name",
    "check_port_free",
    "colorize_line",
    "collect_env",
    "discover_instances",
    "get_alive_pid",
    "instance_name_from",
    "instances_dir",
    "log_file_for",
    "pid_alive",
    "process_tree",
    "read_pid_file",
    "read_run_file",
    "release_start_lock",
    "remove_pid_file",
    "resolve_app_log_path",
    "resolve_instance",
    "resolve_instance_app_log",
    "resolve_models_config_path",
    "resolve_start_log_file",
    "run_file_for",
    "signal",
    "tail_lines",
    "write_pid_file",
    "write_run_file",
]
