"""
CLI-level tests for the ``llm-router util`` subcommand group.

Covers ``--help`` dispatch for all three sub-subcommands, the bare ``util``
help, wiring through the top-level ``main`` dispatcher, and a *leak guard*
that proves importing the new ``util`` apps does **not** pull in the heavy
libraries (``datasets`` / ``pandas`` / ``openpyxl`` / ``tenacity``) the port
was explicitly meant to drop.
"""

from __future__ import annotations

import sys

import pytest

from llm_router_cli.cli import main
from llm_router_cli.cli.commands.util import UtilCommand

_HEAVY_MODULES = ("datasets", "pandas", "openpyxl", "tenacity")


def _run(argv):
    """
    Run *argv* through :func:`main`, normalizing both a returned exit code and
    an argparse ``SystemExit`` (raised by ``--help``) to an int.
    """
    try:
        return main(argv)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        return 1


def _cmd(argv):
    """Run *argv* through :meth:`UtilCommand.run`, normalizing ``SystemExit``."""
    try:
        return UtilCommand.run(argv)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        return 1


# ---- help / dispatch ------------------------------------------------------


def test_util_bare_help_rc0(capsys):
    assert UtilCommand.run([]) == 0
    out = capsys.readouterr().out
    for cmd in ("translate", "genai-classifier", "genai-data-augmentation"):
        assert cmd in out


def test_translate_help_rc0_and_flags(capsys):
    assert UtilCommand.run(["translate", "--help"]) == 0
    out = capsys.readouterr().out
    for flag in (
        "--llm-router-url",
        "--llm-router-token",
        "--llm-router-timeout",
        "--model",
        "--dataset-path",
        "--dataset-type",
        "--accept-field",
        "--num-workers",
        "--batch-size",
        "-o",
        "--output",
    ):
        assert flag in out
    # translate now shares the canonical router-URL default with the genai apps.
    assert "http://localhost:8080" in out
    # The legacy host flag is gone everywhere.
    assert "--llm-router-host" not in out


def test_translate_router_url_is_single_flag():
    """``--llm-router-url`` is the one and only router-URL flag.

    It maps to the ``llm_router_url`` dest, carries the shared default, and
    the legacy ``--llm-router-host`` spelling is no longer accepted.
    """
    import argparse

    p = argparse.ArgumentParser()
    UtilCommand._add_translate_args(p)
    by_flag = {}
    for act in p._actions:
        for opt in act.option_strings:
            by_flag[opt] = act
    assert "--llm-router-url" in by_flag
    assert by_flag["--llm-router-url"].dest == "llm_router_url"
    assert by_flag["--llm-router-url"].default == UtilCommand.DEFAULT_ROUTER_URL
    assert "--llm-router-host" not in by_flag


def test_classifier_help_rc0_and_flags(capsys):
    assert UtilCommand.run(["genai-classifier", "--help"]) == 0
    out = capsys.readouterr().out
    for flag in (
        "--dataset-dir",
        "--dataset-path",
        "--prompts-dir",
        "--output-dir",
        "--model-name",
        "--temperature",
        "--num-workers",
        "--n-sample",
        "--batch-save-size",
        "--text-column-name",
        "--dry-run",
        "--verbose",
        "--llm-router-url",
        "--llm-router-token",
        "--llm-router-timeout",
    ):
        assert flag in out
    # XLSX export must be gone.
    assert "--export-xlsx" not in out
    assert "--no-export-xlsx" not in out


def test_augmentation_help_rc0_and_flags(capsys):
    assert UtilCommand.run(["genai-data-augmentation", "--help"]) == 0
    out = capsys.readouterr().out
    for flag in (
        "--dataset-path",
        "--prompt-file",
        "--labels",
        "--n-samples",
        "--n-examples",
        "--samples-as-examples",
        "--num-workers",
        "--batch-save-size",
        "--text-column-name",
        "--label-column-name",
        "--model-name",
        "--temperature",
        "--output-dir",
        "--dry-run",
        "--verbose",
        "--llm-router-url",
    ):
        assert flag in out
    assert "--export-xlsx" not in out
    assert "--no-export-xlsx" not in out


def test_main_util_translate_help():
    assert _run(["util", "translate", "--help"]) == 0


def test_main_util_classifier_help():
    assert _run(["util", "genai-classifier", "--help"]) == 0


def test_main_util_bare_help(capsys):
    assert _run(["util"]) == 0
    out = capsys.readouterr().out
    assert "genai-classifier" in out
    assert "genai-data-augmentation" in out


def test_default_router_url_is_localhost(capsys):
    # The hard-coded LAN IP default from the upstream tool must be replaced.
    assert _run(["util", "genai-classifier", "--help"]) == 0
    out = capsys.readouterr().out
    assert "http://localhost:8080" in out
    assert "192.168.100.65" not in out


# ---- leak guard -----------------------------------------------------------


def test_no_heavy_dependencies_leak():
    """Importing the util apps must not import the dropped heavy libraries."""
    # Ensure a clean slate for the modules under test.
    for name in _HEAVY_MODULES:
        sys.modules.pop(name, None)
    # Also drop any cached util sub-modules so we re-import from scratch.
    for name in list(sys.modules):
        if name.startswith("llm_router_cli.util"):
            sys.modules.pop(name, None)

    import importlib

    import llm_router_cli.util  # noqa: F401

    importlib.reload(llm_router_cli.util)
    import llm_router_cli.util.loaders  # noqa: F401
    import llm_router_cli.util.retry  # noqa: F401
    import llm_router_cli.util.translate  # noqa: F401
    import llm_router_cli.util.genai_classifier  # noqa: F401
    import llm_router_cli.util.genai_data_augmentation  # noqa: F401

    leaked = [m for m in _HEAVY_MODULES if m in sys.modules]
    assert not leaked, f"heavy dependencies leaked into sys.modules: {leaked}"


@pytest.mark.parametrize(
    "subcommand",
    ["translate", "genai-classifier", "genai-data-augmentation"],
)
def test_subcommand_help_via_main_returns_zero(subcommand):
    assert _run(["util", subcommand, "--help"]) == 0


# ---- dispatch into the apps ----------------------------------------------


class _RecordingApp:
    """Fake app: records its constructor kwargs, run and close calls."""

    instances: list = []
    events: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _RecordingApp.instances.append(self)

    def run(self):
        _RecordingApp.events.append("run")

    def close(self):
        _RecordingApp.events.append("close")


@pytest.fixture
def recording_app(monkeypatch):
    _RecordingApp.instances = []
    _RecordingApp.events = []
    return _RecordingApp


def _base_namespace(**overrides):
    ns = dict(
        util_command="translate",
        dataset_path=["d.jsonl"],
        model="m",
        llm_router_url="http://localhost:8080",
        accept_field=None,
        dataset_type=None,
        output=None,
        llm_router_token=None,
        llm_router_timeout=10,
        num_workers=1,
        batch_size=8,
        verbose=False,
        # shared by the two GenAI app constructors
        model_name="m",
        temperature=0.0,
        batch_save_size=5,
        dry_run=False,
        output_dir=None,
        n_sample=None,
        n_samples=5,
        n_examples=3,
        samples_as_examples=5,
        text_column_name="Tekst",
        label_column_name="label",
        labels="cat, dog",
        dataset_dir="ds",
        prompts_dir="prompts",
        prompt_file="prompt.txt",
    )
    ns.update(overrides)
    return type("Args", (), ns)()


def test_dispatch_translate_builds_and_closes_the_app(recording_app, monkeypatch):
    import llm_router_cli.util.translate as translate_mod

    monkeypatch.setattr(translate_mod, "TranslateApp", recording_app)
    args = _base_namespace()

    assert UtilCommand.dispatch(args) == 0

    app = recording_app.instances[0]
    assert app.kwargs["dataset_paths"] == ["d.jsonl"]
    assert app.kwargs["model_name"] == "m"
    assert app.kwargs["batch_size"] == 8
    assert recording_app.events == ["run", "close"]


def test_dispatch_classifier_normalises_n_sample(recording_app, monkeypatch):
    import llm_router_cli.util.genai_classifier as clf_mod

    monkeypatch.setattr(clf_mod, "GenAIClassifierApp", recording_app)
    args = _base_namespace(util_command="genai-classifier", n_sample=0)

    assert UtilCommand.dispatch(args) == 0

    app = recording_app.instances[0]
    assert app.kwargs["n_sample"] is None
    assert app.kwargs["dataset_paths"] == ["d.jsonl"]


def test_dispatch_augmentation_splits_the_labels(recording_app, monkeypatch):
    import llm_router_cli.util.genai_data_augmentation as aug_mod

    monkeypatch.setattr(aug_mod, "GenAIDataAugmentationApp", recording_app)
    args = _base_namespace(
        util_command="genai-data-augmentation", labels=" cat ,,dog "
    )

    assert UtilCommand.dispatch(args) == 0

    app = recording_app.instances[0]
    assert app.kwargs["labels"] == ["cat", "dog"]


def test_dispatch_app_failure_normalises_to_one(recording_app, monkeypatch, capsys):
    import llm_router_cli.util.translate as translate_mod

    class _BrokenApp(recording_app):
        def run(self):
            raise RuntimeError("boom")

    monkeypatch.setattr(translate_mod, "TranslateApp", _BrokenApp)

    assert UtilCommand.dispatch(_base_namespace()) == 1
    assert "Error running translate" in capsys.readouterr().err
    # close must still run even when run() blew up.
    assert _BrokenApp.events[-1] == "close"


def test_dispatch_unknown_or_missing_action_shows_help(capsys):
    assert UtilCommand.dispatch(_base_namespace(util_command="bogus")) == 1
    assert "translate" in capsys.readouterr().out

    assert UtilCommand.dispatch(_base_namespace(util_command=None)) == 0
