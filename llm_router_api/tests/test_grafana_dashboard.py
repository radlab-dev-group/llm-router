"""
Tests for the shipped Grafana dashboard.

Three things go wrong with a hand‑written dashboard file, and none of them are
visible until someone imports it:

* **it stops parsing** — the file was committed with 22 unclosed ``fieldConfig``
  objects and nobody noticed, because Grafana had been fed a copy from the
  clipboard long ago;
* **panels collide** — a new panel added by hand lands on top of an old one, and
  Grafana quietly renders whichever it likes;
* **a query names a metric the router does not emit** — a rename in
  :mod:`~llm_router_api.core.router_metrics` leaves the panel permanently empty,
  which looks exactly like "no traffic".

So: the file has to parse, the grid has to be collision‑free, and every metric a
panel asks for has to be one the router registers.
"""

from __future__ import annotations

import os
import re
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pytest

os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")

DASHBOARD = (
    Path(__file__).resolve().parents[2]
    / "resources"
    / "configs"
    / "prometheus"
    / "grafana-llm-router-dashboard-v1.json"
)

#: Sources of the metric names a panel may ask for.
METRIC_SOURCES = (
    "llm_router_api/core/router_metrics.py",
    "llm_router_api/core/auth/metrics.py",
)

#: Suffixes Prometheus appends to a Histogram's own series.
SERIES_SUFFIXES = ("_bucket", "_sum", "_count")


def _dashboard() -> Dict:
    """Return the parsed dashboard."""
    with DASHBOARD.open(encoding="utf-8") as handle:
        return json.load(handle)


def _panels() -> List[Dict]:
    """Return the panels of the dashboard."""
    return _dashboard()["panels"]


def _cells(panel: Dict) -> Set[Tuple[int, int]]:
    """Return the grid cells one panel occupies."""
    position = panel.get("gridPos") or {}
    return {
        (row, column)
        for row in range(
            int(position.get("y", 0)),
            int(position.get("y", 0)) + int(position.get("h", 1)),
        )
        for column in range(
            int(position.get("x", 0)),
            int(position.get("x", 0)) + int(position.get("w", 1)),
        )
    }


def _registered_metrics() -> Set[str]:
    """Return every metric name the router registers, read from the source."""
    root = Path(__file__).resolve().parents[2]
    names: Set[str] = set()
    for relative in METRIC_SOURCES:
        text = (root / relative).read_text(encoding="utf-8")
        names.update(
            name
            for name in re.findall(r'Counter\(\s*"([^"]+)"', text)
            + re.findall(r'Gauge\(\s*"([^"]+)"', text)
            + re.findall(r'Histogram\(\s*"([^"]+)"', text)
        )
    return names


@pytest.fixture(scope="module")
def dashboard() -> Dict:
    """The dashboard, parsed once for the whole module."""
    return _dashboard()


class TestTheFileIsAFile:
    """It has to be JSON before it has to be a dashboard."""

    def test_it_exists(self):
        assert DASHBOARD.is_file(), DASHBOARD

    def test_it_parses(self):
        """
        22 unclosed objects made this file unparseable and nothing noticed —
        this is the test that would have.
        """
        assert isinstance(_dashboard(), dict)

    def test_it_has_a_title_and_panels(self):
        data = _dashboard()
        assert data.get("title")
        assert data["panels"]

    def test_panel_ids_are_unique(self):
        ids = [panel.get("id") for panel in _panels()]
        assert len(ids) == len(set(ids)), "a panel id is reused"


class TestTheGridDoesNotCollide:
    """Every cell of the 24‑column grid belongs to at most one panel."""

    def test_no_two_panels_overlap(self):
        owner: Dict[Tuple[int, int], object] = {}
        clashes = []
        for panel in _panels():
            for cell in _cells(panel):
                if cell in owner:
                    clashes.append((cell, owner[cell], panel.get("id")))
                else:
                    owner[cell] = panel.get("id")
        assert not clashes, f"overlapping panels: {clashes[:5]}"

    def test_panels_stay_inside_the_grid(self):
        for panel in _panels():
            position = panel.get("gridPos") or {}
            assert int(position.get("x", 0)) + int(position.get("w", 1)) <= 24
            assert int(position.get("w", 1)) > 0
            assert int(position.get("h", 1)) > 0

    def test_a_row_precedes_its_panels(self):
        """A row panel is a header, so the first chart sits under one."""
        rows = [panel for panel in _panels() if panel.get("type") == "row"]
        assert rows, "no row panels at all"
        charts = [
            panel
            for panel in _panels()
            if panel.get("targets") and panel.get("type") != "row"
        ]
        assert charts, "no chart panels at all"
        assert min(int(r["gridPos"]["y"]) for r in rows) < min(
            int(p["gridPos"]["y"]) for p in charts
        )


class TestTheQueries:
    """A query has to name a metric the router registers."""

    def test_every_metric_is_registered(self):
        registered = _registered_metrics()
        unknown = set()
        for panel in _panels():
            for target in panel.get("targets") or []:
                expr = str(target.get("expr") or "")
                for name in re.findall(r"\b([a-z][a-z0-9_]{6,})\b", expr):
                    if name.startswith(("llm_router_", "key_budget_")):
                        base = next(
                            (
                                name[: -len(suffix)]
                                for suffix in SERIES_SUFFIXES
                                if name.endswith(suffix)
                            ),
                            name,
                        )
                        if base not in registered:
                            unknown.add(name)
        assert not unknown, f"panels ask for metrics nobody emits: {sorted(unknown)}"

    def test_the_dashboard_asks_for_the_cost(self):
        """
        The cost counter is the reason the row exists — a dashboard that has
        tokens and no money is the state this file was in.
        """
        exprs = " ".join(
            str(target.get("expr") or "")
            for panel in _panels()
            for target in panel.get("targets") or []
        )
        assert "llm_router_cost_usd_total" in exprs
        assert "key_budget_usage_tokens" in exprs
        assert "key_budget_usage_cost_usd" in exprs

    def test_every_panel_has_a_title_and_a_datasource(self):
        for panel in _panels():
            if panel.get("type") == "row":
                assert panel.get("title"), "a row without a title"
                continue
            if panel.get("type") == "text":
                continue  # the intro block, which is a title of its own
            assert panel.get("title"), f"panel {panel.get('id')} has no title"
            assert (panel.get("datasource") or {}).get(
                "uid"
            ), f"panel {panel.get('id')} has no data source"
