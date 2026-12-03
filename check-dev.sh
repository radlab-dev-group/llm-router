#!/bin/bash
#
# Local mirror of what CI checks. The tools below run unpinned and report
# everything; CI (`.github/workflows/lint.yml`) instead enforces them as a
# ratchet over `scripts/lint-baselines.txt`:
#
#     bash scripts/lint-gate.sh mypy | pylint | bandit
#
# Use `--update <tool>` after paying debt down, never to get a build green.

black .

flake8 . --exclude="*/tests/*"

pylint ./llm_router_api --ignore=tests
pylint ./llm_router_cli --ignore=tests
pylint ./llm_router_lib --ignore=tests

mypy ./llm_router_api --exclude=tests
mypy ./llm_router_cli --exclude=tests
mypy ./llm_router_lib --exclude=tests

bandit -r llm_router_api --exclude llm_router_api/tests
bandit -r llm_router_cli --exclude llm_router_cli/tests
bandit -r llm_router_lib --exclude llm_router_lib/tests


pytest llm_router_api/tests
pytest llm_router_lib/tests
pytest llm_router_cli/tests
