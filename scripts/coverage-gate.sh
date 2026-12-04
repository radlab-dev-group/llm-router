#!/usr/bin/env bash
#
# Coverage ratchet.
#
# CI measures the combined coverage of the three shipped packages once per run
# (.github/workflows/coverage.yml, all three test suites in one pytest process).
# The TOTAL percentage is compared against a committed floor in
# scripts/lint-baselines.txt (COVERAGE_TOTAL=NN) - the same ratchet idea as the
# static-analysis gate: coverage may only ever grow, so the floor can only ever
# be raised, and any commit that drops the total fails the build.
#
# The floor is intentionally conservative: it is the measured total on the day
# the gate was introduced, not a target.  Raise it deliberately after real
# coverage work:
#
#     edit COVERAGE_TOTAL in scripts/lint-baselines.txt, commit it with the tests
#
# Deliberately not overridable from the environment: an env knob is a knob a
# green build will eventually be reached with.
#
# Usage:
#   scripts/coverage-gate.sh          check the total against the floor
#
# The gate reads the total from the `coverage report` of the data file written
# by the pytest step (COVERAGE_FILE, default .coverage), so it must run in the
# same job, after the tests.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

BASELINE_FILE="scripts/lint-baselines.txt"
[ -f "$BASELINE_FILE" ] || { echo "::error::$BASELINE_FILE is missing" >&2; exit 1; }

floor="$(grep -E '^COVERAGE_TOTAL=' "$BASELINE_FILE" | tail -n1 | cut -d= -f2)"
case "${floor:-}" in '' | *[!0-9]*)
  echo "::error::COVERAGE_TOTAL missing from $BASELINE_FILE or not an integer" >&2
  exit 1
  ;;
esac

# `coverage report --precision 0` prints the combined total over the sources
# configured in pyproject.toml ([tool.coverage.run]).
command -v coverage >/dev/null 2>&1 || {
  echo "::error::'coverage' is not on PATH - run this in the CI job that" \
       "installed requirements-dev.txt, right after the pytest step." >&2
  exit 1
}
# `|| total=""`: with `set -e` a failed command substitution would abort the
# script before the friendly "no TOTAL" error below could be printed.
total="$(coverage report --precision 0 2>/dev/null | awk '/^TOTAL/ {print $NF}')" || total=""
case "${total:-}" in
  '' ) echo "::error::'coverage report' produced no TOTAL - was the coverage" \
            "data file (\$COVERAGE_FILE, default .coverage) written by the" \
            "pytest step in this directory?" >&2
       exit 1 ;;
esac
total="${total%\%}"

printf 'Coverage total: %s%%  (floor: %s%%)\n' "$total" "$floor"

if [ "$total" -lt "$floor" ]; then
  echo "::error::combined coverage $total% dropped below the committed floor $floor%" >&2
  echo "::error::either the change removed coverage (add tests) or the floor must be reviewed" >&2
  exit 1
fi
echo "Coverage is at or above the floor."
