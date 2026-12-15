#!/usr/bin/env bash
#
# Rewrites the Helm chart's `appVersion` from `.version`, the single source of
# truth.  Chart.yaml is what users install and the Deployment falls back to
# `.Chart.AppVersion` for the image tag, so a stale appVersion silently serves
# a stale image; it must equal `.version`.
#
# The `version-consistency` workflow runs this on branch and pull-request runs
# and commits the fix back onto the branch, so a version bump never has to
# remember the chart.  On tag pushes no commit is made (a commit made after a
# tag exists is not *in* the tag): there the strict comparison in
# `version-consistency.sh` is the gate, and drift means a human fixed the
# sources apart.
#
# Usage:
#   scripts/version-sync.sh          rewrite Chart.yaml from .version
#   scripts/version-sync.sh --check  report drift without writing, exit 1
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

CHART="helm_charts/llm-router/Chart.yaml"
MODE="${1:-write}"

VERSION="$(tr -d '[:space:]' < .version)"
if [[ ! "$VERSION" =~ ^[0-9]+(\.[0-9]+)*$ ]]; then
  echo "::error::.version must hold a plain dotted version, got '$VERSION'"
  exit 1
fi

current="$(grep -E '^[[:space:]]*appVersion:' "$CHART" \
  | head -n1 | sed -E "s/^[[:space:]]*appVersion:[[:space:]]*//; s/[\"']//g")"

if [[ "$current" == "$VERSION" ]]; then
  echo "appVersion already $VERSION - in sync."
  exit 0
fi

echo "chart appVersion '$current' -> .version '$VERSION'"
if [[ "$MODE" == "--check" ]]; then
  exit 1
fi

sed -i -E "s|^([[:space:]]*appVersion:[[:space:]]*).*|\1\"$VERSION\"|" "$CHART"
echo "$CHART rewritten."
