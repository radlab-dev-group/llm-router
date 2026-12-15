#!/usr/bin/env bash
#
# Single source of truth for the release version (`.version`) enforced in CI:
# the git tag, the Helm chart `appVersion` and the PyPI version (read from
# `.version` by `setup.py`/`pypi.yml`) must all agree with it.
#
# On tag pushes (`vX.Y.Z`) every source is compared against the tag; on
# branch/PR runs only the tag-less sources are compared with each other, so an
# in-flight version bump that is not tagged yet never blocks a PR.
#
# The chart's `image.tag` is checked as well: values.yaml is *not* a Go
# template, so a `{{ .Chart.AppVersion }}` literal there reaches the Deployment
# verbatim and every default install lands in ImagePullBackOff.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

CHART="helm_charts/llm-router/Chart.yaml"
VALUES="helm_charts/llm-router/values.yaml"

VERSION="$(tr -d '[:space:]' < .version)"
if [[ ! "$VERSION" =~ ^[0-9]+(\.[0-9]+)*$ ]]; then
  echo "::error::.version must hold a plain dotted version, got '$VERSION'"
  exit 1
fi
echo ".version:         $VERSION"

APP_VERSION="$(grep -E '^[[:space:]]*appVersion:' "$CHART" \
  | head -n1 | sed -E "s/^[[:space:]]*appVersion:[[:space:]]*//; s/[\"']//g")"
echo "chart appVersion: $APP_VERSION"

fail=0

if [[ "${GITHUB_REF_NAME:-}" == v* ]]; then
  TAG="${GITHUB_REF_NAME#v}"
  echo "git tag:          $TAG"
  if [[ "$TAG" != "$VERSION" ]]; then
    echo "::error::git tag '$TAG' != .version '$VERSION'"
    fail=1
  fi
else
  echo "git tag:          (not a tag run - tag comparison skipped)"
fi

if [[ "$APP_VERSION" != "$VERSION" ]]; then
  echo "::error::Helm appVersion '$APP_VERSION' ($CHART) != .version '$VERSION'"
  fail=1
fi

IMAGE_TAG="$(grep -E '^[[:space:]]*tag:' "$VALUES" \
  | head -n1 | sed -E 's/^[[:space:]]*tag:[[:space:]]*//' | tr -d "\"'")"
if [[ "$IMAGE_TAG" == *'{{'* ]]; then
  echo "::error::$VALUES image.tag is '$IMAGE_TAG' - a rendered-template placeholder." \
       "values.yaml is not a Go template, so it reaches the Deployment verbatim" \
       "(ImagePullBackOff on a default install). Leave it empty; the Deployment" \
       "falls back to .Chart.AppVersion via '| default'."
  fail=1
fi

if [[ "$fail" -ne 0 ]]; then
  echo "::error::Version sources are out of sync - scripts/version-sync.sh " \
       "rewrites the chart appVersion from .version (the workflow runs it on" \
       "branch and PR runs), or bump .version, the git tag and" \
       "$CHART appVersion together."
  exit 1
fi
echo "All version sources are consistent."
