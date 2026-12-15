#!/usr/bin/env bash
#
# Build the Docker image, start it, and probe the endpoints that answer
# without any model or provider behind them.  A broken Dockerfile used to be
# caught only by the release build, because the image was never *run* before
# being pushed; this starts one on every PR.
#
# The probes need no models-config beyond the one baked into the image:
# /health and /api/ping answer from the app itself, /v1/models reads the
# bundled config.  A failing probe dumps the container log before teardown.
#
# Usage:
#   scripts/container-smoke.sh                 build, run, probe, clean up
#   IMAGE=llm-router:other PORT=18081 scripts/container-smoke.sh
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

IMAGE="${IMAGE:-llm-router:smoke}"
PORT="${PORT:-18080}"
CONTAINER="llm-router-smoke"
PROBE_BUDGET_SECONDS=90

docker build -q -t "$IMAGE" -f docker/Dockerfile --build-arg version=smoke .

docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
docker run -d --name "$CONTAINER" -p "${PORT}:8080" "$IMAGE" >/dev/null

trap 'docker rm -f "$CONTAINER" >/dev/null 2>&1 || true' EXIT

fail() {
  echo "::error::$*"
  echo "----- container log -----"
  docker logs "$CONTAINER" 2>&1 | tail -n 40 || true
  echo "-------------------------"
  exit 1
}

probe() {
  # probe <path> <expected substring>
  local path="$1" expect="$2" body waited=0
  while :; do
    if body="$(curl -fsS --max-time 5 "http://localhost:${PORT}${path}" 2>/dev/null)"; then
      [[ "$body" == *"$expect"* ]] && { echo "ok  ${path}"; return 0; }
      fail "${path} answered but without '${expect}': ${body}"
    fi
    (( waited >= PROBE_BUDGET_SECONDS )) && fail "${path} never answered"
    sleep 3
    waited=$((waited + 3))
  done
}

probe "/health" "healthy"
probe "/api/ping" "pong"
probe "/v1/models" '"object":"model"'

echo "Container smoke: all probes answered."
