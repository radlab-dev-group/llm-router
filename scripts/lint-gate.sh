#!/usr/bin/env bash
#
# Static-analysis ratchet for mypy / pylint / bandit.
#
# All three checkers are configured in this repo (`mypy.ini` strict, `.pylintrc`,
# `[tool.bandit]` in `pyproject.toml`) but nothing ran them, so nothing stopped
# the debt from growing.  Turning them on as a hard gate is not realistic
# either - the code starts hundreds of mypy errors behind - so this is a
# ratchet: every tool/package pair has a baseline in `scripts/lint-baselines.txt`
# and the build fails only when a package reports *more* findings than its
# baseline.  New violations break the build, old ones stay visible and can only
# shrink.
#
# Usage:
#   scripts/lint-gate.sh <tool>            check mypy | pylint | bandit
#   scripts/lint-gate.sh all               check the three tools
#   scripts/lint-gate.sh --update [tool]   record the current counts as baseline
#
# The reference environment is the CI job (`.github/workflows/lint.yml`): Ubuntu,
# the workflow's Python, full dependencies installed.  When a tool upgrade
# legitimately moves the counts, run `--update` and commit the diff.
#
# A Python built without `_sqlite3` cannot use mypy's default cache; point the
# ratchet at another cache with `MYPY_EXTRA_ARGS="--no-sqlite-cache"`.
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

BASELINE_FILE="scripts/lint-baselines.txt"
PACKAGES=(llm_router_api llm_router_lib llm_router_cli)

# Workflow commands keep the CI log folded per package; locally they would only
# add noise, so they are emitted on GitHub runners only.
group_start() { [ -n "${GITHUB_ACTIONS:-}" ] && echo "::group::$*" || true; }
group_end() { [ -n "${GITHUB_ACTIONS:-}" ] && echo "::endgroup::" || true; }

die() {
  echo "::error::$*"
  exit 1
}

# Counters print a finding count on stdout and return 2 when the tool itself
# failed: a broken checker must never look like a clean bill of health.
count_mypy() {
  local package="$1" out
  out="$(mypy --config-file mypy.ini ${MYPY_EXTRA_ARGS:-} "./$package" --exclude tests 2>&1)" || true
  if ! grep -qE '^(Success: |Found [0-9]+ error)' <<< "$out"; then
    printf '%s\n' "$out"
    return 2
  fi
  # grep exits 1 when it found nothing, which is a count of zero, not a failure.
  grep -c ': error:' <<< "$out" || true
}

count_pylint() {
  local package="$1" out
  out="$(pylint "./$package" --ignore=tests 2>&1)" || true
  if ! grep -q 'Your code has been rated at' <<< "$out"; then
    printf '%s\n' "$out"
    return 2
  fi
  grep -cE '^[^ ]+\.py:[0-9]+:[0-9]+: [CRWE][0-9]{4}:' <<< "$out" || true
}

count_bandit() {
  local package="$1" out
  # `-c pyproject.toml` on purpose: `[tool.bandit]` is where this repo configures
  # bandit, and bandit does not read it without being told.
  out="$(bandit -r "$package" --exclude "$package/tests" -c pyproject.toml -f json -q 2>&1)" || true
  printf '%s' "$out" | python3 -c '
import json, sys

package = sys.argv[1]
payload = sys.stdin.read()
start = payload.find("{")
if start < 0:
    sys.stderr.write("[%s] bandit produced no JSON:\n%s\n" % (package, payload[:400]))
    raise SystemExit(2)
try:
    report = json.loads(payload[start:])
except json.JSONDecodeError as exc:
    sys.stderr.write("[%s] unreadable bandit report: %s\n" % (package, exc))
    raise SystemExit(2)
print(len(report.get("results", [])))
' "$package"
}

count_findings() {
  "count_$1" "$2"
}

baseline_key() { printf '%s_%s' "$(tr '[:lower:]' '[:upper:]' <<< "$1")" "$2"; }

read_baseline() {
  grep -E "^$(baseline_key "$1" "$2")=" "$BASELINE_FILE" | tail -n1 | cut -d= -f2
}

[ -f "$BASELINE_FILE" ] || die "$BASELINE_FILE is missing"

mode="check"
if [ "${1:-}" = "--update" ]; then
  mode="update"
  shift
fi

tools=("${@:-}")
if [ -z "${tools[0]}" ] || [ "${tools[0]}" = "all" ]; then
  tools=(mypy pylint bandit)
fi
for tool in "${tools[@]}"; do
  case "$tool" in
    mypy | pylint | bandit) ;;
    *)
      echo "usage: ${BASH_SOURCE[0]} [--update] <mypy|pylint|bandit|all>" >&2
      exit 64
      ;;
  esac
done

rows=()
failures=0

for tool in "${tools[@]}"; do
  for package in "${PACKAGES[@]}"; do
    key="$(baseline_key "$tool" "$package")"
    group_start "$tool / $package"
    count="$(count_findings "$tool" "$package")"
    status=$?
    group_end
    if [ "$status" -ne 0 ]; then
      printf '%s\n' "$count"
      die "$tool could not check $package (exit $status): the checker failed, not the code"
    fi
    case "$count" in '' | *[!0-9]*) die "$tool returned no count for $package" ;; esac

    if [ "$mode" = "update" ]; then
      printf '%-34s %s (recorded)\n' "$key" "$count"
      rows+=("$key=$count")
      continue
    fi

    baseline="$(read_baseline "$tool" "$package")"
    [ -n "$baseline" ] || die "no baseline entry for $key in $BASELINE_FILE"

    if [ "$count" -gt "$baseline" ]; then
      failures=$((failures + 1))
      echo "::error::$package: $tool found $count finding(s); baseline allows $baseline."
      echo "           Fix the $((count - baseline)) new one(s) - do not raise the baseline to get green."
      echo "           Reproduce with: bash scripts/lint-gate.sh $tool"
      rows+=("$key|$count|$baseline|FAIL")
    elif [ "$count" -lt "$baseline" ]; then
      echo "$package: $tool found $count, $((baseline - count)) below the baseline ($baseline)."
      echo "           Bank the improvement: bash scripts/lint-gate.sh --update $tool"
      rows+=("$key|$count|$baseline|improved")
    else
      echo "$package: $tool found $count (at baseline)."
      rows+=("$key|$count|$baseline|ok")
    fi
  done
done

if [ "$mode" = "update" ]; then
  tmp="$(mktemp)"
  grep -E '^#' "$BASELINE_FILE" > "$tmp" || true
  # Keep the entries of the tools that took part in neither this run nor the update.
  # Keys look like MYPY_llm_router_api, so the value part is lowercase too.
  keys=("${rows[@]%=*}")
  while IFS= read -r line; do
    key="${line%%=*}"
    printf '%s\n' "${keys[@]}" | grep -qxF "$key" || printf '%s\n' "$line" >> "$tmp"
  done < <(grep -E '^[A-Z][A-Za-z0-9_]*=' "$BASELINE_FILE" || true)
  printf '%s\n' "${rows[@]}" | sort >> "$tmp"
  mv "$tmp" "$BASELINE_FILE"
  echo "Baselines rewritten in $BASELINE_FILE - review the diff before committing."
  exit 0
fi

if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  {
    echo "### Static analysis"
    echo
    echo '| check | findings | baseline | status |'
    echo '|---|---|---|---|'
    for row in "${rows[@]}"; do
      IFS='|' read -r key count baseline result <<< "$row"
      printf '| %s | %s | %s | %s |\n' "$key" "$count" "$baseline" "$result"
    done
  } >> "$GITHUB_STEP_SUMMARY"
fi

if [ "$failures" -ne 0 ]; then
  echo "Static-analysis ratchet: $failures check(s) above their baseline."
  exit 1
fi
echo "Static-analysis ratchet: all checks within their baselines."
