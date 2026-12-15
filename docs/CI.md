# CI/CD

What runs on a pull request, what runs on a release tag, and how to reproduce
both locally. Every statement below describes the workflows in
`.github/workflows/` — when in doubt, the workflow file wins.

---

## Entry points

| Workflow | File | Trigger | Runs |
|---|---|---|---|
| **Tests** | `.github/workflows/test.yml` | `pull_request`, `push` to `main` | `tests` + `coverage` + `lint` + `version-consistency` + `container-smoke` |
| **Build (Docker + PyPI)** | `.github/workflows/build.yml` | `push` of any tag | the same four gates, then `docker` and `pypi` (both `needs` all four) |

A tag push therefore re-runs every PR check before publishing anything: an
image or a PyPI release cannot be produced from a commit that would fail its own
pull request.

Concurrency: `Tests` cancels superseded runs of the same ref (pull requests
only — a push to `main` is never cancelled). `Build` never cancels, and the two
publish jobs are serialised by their own groups (`docker-push`, `pypi-publish`)
so `latest` and the version sequence cannot end up pointing at an older build.

## Jobs

### Tests (`_Reusable Test Suite` — `tests.yml`)

Matrix of **3 suites × 5 interpreters**: `api` (`llm_router_api/tests`),
`lib` (`llm_router_lib/tests`), `cli` (`llm_router_cli/tests`) against Python
3.10, 3.11, 3.12, 3.13 and 3.14. Each cell runs
`pytest <suite> -q -p no:cacheprovider`.

`setup.py` promises `>=3.10`, so the older interpreters are checked — and the
promise is what gates the branch: the *oldest* supported interpreter (3.10) has
`gating: true`, because it is the one that breaks first and silently. A matrix
entry with `gating: false` reports failure without blocking
(`continue-on-error`).

The manual smoke scripts under `examples/integration/` are **not** part of this:
they require a live router.  The `container-smoke` job below starts one, but
nothing drives those scripts against it — they remain the natural next step
for the image test.

### Coverage (`_Coverage` — `coverage.yml`)

One pytest process over all three suites with `--cov`, so the reported total is
the union of the three packages rather than three per-package figures that hide
code only one suite exercises. The console report goes to the job log,
`coverage.xml` is uploaded as the `coverage` artifact (14 days, uploaded even
when the gate fails), and `scripts/coverage-gate.sh` compares the total against
the committed floor.

Coverage of code that runs in a **child process** (the CLI daemon, gunicorn
workers) is not measured: no `COVERAGE_PROCESS_START` / `coverage combine`
plumbing is configured, so the floor covers in-process execution only.

### Lint (`_Lint` — `lint.yml`)

- `black --check --diff .` over the whole tree (no exclusions beyond
  `pyproject.toml`). This is a hard gate: the tree must be formatted.
- `static-analysis`: a `mypy | pylint | bandit` matrix, each enforced through
  `scripts/lint-gate.sh` (see the ratchet below).
- `helm`: `helm lint` + `helm template` over the chart, plus one assertion
  that ties the rendering to the version source: the rendered Deployment must
  pull `quay.io/radlab/llm-router:<.version>`. The chart had no validation
  job, which is how chart regressions reached `main` before.

### Version consistency (`_Version Consistency` — `version-consistency.yml`)

`scripts/version-consistency.sh` enforces the single source of truth: `.version`
must equal the Helm chart's `appVersion`, and on a tag push also the git tag. It
additionally rejects a Helm `image.tag` that contains a `{{ … }}` placeholder,
because `values.yaml` is not a Go template and such a value reaches the
Deployment verbatim (`ImagePullBackOff` on a default install).

On branch and pull-request runs the workflow first runs
`scripts/version-sync.sh`, which rewrites `appVersion` from `.version` and
commits the fix back onto the branch, so a version bump never has to remember
the chart — the gate finds the drift and the bot pays it. On tag pushes
nothing is committed (a commit made after a tag exists is not *in* the tag), so
the comparison stays strict there and drift fails the release.

### Container smoke (`_Container Smoke` — `container-smoke.yml`)

`scripts/container-smoke.sh` builds the Docker image, starts it and probes
`/health`, `/api/ping` and `/v1/models` — the endpoints that answer without
any model or provider behind them.  Before this job the image was built but
never *run* before being pushed, so a broken `Dockerfile` was caught by the
release build only.  A failing probe dumps the container log before teardown.

### Docker and PyPI (`docker.yml`, `pypi.yml`)

Both run on the self-hosted `builder` runner label, both re-run the test suite
first (input `run-tests`, default `true`), and both validate their credentials
before doing any work, so a missing secret fails loudly instead of pushing a
half-finished artifact.

- **Docker**: builds `docker/Dockerfile` and pushes
  `quay.io/radlab/llm-router:<tag>` plus `:latest`.
- **PyPI**: version read from `.version`, built with `build` + `twine` inside a
  throwaway venv (keeps build deps out of the runner's `~/.local`), then
  `twine check` and `twine upload`.

## The ratchet: what "green" means

`scripts/lint-baselines.txt` holds one number per tool and package. A package
may report **at most** that many findings, so a new violation fails the build
while existing debt stays visible and can only shrink:

```
BANDIT_llm_router_api=10   BANDIT_llm_router_cli=17   BANDIT_llm_router_lib=0
MYPY_llm_router_api=580    MYPY_llm_router_cli=99     MYPY_llm_router_lib=0
PYLINT_llm_router_api=10   PYLINT_llm_router_cli=2    PYLINT_llm_router_lib=0
COVERAGE_TOTAL=87
```

Banking progress is explicit, never automatic:

```bash
bash scripts/lint-gate.sh --update mypy     # record a lower count after cleanup
# coverage: raise COVERAGE_TOTAL in scripts/lint-baselines.txt, in the commit
#           that adds the tests
```

Two rules follow from this design:

- **Never raise a findings baseline** (or lower `COVERAGE_TOTAL`) to make a build
  green. The baseline is a debt ceiling, not a dial.
- Findings may only shrink; coverage may only grow. Same ratchet, opposite
  direction, which is why `COVERAGE_TOTAL` lives in the same file but behaves
  the other way round. It is deliberately not overridable from the environment.

A checker that crashes counts as a failure, not as a clean result: `lint-gate.sh`
distinguishes "tool reported N findings" from "tool did not run".

Counts exclude tests (`--exclude tests` / `--ignore=tests`) and use the repo's
own configuration: `mypy.ini` (strict), `.pylintrc`, and `[tool.bandit]` in
`pyproject.toml` — the gate (and `check-dev.sh`) pass `-c pyproject.toml`
explicitly, because bandit does not read that section on its own.

## Reproducing locally

```bash
pip install -e ".[api]" -r requirements-auth.txt -r requirements-dev.txt
bash check-dev.sh
```

`check-dev.sh` is the local mirror: `black`, `flake8`, `pylint` ×3, `mypy` ×3,
`bandit` ×3, then all three suites in one `pytest --cov` run and
`scripts/coverage-gate.sh`. Two differences from CI worth knowing:

- It runs the tools **unpinned and unfiltered** — every finding is printed, the
  ratchet is not applied. CI is the gate; locally you see the whole picture.
- It also runs `flake8` (config in `tox.ini`), which CI gates as a hard check:
  flake8 is the one linter whose code base is at zero findings, so every
  finding fails the build instead of being baselined.

If the release interpreter is not your local one, the closest single command to
the coverage job is:

```bash
pytest llm_router_api/tests llm_router_lib/tests llm_router_cli/tests \
  -q -p no:cacheprovider --cov --cov-report=term
```

## Secrets

| Secret | Used by | Purpose |
|---|---|---|
| `QUAY_USERNAME` / `QUAY_PASSWORD` | `docker.yml` | `docker login quay.io`, push |
| `PYPI_KEY` | `pypi.yml` | `twine upload` (`__token__` auth) |

All workflows request `permissions: contents: read` and nothing more. Called
workflows do not see the caller's secrets unless the caller passes them, which
is what `secrets: inherit` does for `docker` and `pypi` in `build.yml` — keep it
there when editing.
`version-consistency` is the one exception: it requests `contents: write` to
push its sync commit back onto the branch.
Its callers (`test.yml`, `build.yml`) grant that at the job level, because a
reusable workflow may not ask for more than the caller allows — and an
over-reaching request fails the *caller's* file validation, so one greedy job
used to take every other job down with it.

## Release flow

1. Bump **all** version sources together: `.version` and
   `helm_charts/llm-router/Chart.yaml` `appVersion` (the git tag arrives in
   step 3). Add the `CHANGELOG.md` row for the new version.
2. Commit, open and merge the pull request — `Tests` compares `.version` with
   `appVersion` and fails on drift.
3. Tag `vX.Y.Z` (the tag must match `.version`) and push it. `Build` runs the
   four gates and then publishes the image and the PyPI packages.

The chart half of step 1 is optional: on the pull request,
`version-consistency` rewrites `Chart.yaml` `appVersion` from `.version` and
commits it back, so bumping `.version` alone is enough before the merge. Step
3 stays strict — after the tag exists, no commit can repair drift anymore.

## Known gaps

Things that look like they should be in CI and are not. Listed so nobody assumes
coverage where there is none:

- **The example scripts still need a human.** The `container-smoke` job starts
  a live router, but nothing drives `examples/integration/smoke_*` against it;
  they are run by hand today.
- **No Helm validation.** No `helm lint` / `helm template` job, which is why the
  chart regressions reported in the code review (an unrendered `image.tag`
  template, an `appVersion` three releases behind) reached `main`.
  `version-consistency` now covers the version half of that, not the rendering.
- **No dependency review / Dependabot**, and no vulnerability scanner beyond
  `bandit` (which reads source, not the dependency tree).
- **No publish dry-run**: `twine upload` and `docker push` are the first time an
  artifact is exercised.
- **Subprocess coverage** is not collected (see the coverage job above).
