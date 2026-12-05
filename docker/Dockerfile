FROM python:3.14-slim-trixie

ARG version=prod
ENV ENABLE_LLM_API=true
ENV ENABLE_LLM_WEB=false

LABEL authors="RadLab"
LABEL version=$version

ENV LLM_ROUTER_MINIMUM=1
# Debug mode forces the log level to DEBUG and is really verbose.  Baked in as off so
# an image started with no environment at all never logs request details; a
# deployment that wants it passes LLM_ROUTER_IN_DEBUG=1, which overrides this.
ENV LLM_ROUTER_IN_DEBUG=0

# Runtime packages only.  The launch script shells out to nothing else, and the
# dev/ops tooling that used to be installed here (vim, htop, git, cron, jq,
# gettext for envsubst) is never called - supervisord left the image in ea9d263
# and its package stayed behind.  `curl` is kept to probe a running container.
# GPG-backed audit storage (llm_router_api/core/auditor/log_storage/gpg.py) needs
# the `gpg` binary, which python-gnupg shells out to; add `gnupg` to this list
# when building an image for a deployment that encrypts audit logs.
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# .dockerignore trims the context: the repository is not copied wholesale.
COPY . /srv/llm-router
WORKDIR /srv/llm-router

ARG USER_ID=5000
ARG GROUP_ID=5000
RUN groupadd -g ${GROUP_ID} llm-router && \
    useradd -m -u ${USER_ID} -g llm-router -d /home/llm-router llm-router && \
    chown -R llm-router:llm-router /srv

# `-c requirements.lock` pins every dependency to the version set resolved by
# scripts/generate-lock.sh, so an image built today and one built next month are
# the same image; the package metadata (setup.py) stays loose for library
# consumers.  `.[api]` installs this package along with the API extra, so the bare
# `pip install .` that used to run in front of it only duplicated the work.  The
# in-tree build leaves `build/` and `*.egg-info` behind; dropping them in the same
# layer keeps them out of the image entirely.  The repository lives on a CIFS
# share, where `COPY` drops the executable bit (and `chmod +x` is refused by the
# mount), so re-assert it for the CMD.
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir -c requirements.lock ".[api]" && \
    rm -rf build *.egg-info && \
    chmod +x run-rest-api-gunicorn.sh

USER llm-router

CMD ["./run-rest-api-gunicorn.sh"]
