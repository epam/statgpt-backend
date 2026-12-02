############################
# Builder stage
############################
FROM python:3.13-alpine AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_PROGRESS_BAR=off \
    PIP_ROOT_USER_ACTION=ignore \
    APP_HOME=/home/app

RUN pip install --upgrade pip && pip install poetry==2.2.1

WORKDIR $APP_HOME

# Install dependencies first to leverage Docker layer caching
COPY pyproject.toml poetry.lock poetry.toml ./
RUN poetry install --no-interaction --no-ansi --no-cache --no-root \
  --no-directory --only main

# Copy source code and install the project
COPY ./alembic.ini $APP_HOME/alembic.ini
COPY ./statgpt/admin $APP_HOME/statgpt/admin
COPY ./statgpt/common $APP_HOME/statgpt/common
RUN poetry install --no-interaction --no-ansi --no-cache --no-root --only main

############################
# Runtime stage
############################
FROM python:3.13-alpine AS server

# Security patches (consolidated into single layer)
# CVE-2023-52425 (libexpat), CVE-2025-6965 (sqlite-libs), libcrypto3/libssl3
# CVE-2026-40200 (musl)
# CVE-2026-53612/53613/53614/76642/78408/78409/78410 (libuuid/util-linux)
# CVE-2026-140044 (busybox, busybox-binsh, ssl_client)
RUN apk update && apk upgrade --no-cache \
    libcrypto3 libssl3 libexpat sqlite-libs zlib musl musl-utils \
  && apk add --no-cache --upgrade "libuuid>=2.42.3-r1" \
    "busybox>=1.37.0-r32" "busybox-binsh>=1.37.0-r32" "ssl_client>=1.37.0-r32" \
  && apk add --no-cache ca-certificates \
  && update-ca-certificates \
  && rm -rf /var/cache/apk/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    APP_HOME=/home/app \
    WEB_CONCURRENCY=1 \
    PYDANTIC_V2=True

WORKDIR $APP_HOME

# Create non-root user and copy built application
RUN adduser -u 1001 --disabled-password --gecos "" appuser
COPY --chown=appuser --from=builder $APP_HOME .

# The service runs from the prebuilt venv and never invokes pip/venv at runtime,
# and the venv does not expose system site-packages. The base image installs only
# pip there, so it is wiped wholesale together with the pip wheel bundled in ensurepip:
# that clears pip's CVEs and those of its vendored deps (e.g. msgpack). Do not install
# into the system interpreter, it gets emptied here. setuptools in the venv comes from
# poetry.lock.
RUN rm -rf /usr/local/lib/python3.13/ensurepip \
           /usr/local/lib/python3.13/site-packages/* \
           /usr/local/bin/pip* \
 && rm -rf /home/app/.venv/lib/python3.13/site-packages/pip \
           /home/app/.venv/lib/python3.13/site-packages/pip-*.dist-info \
           /home/app/.venv/bin/pip*

COPY --chmod=755 ./docker/scripts/admin_docker_entrypoint.sh /docker_entrypoint.sh

EXPOSE 8000

USER appuser

HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=6 \
  CMD wget -q --spider -T 3 http://localhost:8000/health || exit 1

ARG GIT_COMMIT
ENV GIT_COMMIT=$GIT_COMMIT

ENTRYPOINT ["/docker_entrypoint.sh"]
