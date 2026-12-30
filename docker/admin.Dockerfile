############################
# Builder stage
############################
FROM python:3.11-alpine AS builder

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

# CVE-2026-23949 (jaraco.context vendored in setuptools), CVE-2026-24049 (wheel vendored in setuptools),
# CVE-2026-59890 (setuptools sdist MANIFEST.in exclusion bypass), GHSA-xmj3-9gf7-h52w (setuptools Windows path escape)
RUN .venv/bin/pip install "setuptools==84.2.1" "wheel==0.46.2"

############################
# Runtime stage
############################
FROM python:3.11-alpine AS server

# Security patches (consolidated into single layer)
# CVE-2023-52425 (libexpat), CVE-2025-6965 (sqlite-libs), libcrypto3/libssl3
# CVE-2026-40200 (musl)
# CVE-2026-53612/53613/53614/76642/78408/78409/78410 (libuuid/util-linux)
# CVE-2026-40355/40356/71199/71200/107364/107708/107778/107884/111423/112314-112323/118380/119079 (krb5-libs)
# CVE-2026-140044/124747/38753/38755, CVE-2025-60876 (busybox, busybox-binsh, ssl_client)
RUN apk update && apk upgrade --no-cache \
    libcrypto3 libssl3 libexpat sqlite-libs zlib musl musl-utils \
  && apk add --no-cache --upgrade "libuuid>=2.42.3-r1" "krb5-libs>=1.22.3-r0" \
    "busybox>=1.38.0-r13" "busybox-binsh>=1.38.0-r13" "ssl_client>=1.38.0-r13" \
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
# pip/setuptools/wheel there, so it is wiped wholesale: that clears their CVEs plus
# the ones from their vendored/bundled deps (pip's msgpack, setuptools' wheel and
# jaraco.context). Do not install into the system interpreter, it gets emptied here.
# The venv keeps its own pinned & patched setuptools/wheel.
RUN rm -rf /usr/local/lib/python3.11/ensurepip \
           /usr/local/lib/python3.11/site-packages/* \
           /usr/local/bin/pip* /usr/local/bin/wheel \
 && rm -rf /home/app/.venv/lib/python3.11/site-packages/pip \
           /home/app/.venv/lib/python3.11/site-packages/pip-*.dist-info \
           /home/app/.venv/bin/pip*

COPY --chmod=755 ./docker/scripts/admin_docker_entrypoint.sh /docker_entrypoint.sh

EXPOSE 8000

USER appuser

HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=6 \
  CMD wget -q --spider -T 3 http://localhost:8000/health || exit 1

ARG GIT_COMMIT
ENV GIT_COMMIT=$GIT_COMMIT

ENTRYPOINT ["/docker_entrypoint.sh"]
