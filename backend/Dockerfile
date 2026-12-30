FROM python:3.12-slim AS builder

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG INSTALL_EMBEDDINGS=true

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

COPY pyproject.toml constraints.txt ./

RUN python -m venv /venv
ENV PATH="/venv/bin:$PATH"

# Install pinned third-party dependencies in a cached layer before copying app source.
# When INSTALL_EMBEDDINGS=true, use the PyTorch CPU index + constraints so Linux builds
# resolve CPU-only torch without pulling CUDA or Triton runtime packages.
RUN pip install --no-cache-dir --upgrade "pip>=26.0" && \
    python -c "import tomllib; data = tomllib.load(open('pyproject.toml', 'rb')); extras = list(data['project']['dependencies']) + (list(data['project']['optional-dependencies']['embeddings']) if '${INSTALL_EMBEDDINGS}' == 'true' else []); open('/tmp/deps.txt', 'w').write('\n'.join(extras) + '\n')" && \
    if [ "${INSTALL_EMBEDDINGS}" = "true" ]; then \
        pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -c constraints.txt -r /tmp/deps.txt; \
    else \
        pip install --no-cache-dir -c constraints.txt -r /tmp/deps.txt; \
    fi && \
    rm -f /tmp/deps.txt

COPY app ./app

# Build and install the resyntha package (containing app/*) with all dependencies already resolved.
RUN pip install --no-cache-dir --no-deps "." && \
    pip check

FROM python:3.12-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN addgroup --system --gid 1000 appuser && \
    adduser --system --uid 1000 --gid 1000 appuser

COPY --from=builder /venv /venv

WORKDIR /app

COPY alembic.ini ./
COPY alembic ./alembic
COPY scripts/entrypoint.sh /usr/local/bin/resyntha-entrypoint
RUN chmod +x /usr/local/bin/resyntha-entrypoint && \
    chown -R appuser:appuser /app

ENV PATH="/venv/bin:$PATH" \
    HOME=/tmp \
    HF_HOME=/tmp/hf_home \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    RUN_MIGRATIONS_ON_STARTUP=false

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/live')"

ENTRYPOINT ["/usr/local/bin/resyntha-entrypoint"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "127.0.0.1,::1"]
