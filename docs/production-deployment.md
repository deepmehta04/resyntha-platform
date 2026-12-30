# Production Deployment Guide

This document describes the hardened production runtime, packaging, dependency management, migration ordering, health probes, and frontend-to-backend integration for Resyntha.

## Architecture Overview

```text
Browser (Vercel SPA or Nginx)
  │
  ├── HTTPS REST /api/v1/* ──────────────────► FastAPI API (Render / Docker :8000)
  └── POST .../copilot/chat/stream (SSE) ────►     ├── PostgreSQL + pgvector (Neon)
                                                   └── Redis (ARQ queue + cache)
                                                            ▲
                                                            │
                                               ARQ Worker (WorkerSettings)
                                                   ├── Literature retrieval & LLM calls
                                                   └── Optional local embeddings ([embeddings])
```

## 1. Python Packaging and Wheel Verification

- `backend/pyproject.toml` declares `app*` as the installable Python package and excludes `alembic*` and `tests*` from the Python distribution wheel.
- `backend/Dockerfile` copies `pyproject.toml` and `backend/constraints.txt`, installs pinned third-party dependencies in a cached Docker layer, then copies `app/` and installs `resyntha` cleanly into `/venv` (`pip install --no-cache-dir --no-deps .`).
- The runtime stage copies only `/venv`, `alembic.ini`, `alembic/`, and `scripts/entrypoint.sh` into `/app` and runs as non-root `appuser` (`uid=1000`). Working-directory fallback (`COPY . .`) is removed so `tests/`, caches, `.venv*`, and `.env*` never enter the production image.
- Before pushing or deploying, packaging can be verified outside the repository root:

```bash
cd backend
python -m pip wheel --no-deps --no-build-isolation -w /tmp/dist .
python -m zipfile -l /tmp/dist/resyntha-*.whl
```

## 2. Dependency Management & ML/CUDA Optimization

### Why Render Previously Pulled CUDA & Triton

`sentence-transformers` (now under `[project.optional-dependencies].embeddings`) declares `torch>=2.2`, `transformers`, and `huggingface_hub`. On Linux x86_64, PyPI `torch` pulls NVIDIA CUDA and Triton runtime wheels (`cuda-toolkit`, `nvidia-cublas`, `nvidia-cudnn-cu13`, `nvidia-nccl-cu13`, `nvidia-cusparse`, `nvidia-cusolver`, `triton`) via `platform_system == "Linux"` markers. Resyntha only uses Hugging Face locally via `SentenceTransformerProvider` (`all-MiniLM-L6-v2`), never remote Hugging Face Inference APIs.

### Hardened Dependency Layout

- **Core runtime** (`pip install -c constraints.txt .`): FastAPI, Uvicorn, SQLAlchemy, Alembic, `psycopg[binary]`, Pydantic v2, Redis, ARQ, Groq, LangGraph `1.3.6`, `langchain-core` `1.9.8`, pgvector, `numpy`, `httpx`, `structlog` (no PyTorch or CUDA).
- **Local embeddings** (`pip install --extra-index-url https://download.pytorch.org/whl/cpu -c constraints.txt ".[embeddings]"`): installs `sentence-transformers` with CPU-only `torch==2.16.0+cpu` on Linux (`platform_system == "Linux"` in `backend/constraints.txt`), excluding all CUDA/Triton packages.
- **Lazy import & lean API mode**: `SentenceTransformerProvider` imports `sentence_transformers` lazily on first embed invocation rather than at module import time. When deploying an API container without ML weights, build with `--build-arg INSTALL_EMBEDDINGS=false` and set `EMBEDDING_PROVIDER=none`; Copilot retrieval cleanly falls back to `InvestigationRetriever` (`heuristic`).
- **Measured Docker builds (Docker Desktop 29.8.2 / `linux/arm64`):**
  - Pre-hardening baseline (`resyntha-backend:latest` prior to this branch): `12.9 GB` (`12,890,150,816 bytes`)
  - Hardened CPU-default image (`INSTALL_EMBEDDINGS=true`): `2.16 GB` (`2,160,886,224 bytes`), cold build `445s`; cold `all-MiniLM-L6-v2` load+embed `39.92s` (`557.4 MB` peak RSS `VmHWM`), warm cache restart `1.34s` (`539.3 MB` peak RSS `VmHWM`); cache defaults cleanly to `HF_HOME=/tmp/hf_home`
  - Hardened lean image (`INSTALL_EMBEDDINGS=false`): `529 MB` (`529,193,099 bytes`), build `74s`
- **Render instance guidance:** `resyntha-backend:cpu-default` consumes `424.4 MB` RSS on ML module import alone and `557.4 MB` peak RSS during `all-MiniLM-L6-v2` inference, exceeding Render's `512 MB` Free/Starter RAM limit. Use `resyntha-backend:lean` (`INSTALL_EMBEDDINGS=false`, `EMBEDDING_PROVIDER=none`) for `512 MB` Render services, or provision `>= 2 GB` RAM (Render Standard) for `cpu-default`.

## 3. Production Startup & Migration Ordering

Running migrations inside every API replica's startup command causes DDL races and allows workers to start against an unmigrated schema. Production deployments must separate schema migration from long-running API/worker startup:

1. **Drain or stop old workers** if deploying across incompatible execution schema revisions (legacy pre-Phase-2A workers do not enforce `owner_token` or `ownership_version`).
2. **Create a database backup or Neon recovery snapshot/branch.**
3. **Apply Alembic migrations once** before starting updated API or worker containers:
   - Render: configure a **Pre-Deploy Command** of `alembic upgrade head`. On single-instance starter setups without Pre-Deploy hooks, set `RUN_MIGRATIONS_ON_STARTUP=true` so `backend/scripts/entrypoint.sh` runs `alembic upgrade head` under `set -eu` (terminating the container on migration failure) before `exec uvicorn ...`.
   - Docker Compose: handled automatically by the dedicated `migrate` one-shot service; both `backend` and `worker` wait for `migrate` (`condition: service_completed_successfully`).
4. **Start the updated API** (`uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers ...`).
5. **Start the updated ARQ workers** (`arq app.workers.worker.WorkerSettings`).
6. **Verify `/api/v1/ready` returns HTTP `200`** with `schema`, `database`, `redis`, `llm`, `embedding`, and `worker` acceptable.
7. **Allow `recover_stale_executions_job`** (or invoke `recover_stale_executions_with_session`) to reconcile stale `RUNNING` or abandoned `PENDING` executions.
8. **Run a controlled smoke test** (`GET /api/v1/live`, `GET /api/v1/ready`, create investigation + trigger execution or copilot turn).

## 4. Health & Readiness Probe Contracts

| Endpoint | Checks | Purpose | Failure Behavior |
|---|---|---|---|
| `GET /api/v1/live` | None (process alive only) | Platform liveness probe | Never calls DB, Redis, Groq, or Hugging Face |
| `GET /api/v1/health` | Process uptime, version, environment | Diagnostic summary | Always returns `200 OK` when process responds |
| `GET /api/v1/ready` | `database` (`SELECT 1`), `schema` (Alembic head match), `redis` (`PING`), `llm` (key configured), `embedding` (provider configured & `sentence_transformers` importable when `local`), `worker` (Redis reachable) | Load-balancer / orchestrator readiness gate | Returns `503 Service Unavailable` on failure or `HEALTH_CHECK_TIMEOUT_SECONDS` (`8.0s`) timeout; never leaks tracebacks or secrets |

External Groq or Hugging Face outages do **not** fail `/api/v1/live`, `/api/v1/health`, or `/api/v1/ready`.

## 5. Frontend-to-Backend Production Contract (Vercel & Nginx)

- `frontend/src/lib/env.ts` validates `VITE_API_URL` via `resolveApiUrl()`:
  - **Fail-closed in production**: refuses missing values, the former `"PENDING_BACKEND_URL"` placeholder, malformed URLs, or `localhost` API targets when loaded from a public non-localhost origin.
  - **Reverse-proxy builds (Nginx / Docker)**: `frontend/Dockerfile` defaults `ARG VITE_API_URL=/api/v1` and verifies at build time that `VITE_API_URL` is non-empty and not `PENDING_BACKEND_URL`.
  - **Vercel builds**: `frontend/vercel.json` only serves the Vite SPA (`source: "/((?!api/).*)"`) and does **not** proxy `/api/v1/*` to a backend origin. You must configure an explicit absolute `VITE_API_URL=https://<your-backend-host>/api/v1` in Vercel Project Environment Variables (`resolveApiUrl()` rejects relative `/api/v1` on `*.vercel.app` hosts or when `VITE_DEPLOYMENT_TARGET=vercel`), and set backend `CORS_ORIGINS=https://<your-vercel-domain>` and `TRUSTED_HOSTS=<your-backend-host>`.
- **Timeouts across layers:**
  - PostgreSQL TCP/TLS connect (`connect_args.connect_timeout`): `5s` (`app/database/session.py`); PostgreSQL health-check transaction `SET LOCAL statement_timeout`: `5000ms` (`app/database/health.py`)
  - Redis connect & socket read (`socket_connect_timeout`, `socket_timeout`): `5.0s` (`app/infrastructure/redis/client.py`), with a single Redis `PING` shared between `redis` and `worker` checks in `check_readiness()`
  - Overall readiness deadline (`HEALTH_CHECK_TIMEOUT_SECONDS`): `8.0s` running the `database` -> `schema` branch and `redis` branch concurrently under one bounded deadline (accommodates Neon cold connection + schema checks measured at `5.92s`, returning `503` within `<= 8.0s` under combined dependency stalls without affecting `/api/v1/live`)
  - Docker container `HEALTHCHECK` timeout: `12s` (`backend/Dockerfile`, `docker-compose.yml`), exceeding `HEALTH_CHECK_TIMEOUT_SECONDS=8.0s` with `4s` headroom
  - General API timeout (`REQUEST_TIMEOUT_SECONDS`): `30.0s`; SSE idle watchdog (`STREAM_IDLE_TIMEOUT_SECONDS`): `120.0s` (Nginx `proxy_read_timeout 150s`); SSE overall deadline (`STREAM_OVERALL_TIMEOUT_SECONDS`): `300.0s`
- **SSE streaming (`POST /api/v1/investigations/{id}/copilot/chat/stream`)**:
  - Frontend sends `Authorization: Bearer <token>` explicitly in `fetch` headers when an auth token is present in `useAuthStore` and cancels response streams cleanly on HTTP error or `AbortController` abort.
  - Nginx disables proxy buffering/gzip (`proxy_buffering off; proxy_read_timeout 150s;`) above the backend `STREAM_IDLE_TIMEOUT_SECONDS=120` idle watchdog and `TimeoutMiddleware` `300s` overall cap.
  - **Render platform note**: Render's managed HTTP proxy enforces its own platform idle/request limits on long-lived responses; Copilot keeps SSE active with `StreamToken` / idle timeouts while background research executions run asynchronously via ARQ workers so research pipelines never rely on long-lived HTTP requests.
