# ADR-0004: Production Runtime, Dependency Reproducibility, and Packaging Hardening

- **Status:** Accepted
- **Date:** 2026-12-30
- **Supersedes / Complements:** ADR-0001, ADR-0002, ADR-0003

## Context

Inspection of Resyntha's Render build and container setup revealed five production readiness gaps before Phase 3 work begins:

1. **Unintended GPU/CUDA bloat (~3.5–5 GB) in Linux builds:** `pyproject.toml` listed `sentence-transformers` unconditionally, causing PyPI `torch` on `platform_system == "Linux"` to install `cuda-toolkit`, `nvidia-cublas`, `nvidia-cudnn-cu13`, `nvidia-nccl-cu13`, `nvidia-cusparse`, `nvidia-cusolver`, and `triton`. Resyntha runs local CPU inference (`all-MiniLM-L6-v2`) only for optional Copilot semantic embeddings and does not use NVIDIA GPUs or Hugging Face remote Inference APIs.
2. **Incomplete application wheel (`1215 bytes`):** `backend/Dockerfile` ran `pip install "."` in the `builder` stage before copying `app/`, producing a metadata-only wheel and relying on `WORKDIR=/app` and `COPY . .` in `runtime`.
3. **Unpinned transitive dependencies:** `pyproject.toml` left nearly all production dependencies unpinned, causing potential drift across Render, CI (`ubuntu-latest`), and local Python 3.12 environments.
4. **Startup migration races and missing schema readiness checks:** `backend/Dockerfile` executed `alembic upgrade head` in every API container's `CMD` while `docker-compose.yml` launched `worker` concurrently with `backend`. Meanwhile `/api/v1/ready` verified `SELECT 1` without checking whether Alembic migrations were actually applied or bounding probe latency.
5. **Silent frontend production fallback:** `frontend/src/lib/env.ts` defaulted unset production `VITE_API_URL` builds to `"PENDING_BACKEND_URL"`.

## Decisions

### 1. Optional `[embeddings]` Extra + CPU-Only Linux PyTorch + Lazy Import

- Move `sentence-transformers` to `[project.optional-dependencies].embeddings` (included in `dev`).
- In `SentenceTransformerProvider` (`app/modules/copilot/embeddings/local.py`), import `sentence_transformers` lazily inside `_get_model()` rather than at module import time. Support `EMBEDDING_PROVIDER=none` with `NullEmbeddingProvider` for lean API-only builds (`INSTALL_EMBEDDINGS=false`) while keeping `EMBEDDING_PROVIDER=local` as the default (`INSTALL_EMBEDDINGS=true`) using PyTorch's CPU wheel index (`https://download.pytorch.org/whl/cpu`, `torch==2.16.0+cpu; platform_system == "Linux"`).
- **Trade-off:** Default containers preserve local semantic embeddings without GPU/CUDA packages; operators can opt out completely for minimal-memory web pods by disabling `INSTALL_EMBEDDINGS` and setting `EMBEDDING_PROVIDER=none` (relying on `InvestigationRetriever` heuristic fallback).

### 2. Reproducible Python 3.12 Constraints (`backend/constraints.txt`)

- Commit `backend/constraints.txt` pinning exact Python 3.12 core, `[embeddings]` (with platform markers for CPU `torch`), and `[dev]` versions, consumed consistently via `-c constraints.txt` by `backend/Dockerfile`, `.github/workflows/backend.yml`, and `.github/workflows/quality.yml`, verified via `pip check`.
- **Standardization:** Align CI on Python `3.12` matching `.python-version` and Docker `python:3.12-slim`.

### 3. Self-Contained Application Wheel (`resyntha`)

- Preserve dependency layer caching in `backend/Dockerfile` by installing pinned dependencies from `pyproject.toml` + `constraints.txt` before copying `app/`, then copying `app/` and running `pip install --no-cache-dir --no-deps "."`.
- Copy only runtime migration assets (`alembic.ini`, `alembic/`) and `scripts/entrypoint.sh` into the final runtime image, avoiding accidental packaging of tests, caches, local virtualenvs, or `.env` files.

### 4. Decoupled Migrations & Schema-Aware Readiness Probes

- Add `migrate` one-shot service in `docker-compose.yml` running `alembic upgrade head` after `postgres` healthy and gated before `backend` and `worker` startup (`condition: service_completed_successfully`).
- Default `RUN_MIGRATIONS_ON_STARTUP=false` in `backend/scripts/entrypoint.sh` so multi-replica API containers do not race DDL, while still supporting opt-in `RUN_MIGRATIONS_ON_STARTUP=true` on single-instance deployments without Pre-Deploy hooks.
- Add `check_database_schema()` checking `alembic_version` against Alembic heads into `/api/v1/ready` (`components["schema"]`), bound DB and Redis health checks by `HEALTH_CHECK_TIMEOUT_SECONDS` (`8.0s`), and keep `/api/v1/live` and `/api/v1/health` completely independent of external LLM/HF services.

### 5. Fail-Closed Frontend Environment Validation

- Replace `"PENDING_BACKEND_URL"` in `frontend/src/lib/env.ts` with `resolveApiUrl()`, which rejects missing, placeholder, malformed, or cross-origin `localhost` API URLs in production while permitting `/api/v1` reverse-proxy paths and HTTPS origins.
- Set `ARG VITE_API_URL="/api/v1"` + build-time assertion in `frontend/Dockerfile` and pass `VITE_API_URL=/api/v1` in `.github/workflows/frontend.yml`.

## Consequences

- **Positive:** Reduced Linux image size from `12.9 GB` to `2.16 GB` (`cpu-default`) or `529 MB` (`lean`), eliminated broken `1215-byte` empty wheels, verified Compose `migrate` ordering and failed-migration gating, fixed missing `/nonexistent` Hugging Face cache home by defaulting `HOME=/tmp` and `HF_HOME=/tmp/hf_home`, verified `/api/v1/ready` `503` isolation under DB/Redis outages without impacting `/live`, and prevented relative `/api/v1` misconfiguration on Vercel.
- **Render Sizing Constraint:** Measured peak RSS for `cpu-default` (`557.4 MB`) exceeds `512 MB` Starter instances; `512 MB` Render services must run `lean` (`INSTALL_EMBEDDINGS=false`, `EMBEDDING_PROVIDER=none`), while `cpu-default` requires `>= 2 GB` RAM.
- **Architecture Note:** Docker image sizes and builds were measured on `Docker Desktop 29.8.2` (`linux/arm64`); `linux/amd64` Render build sizes should be logged on first deploy.
