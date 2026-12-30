# Docker Deployment

## Quick Start

```bash
docker compose up --build
```

This starts:
| Service     | Port     | Notes                          |
|-------------|----------|--------------------------------|
| PostgreSQL  | `:5432`  | Persistent volume (`pgvector`) |
| Redis       | `:6379`  | Persistent volume              |
| Migrate     | —        | One-shot `alembic upgrade head`|
| Backend     | `:8000`  | FastAPI + Uvicorn (waits for `migrate`) |
| Worker      | —        | ARQ background worker (waits for `migrate`) |
| Frontend    | `:80`    | Nginx serving SPA + API proxy  |

Open [http://localhost](http://localhost) for the application.  
View API docs at [http://localhost:8000/api/v1/docs](http://localhost:8000/api/v1/docs).

## Architecture

```
Browser ──► Nginx (:80) ──► /api/* ──► Backend (:8000)
                │                        │
                │                        ├── PostgreSQL (:5432)
                │                        └── Redis (:6379)
                │
                └── SPA (static files)
                                    Worker (ARQ) ──► Redis
```

Services are connected through a shared `resyntha` bridge network.
Data volumes (`postgres_data`, `redis_data`) persist across restarts.

## Multi-stage Builds

### Backend (`backend/Dockerfile`)

| Stage    | Base              | Purpose                              |
|----------|-------------------|--------------------------------------|
| `builder`| `python:3.12-slim`| Install build deps, pinned packages (`constraints.txt`), CPU-only PyTorch when `INSTALL_EMBEDDINGS=true`, and `app/` wheel |
| `runtime`| `python:3.12-slim`| Minimal runtime with `/venv`, `alembic/`, and `entrypoint.sh` |

- Runs as non-root `appuser` (uid 1000)
- `INSTALL_EMBEDDINGS=true` (default) uses PyTorch CPU wheels (`https://download.pytorch.org/whl/cpu`) with no CUDA/Triton packages; set `--build-arg INSTALL_EMBEDDINGS=false` and `EMBEDDING_PROVIDER=none` for lean API-only builds
- `RUN_MIGRATIONS_ON_STARTUP=false` (default): migrations run via the dedicated `migrate` Compose service or pre-deploy hook; set `true` only on single-instance deployments without pre-deploy support
- Healthcheck: `GET /api/v1/live` every 30s

### Frontend (`frontend/Dockerfile`)

| Stage    | Base                | Purpose                          |
|----------|---------------------|----------------------------------|
| `builder`| `node:22-alpine`    | `npm ci` + `npm run build`       |
| `runtime`| `nginx:alpine`      | Serves built assets via nginx    |

- `VITE_API_URL` build arg: baked into the bundle at build time. The Compose base build passes `/api/v1` for same-origin access through the nginx proxy. Do **not** leave it empty — axios would use `baseURL=""`, producing requests like `GET /investigations`, which nginx serves as SPA HTML instead of proxying to the backend. Use a full origin (e.g. `http://localhost:8000/api/v1`) only when bypassing the proxy.
- Custom `nginx.conf` handles SPA routing and proxies `/api/` to the backend service

## Environment Files

| File                           | Used By              | Purpose                           |
|--------------------------------|----------------------|-----------------------------------|
| `backend/.env.docker`          | docker-compose (base)  | Default Docker environment (backend + worker) |
| `backend/.env.development`     | docker-compose.override.yml | Dev container environment |
| `backend/.env.production.example` | Manual copy       | Production template               |
| `backend/.env.testing`         | *(unused)*           | Not loaded by the app or tests    |

Override any value by setting it in your shell or creating a `docker-compose.override.yml`.

## Commands

```bash
# Build and start all services
docker compose up --build

# Start in detached mode
docker compose up --build -d

# View logs
docker compose logs -f

# Run migrations
docker compose exec backend alembic upgrade head

# Run tests (pytest is NOT installed in the image — run them on the host
# with `cd backend && python -m pytest`, or rebuild with dev extras)
docker compose exec backend python -m pytest

# Run a shell in the backend container
docker compose exec backend bash

# Stop all services
docker compose down

# Stop and remove volumes (destroys data)
docker compose down -v

# Rebuild a single service
docker compose build backend
```

## Development Mode

The `docker-compose.override.yml` is loaded automatically when present.
It enables:

- **Backend**: `--reload` for hot-reload on code changes, mounts `app/` and `alembic/`
- **Frontend**: Sets `VITE_API_URL` to `http://localhost:8000/api/v1` for direct API access during dev
- **Worker**: `--watch` for auto-reload

To use the dev overrides with a different env file:

```bash
docker compose -f docker-compose.yml -f my-override.yml up --build
```

## Production Checklist

1. Generate a secure `SECRET_KEY`: `openssl rand -hex 32`
2. Set `ENVIRONMENT=production` and `DEBUG=false`
3. Set strong `POSTGRES_PASSWORD`
4. Update `CORS_ORIGINS` to your domain
5. Update `TRUSTED_HOSTS` to your domain
6. Set `LOG_FORMAT=json` for structured logging
7. Disable docs: `OPENAPI_ENABLED=false`, `DOCS_ENABLED=false`, `REDOC_ENABLED=false`
8. Add `GROQ_API_KEY` (or `OPENAI_API_KEY`)
9. Use managed PostgreSQL and Redis for production (set `DATABASE_URL` and `REDIS_URL`)
10. Configure a reverse proxy (e.g., Caddy, Traefik, or cloud LB) for TLS termination

## Troubleshooting

### Backend fails to start

Check logs: `docker compose logs backend`

Common causes:
- PostgreSQL not ready yet (container waits 60s by default)
- Missing `GROQ_API_KEY` (LLM health check fails but app still starts)
- Port 8000 already in use

### Frontend shows blank page

Check browser console for CORS errors or 404 on API calls.
If `VITE_API_URL` is set, ensure it points to the correct backend URL.
If empty, ensure nginx proxy is working: `curl http://localhost/api/v1/health`

### Worker not processing jobs

Check logs: `docker compose logs worker`
Ensure Redis is accessible: `docker compose exec redis redis-cli ping`
