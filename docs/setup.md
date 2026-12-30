# Setup Guide

## Prerequisites

- **Python** >= 3.12
- **Node.js** >= 22.13 (LTS `22.13+`, `24.x`, or `>=26.0`)
- **PostgreSQL** >= 15
- **Redis** >= 7
- **Docker** (optional, for containerized setup)

---

## Local Setup

### 1. Clone the Repository

```bash
git clone https://github.com/anomalyco/resyntha.git
cd resyntha
```

### 2. Backend Setup

```bash
cd backend

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install dependencies (including dev)
pip install -e ".[dev]"

# Create environment file
cp .env.example .env
```

### 3. Database Setup

Local PostgreSQL does not auto-create the `postgres` role or `resyntha`
database that the default config expects. The setup script bootstraps both
idempotently:

```bash
./scripts/setup-db.sh
```

This mirrors what `docker-compose.yml` provides in containers: it creates
the `postgres` role (login superuser, password `postgres`) and the
`resyntha` database owned by it. Override via `POSTGRES_USER`,
`POSTGRES_PASSWORD`, and `POSTGRES_DB` env vars if you prefer different
values (then update `DATABASE_URL` to match).

If you would rather provision the database manually:

```sql
CREATE USER postgres WITH PASSWORD 'postgres' SUPERUSER LOGIN;
CREATE DATABASE resyntha OWNER postgres;
```

Then apply migrations:

```bash
cd backend
alembic upgrade head
```

### 4. Redis Setup

```bash
# macOS
brew install redis && brew services start redis

# Ubuntu/Debian
sudo apt install redis-server && sudo systemctl start redis

# Docker
docker run -d -p 6379:6379 redis:7-alpine
```

### 5. Frontend Setup

```bash
cd frontend
npm install
```

---

## Docker Setup

The simplest way to start all services:

```bash
docker compose up --build
```

See [docs/deployment/docker.md](deployment/docker.md) for detailed Docker instructions.

---

## Configuration

Edit `backend/.env` with your settings. Required variables:

| Variable | Description |
|----------|-------------|
| `GROQ_API_KEY` | API key for LLM provider (Groq) |
| `SECRET_KEY` | Secret for HMAC signing (min 32 chars in production) |
| `DATABASE_URL` | PostgreSQL connection string |
| `REDIS_URL` | Redis connection string |

See [docs/environment.md](environment.md) for the complete variable reference.

---

## Verification

Start the backend:

```bash
cd backend
uvicorn app.main:app --reload
```

Open [http://localhost:8000/api/v1/health](http://localhost:8000/api/v1/health) — returns `{"status": "healthy", ...}` (application, version, environment, uptime). For dependency readiness use [http://localhost:8000/api/v1/ready](http://localhost:8000/api/v1/ready).

Start the frontend:

```bash
cd frontend
npm run dev
```

Open [http://localhost:5173](http://localhost:5173) — the application should load.

Run the tests:

```bash
# Backend
cd backend && python -m pytest

# Frontend
cd frontend && npx vitest run
```

---

## Next Steps

- [Development Guide](development.md) — commit conventions, adding modules, testing
- [API Reference](api.md) — full endpoint documentation
- [Architecture](architecture.md) — pipeline engine, copilot, intelligence engine
- [Troubleshooting](troubleshooting.md) — common issues and solutions
