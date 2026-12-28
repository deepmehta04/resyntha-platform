# Backend Quick Start

## 1. Create Virtual Environment

```bash
cd backend

python3 -m venv .venv
```

---

## 2. Activate Virtual Environment

### macOS / Linux

```bash
source .venv/bin/activate
```

### Windows

```powershell
.venv\Scripts\activate
```

---

## 3. Upgrade pip

```bash
python -m pip install --upgrade pip
```

---

## 4. Install Project Dependencies

Dependencies are declared in `pyproject.toml` (there are no `requirements*.txt` files). Install editable with the dev extras:

```bash
pip install -e ".[dev]"
```

---

## 5. Verify Environment

```bash
which python

python --version

pip --version

which arq

pip show arq

pip show pydantic
```

Expected:

- python → .venv/bin/python
- arq → .venv/bin/arq

---

## 6. Run Backend

```bash
uvicorn app.main:app --reload
```

---

## 7. Run Worker

```bash
arq app.workers.worker.WorkerSettings
```

or

```bash
python -m arq app.workers.worker.WorkerSettings
```

---

## 8. Run Tests

```bash
pytest
```

---

## 9. Run Linter

```bash
ruff check .
```

---

## 10. Run Formatter

```bash
ruff format .
```

---

## 11. Run Type Checking

```bash
mypy app
```

---

## 12. Redis

Start Redis before running the worker. Compose commands run from the
**repository root** (where `docker-compose.yml` lives), not from `backend/`.

### Docker

```bash
docker compose up -d redis
```

Verify (via the container — a host `redis-cli` is not required):

```bash
docker exec resyntha-redis redis-cli ping
```

Expected:

```
PONG
```

---

## 13. Start Complete Development Stack

From the repository root:

```bash
docker compose up
```

or

```bash
docker compose up --build
```