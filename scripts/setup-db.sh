#!/usr/bin/env bash
# =============================================================================
# setup-db.sh — Idempotent local PostgreSQL bootstrap for Resyntha.
#
# Creates the same role and database that docker-compose.yml declares, so a
# fresh developer can run the app locally without manually creating DB users.
#
# Docker (docker-compose.yml):
#   POSTGRES_USER=postgres  POSTGRES_PASSWORD=postgres  POSTGRES_DB=resyntha
#
# This script mirrors those values (overridable via env) against the locally
# installed PostgreSQL. Safe to run multiple times.
#
# Usage:
#   ./scripts/setup-db.sh
#   POSTGRES_USER=foo POSTGRES_PASSWORD=bar POSTGRES_DB=baz ./scripts/setup-db.sh
#
# Prerequisites:
#   - PostgreSQL installed and running locally
#     macOS:  brew install postgresql@16 && brew services start postgresql@16
#     Ubuntu: sudo apt install postgresql && sudo systemctl start postgresql
# =============================================================================

set -euo pipefail

# --- Configuration (defaults mirror docker-compose.yml) ----------------------
POSTGRES_USER="${POSTGRES_USER:-postgres}"
POSTGRES_PASSWORD="${POSTGRES_PASSWORD:-postgres}"
POSTGRES_DB="${POSTGRES_DB:-resyntha}"

# --- Locate psql -------------------------------------------------------------
PSQL="$(command -v psql || true)"
if [[ -z "${PSQL}" ]]; then
  echo "ERROR: 'psql' not found on PATH." >&2
  echo "  macOS:  brew install postgresql@16" >&2
  echo "  Ubuntu: sudo apt install postgresql" >&2
  exit 1
fi

# --- Ensure the server is reachable ------------------------------------------
if ! pg_isready -q 2>/dev/null; then
  echo "ERROR: PostgreSQL is not running." >&2
  echo "  macOS:  brew services start postgresql@16" >&2
  echo "  Ubuntu: sudo systemctl start postgresql" >&2
  exit 1
fi

# --- Determine how to connect as a superuser ----------------------------------
# Try connecting as the current OS user first (Homebrew default superuser).
# Fall back to sudo -u postgres (Debian/Ubuntu default superuser).
run_psql() {
  if psql -d postgres -Atqc "SELECT 1" >/dev/null 2>&1; then
    psql -d postgres "$@"
  else
    sudo -u postgres psql -d postgres "$@"
  fi
}

# --- Ensure the role exists ---------------------------------------------------
echo "==> Ensuring role '${POSTGRES_USER}' exists..."
role_exists="$(run_psql -Atqc "SELECT 1 FROM pg_roles WHERE rolname = '${POSTGRES_USER}'" || true)"
if [[ "${role_exists}" != "1" ]]; then
  echo "==> Creating role '${POSTGRES_USER}'..."
  run_psql -qc "CREATE ROLE \"${POSTGRES_USER}\" LOGIN SUPERUSER PASSWORD '${POSTGRES_PASSWORD}';"
else
  echo "==> Role '${POSTGRES_USER}' already exists; ensuring password/login..."
  run_psql -qc "ALTER ROLE \"${POSTGRES_USER}\" WITH LOGIN SUPERUSER PASSWORD '${POSTGRES_PASSWORD}';"
fi

# --- Ensure the database exists ------------------------------------------------
echo "==> Ensuring database '${POSTGRES_DB}' exists..."
db_exists="$(run_psql -Atqc "SELECT 1 FROM pg_database WHERE datname = '${POSTGRES_DB}'" || true)"
if [[ "${db_exists}" != "1" ]]; then
  echo "==> Creating database '${POSTGRES_DB}'..."
  run_psql -qc "CREATE DATABASE \"${POSTGRES_DB}\" OWNER \"${POSTGRES_USER}\";"
else
  echo "==> Database '${POSTGRES_DB}' already exists."
fi

echo
echo "==> Done."
echo "    Role:       ${POSTGRES_USER}"
echo "    Database:   ${POSTGRES_DB}"
echo "    DATABASE_URL: postgresql+psycopg://${POSTGRES_USER}:${POSTGRES_PASSWORD}@localhost:5432/${POSTGRES_DB}"
