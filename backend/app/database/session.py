"""SQLAlchemy engine and session factory.

Reads ``DATABASE_URL`` and pool tuning parameters from Settings.
Creates a single ``Engine`` with connection pooling and a
``sessionmaker``.  These are imported by the dependency injector
and by health-check routines.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings


def build_engine_kwargs(settings: Settings) -> dict[str, Any]:
    """Return dialect-appropriate keyword arguments for ``create_engine``."""
    url = settings.DATABASE_URL
    if url.startswith("sqlite"):
        return {
            "connect_args": {"check_same_thread": False},
            "pool_pre_ping": True,
        }
    return {
        "pool_size": settings.DB_POOL_SIZE,
        "max_overflow": settings.DB_MAX_OVERFLOW,
        "pool_timeout": settings.DB_POOL_TIMEOUT,
        "pool_recycle": settings.DB_POOL_RECYCLE,
        "pool_pre_ping": True,
        "connect_args": {"connect_timeout": 5},
    }


settings = get_settings()

engine = create_engine(
    settings.DATABASE_URL,
    **build_engine_kwargs(settings),
)

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
)


@contextmanager
def session_scope() -> Iterator[Session]:
    """Own a synchronous SQLAlchemy session for one complete unit of work."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
