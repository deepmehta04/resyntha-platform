"""FastAPI dependency-injection helpers for database sessions.

Provides ``get_db`` — an async generator that yields a SQLAlchemy
``Session`` and ensures it is always closed after the request
completes.
"""

from collections.abc import AsyncIterator

from sqlalchemy.orm import Session

from app.database.session import SessionLocal


async def get_db() -> AsyncIterator[Session]:
    """Yield a database session for the request lifetime.

    The session is a unit of work for the whole request: it is committed
    when the handler completes successfully and rolled back if it raises.
    Repositories/services that only ``flush()`` therefore still persist
    their changes; services that already commit explicitly are unaffected
    (the teardown commit is then a no-op).

    Usage in a route handler::

        @router.get("/items")
        async def list_items(db: Session = Depends(get_db)):
            ...
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
