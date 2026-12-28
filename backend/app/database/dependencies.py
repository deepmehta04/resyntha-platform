"""FastAPI dependency-injection helpers for database sessions.

Provides ``get_db`` — a synchronous generator that yields a SQLAlchemy
``Session`` and ensures it is always closed after the request
completes.  Because it is a synchronous generator, FastAPI executes its
setup/teardown in AnyIO's worker threadpool rather than blocking the
asyncio event loop.

For ``async def`` routes (such as ``@cached`` endpoints), use
``run_with_scoped_service`` so each cache-miss DB unit of work opens,
commits/rolls back, and closes its own ``Session`` entirely inside a
single worker thread without sharing a session across ``await`` points.
"""

import asyncio
from collections.abc import Callable, Iterator
from typing import Any

from fastapi import Request
from sqlalchemy.orm import Session

from app.database.session import SessionLocal, session_scope


def get_db() -> Iterator[Session]:
    """Yield a database session for the request lifetime.

    The session is a unit of work for the whole request: it is committed
    when the handler completes successfully and rolled back if it raises.
    Repositories/services that only ``flush()`` therefore still persist
    their changes; services that already commit explicitly are unaffected
    (the teardown commit is then a no-op).

    Usage in a route handler::

        @router.get("/items")
        def list_items(db: Session = Depends(get_db)):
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


async def run_with_scoped_service[TService, TResult](
    request: Request | None,
    dep_key: Callable[..., TService],
    service_factory: Callable[[Session], TService],
    work: Callable[[TService], TResult],
) -> TResult:
    """Execute ``work`` in a worker thread with a thread-owned ``Session``.

    If ``dep_key`` has a FastAPI ``dependency_overrides`` entry (e.g. in
    unit tests), invoke that override inside the worker thread; otherwise
    open a fresh ``session_scope()`` inside the same worker thread so the
    session is never shared across ``await`` boundaries or cancelled
    coroutines.
    """
    override: Callable[..., Any] | None = None
    if request is not None:
        app = request.scope.get("app")
        overrides = getattr(app, "dependency_overrides", None)
        if isinstance(overrides, dict):
            override = overrides.get(dep_key)

    def _run() -> TResult:
        if override is not None:
            return work(override())
        with session_scope() as db:
            return work(service_factory(db))

    return await asyncio.to_thread(_run)
