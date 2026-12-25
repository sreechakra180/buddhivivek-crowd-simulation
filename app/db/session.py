from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import Session
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.config import settings

# Lazy engine singletons — created on first use, not at import time
_async_engine = None
_async_session_factory = None
_sync_engine = None
_sync_session_factory = None


def _get_async_engine():
    global _async_engine
    if _async_engine is None:
        _async_engine = create_async_engine(settings.DATABASE_URL, echo=False)
    return _async_engine


def _get_sync_engine():
    global _sync_engine
    if _sync_engine is None:
        sync_url = settings.DATABASE_URL.replace("+asyncpg", "")
        _sync_engine = create_engine(sync_url, echo=False)
    return _sync_engine


async def get_async_session() -> AsyncSession:
    """Dependency for FastAPI routes."""
    global _async_session_factory
    if _async_session_factory is None:
        _async_session_factory = async_sessionmaker(
            _get_async_engine(), class_=AsyncSession, expire_on_commit=False
        )
    async with _async_session_factory() as session:
        yield session


def get_sync_session() -> Session:
    """Get a synchronous session for Celery tasks and benchmark code."""
    global _sync_session_factory
    if _sync_session_factory is None:
        _sync_session_factory = sessionmaker(bind=_get_sync_engine())
    return _sync_session_factory()
