"""Async SQLAlchemy sessions for the schema managed by Alembic."""
import logging
import os

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

logger = logging.getLogger(__name__)

_DATABASE_URL = os.getenv("DATABASE_URL", "")
if not _DATABASE_URL:
    logger.warning("DATABASE_URL not set — using local MySQL defaults")
    _DATABASE_URL = "mysql+aiomysql://root:@localhost/voice_qa"


engine = create_async_engine(
    _DATABASE_URL,
    echo=False,
    hide_parameters=True,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
    autocommit=False,
)


async def get_db_session() -> AsyncSession:
    """FastAPI dependency — yields an async DB session, rolls back on error."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def init_db() -> None:
    """Startup hook — schema is managed by Alembic, so this no longer auto-creates.

    Kept for FastAPI lifespan compatibility (``api.main`` awaits it on startup)
    and as the place for any lightweight readiness logging. Tables are created
    and versioned by Alembic migrations (``alembic upgrade head``), which run
    before the app process starts.
    """
    logger.info("Schema managed by Alembic migrations — skipping startup auto-create")
