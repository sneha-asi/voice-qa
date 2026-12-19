"""Alembic migration environment — async SQLAlchemy (aiomysql / aiosqlite).

This environment
  * makes the ``api`` package importable (src layout) so ``Base.metadata`` and
    the ORM enums are available as the autogenerate target,
  * reads the connection string from ``DATABASE_URL`` (never from a committed
    file — secrets stay in the environment), and
  * runs migrations through an async engine via ``connection.run_sync`` so the
    same MySQL driver the app uses (aiomysql) works here too. SQLite+aiosqlite
    is supported for tests.

We deliberately do NOT call ``logging.config.fileConfig`` here: the app installs
its own JSON logging and fileConfig would clobber the root handler when
migrations run inside the test process.
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from alembic import context

# --- make the application package importable (backend/src) --------------
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from api.db.models import Base  # noqa: E402  (import after sys.path tweak)

# Alembic Config object — provides access to values in alembic.ini.
config = context.config

# Target metadata for 'autogenerate' support.
target_metadata = Base.metadata


def _database_url() -> str:
    """Connection string from the environment (same as the app uses).

    Falls back to a local default for offline/dev so ``alembic`` never crashes
    purely because the var is unset; real deploys always set DATABASE_URL.
    """
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        url = "mysql+aiomysql://root:@localhost/voice_qa"
    return url


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (emit SQL without a DB connection)."""
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def _do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def _run_async_migrations() -> None:
    """Open an async engine and drive migrations through run_sync."""
    connectable = create_async_engine(_database_url(), poolclass=pool.NullPool)
    async with connectable.connect() as connection:
        await connection.run_sync(_do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(_run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
