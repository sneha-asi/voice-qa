"""Stamp an existing unversioned schema if needed, then apply pending migrations."""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import create_async_engine

logger = logging.getLogger("voice_qa.bootstrap")

# Alembic's bookkeeping table. Its *absence* (while app tables exist) is the
# legacy-auto-created signal. ``classify_db_state`` keys off "any non-version
# table", not a single named sentinel — see the note there for why.
_VERSION_TABLE = "alembic_version"

_STAMP = "stamp"
_OK = "ok"
_BASELINE_REVISION = "0001_initial"

# Substrings that identify a "relation/table already exists" failure across the
# drivers we run (MySQL error 1050 via pymysql/aiomysql; SQLite's textual
# "table ... already exists"), however SQLAlchemy has wrapped the original.
_ALREADY_EXISTS_MARKERS = ("already exists", "1050")


def _is_already_exists_error(exc: BaseException) -> bool:
    """True if ``exc`` (or anything in its cause chain) is "table already exists".

    Walks ``__cause__`` / ``__context__`` and also inspects SQLAlchemy's
    ``.orig`` (the wrapped DBAPI error) so the check is robust regardless of how
    deeply the driver error is nested.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        blob = str(cur)
        orig = getattr(cur, "orig", None)
        if orig is not None:
            blob = f"{blob} {orig}"
        blob = blob.lower()
        if any(marker in blob for marker in _ALREADY_EXISTS_MARKERS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False

# bootstrap.py lives at <root>/src/api/db/bootstrap.py, so <root> (which holds
# alembic.ini and alembic/) is three parents up. This resolves to /app in the
# container and backend/ in the repo — both correct, cwd-independent.
_ROOT = Path(__file__).resolve().parents[3]


def classify_db_state(table_names: set[str]) -> str:
    """Decide whether a database needs the 0001 baseline stamped before upgrade.

    The legacy shape — application tables present but no Alembic bookkeeping —
    is the only case that needs a stamp. Everything else (already versioned, or
    empty) is a normal ``alembic upgrade head``.

    Robustness note: we deliberately treat *any* non-bookkeeping table as the
    "app schema exists" signal rather than keying off a single sentinel table
    name. The original outage's residual bug was exactly this — in production
    the introspection surfaced a table set that did **not** include the chosen
    sentinel, so this returned ``"ok"``, the stamp was skipped, and ``upgrade
    head`` re-ran 0001 against tables that already existed. Any app table with
    no ``alembic_version`` is the legacy shape, so that is what we test.
    """
    has_version = _VERSION_TABLE in table_names
    has_app_schema = bool(table_names - {_VERSION_TABLE})
    return _STAMP if (has_app_schema and not has_version) else _OK


def _database_url() -> str:
    """Same resolution as the app session: DATABASE_URL, else a local fallback."""
    url = os.getenv("DATABASE_URL", "").strip()
    return url or "mysql+aiomysql://root:@localhost/voice_qa"


async def _async_table_names(url: str) -> set[str]:
    """Open a short-lived async engine and read the table names off the live DB."""
    engine = create_async_engine(url)
    try:
        async with engine.connect() as conn:
            return set(await conn.run_sync(lambda c: inspect(c).get_table_names()))
    finally:
        await engine.dispose()


def inspect_table_names(url: str | None = None) -> set[str]:
    """Synchronous wrapper around the async introspection.

    Synchronous on purpose: this runs as a one-shot CLI / test helper, so we own
    the event loop here via ``asyncio.run`` rather than requiring a running one.
    Each call opens and fully closes its own loop, so it composes with the
    separate ``asyncio.run`` that Alembic's env.py uses for the upgrade.
    """
    return asyncio.run(_async_table_names(url or _database_url()))


def _alembic_config() -> Config:
    """Build an Alembic Config with absolute paths (cwd-independent)."""
    cfg = Config(str(_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_ROOT / "alembic"))
    return cfg


def run_migrations(url: str | None = None) -> str:
    """Bring the database to head, self-healing a legacy auto-created schema.

    Returns the baseline action taken: ``"stamp"`` (legacy DB adopted) or
    ``"ok"`` (normal upgrade). Raises on a genuine migration failure.
    """
    db_url = url or _database_url()
    # env.py reads the connection string from DATABASE_URL; keep introspection
    # and the Alembic commands pointed at exactly the same database.
    os.environ["DATABASE_URL"] = db_url

    table_names = inspect_table_names(db_url)
    state = classify_db_state(table_names)
    cfg = _alembic_config()

    # Diagnostics: the original outage was invisible because this decision was
    # never logged. Print exactly what we saw and what we decided so any future
    # deploy log explains itself.
    logger.info(
        "Introspected %d table(s) before migrating: %s",
        len(table_names),
        ", ".join(sorted(table_names)) or "(none)",
    )
    logger.info("Classified database state as %r.", state)

    if state == _STAMP:
        logger.info(
            "Legacy auto-created schema detected (app tables exist, no %s); "
            "stamping baseline %s before upgrade.",
            _VERSION_TABLE,
            _BASELINE_REVISION,
        )
        command.stamp(cfg, _BASELINE_REVISION)

    try:
        logger.info("Applying database migrations: alembic upgrade head")
        command.upgrade(cfg, "head")
    except Exception as exc:
        # If introspection missed existing tables, stamp the baseline and retry once.
        if state != _STAMP and _is_already_exists_error(exc):
            logger.warning(
                "alembic upgrade head failed with a 'table already exists' error "
                "(%s). The live database already holds the 0001 baseline tables "
                "but introspection did not surface them, so the stamp was skipped. "
                "Stamping baseline %s now and retrying upgrade.",
                exc,
                _BASELINE_REVISION,
            )
            command.stamp(cfg, _BASELINE_REVISION)
            command.upgrade(cfg, "head")
            return _STAMP
        raise

    return state


def main() -> int:
    """CLI entrypoint: run migrations, returning 0 on success, 1 on failure."""
    logging.basicConfig(level=logging.INFO, format="[bootstrap] %(message)s")
    try:
        state = run_migrations()
    except Exception:
        logger.exception("Database migration failed")
        return 1
    logger.info("Database migrations applied (baseline action: %s).", state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
