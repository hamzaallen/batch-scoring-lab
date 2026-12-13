"""Alembic environment. The URL comes from migrate.py (config.attributes) or BSL_DATABASE_URL,
never from a file: it holds the password."""
import os
import sys
from pathlib import Path

import sqlalchemy as sa
from alembic import context

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # src/bsl, for db.py
import db  # noqa: E402

config = context.config
url = config.attributes.get("url") or os.environ.get("BSL_DATABASE_URL")
target_metadata = db.metadata


def run_offline():          # alembic upgrade head --sql: print the SQL instead of running it
    context.configure(url=url, target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_online():
    engine = sa.create_engine(url, poolclass=sa.pool.NullPool)
    with engine.connect() as conn:
        context.configure(connection=conn, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_offline()
else:
    run_online()
