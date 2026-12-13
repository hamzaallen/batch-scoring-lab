"""Bring the database schema up to date (alembic upgrade head), waiting for the database first.

Runs once per deployment as its own short-lived process (a Compose service, a Kubernetes Job), never
inside the API: several API processes starting together would race to change the same schema.
Without BSL_DATABASE_URL it does nothing, so a deployment without a database still succeeds.
Run: python src/bsl/migrate.py
"""
import logging
import os
import sys
import time
from pathlib import Path

import sqlalchemy as sa
from alembic import command
from alembic.config import Config

HERE = Path(__file__).resolve().parent
WAIT = float(os.environ.get("BSL_DB_WAIT_SECONDS", "120"))


def config(url):
    cfg = Config()
    cfg.set_main_option("script_location", str(HERE / "migrations"))
    cfg.attributes["url"] = url                   # not through the ini: the URL holds the password
    return cfg


def wait_for(url, seconds=WAIT):
    """A database that is still starting is normal at deploy time: retry until it answers."""
    deadline = time.monotonic() + seconds
    eng = sa.create_engine(url, poolclass=sa.pool.NullPool, connect_args={"connect_timeout": 3})
    while True:
        try:
            with eng.connect() as conn:
                conn.execute(sa.text("SELECT 1"))
            return
        except sa.exc.OperationalError:
            if time.monotonic() > deadline:
                raise
            print("waiting for the database...", flush=True)
            time.sleep(2)


def upgrade(url, revision="head"):
    command.upgrade(config(url), revision)


def downgrade(url, revision):
    command.downgrade(config(url), revision)


def main():
    url = os.environ.get("BSL_DATABASE_URL")
    if not url:
        print("no BSL_DATABASE_URL: nothing to migrate")
        return 0
    logging.basicConfig(level=logging.INFO, format="%(message)s")   # alembic reports each step it runs
    wait_for(url)
    upgrade(url)
    print("schema up to date", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
