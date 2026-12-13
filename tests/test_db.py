"""The prediction store, against a real PostgreSQL.

Tests that need a database run only when BSL_TEST_DATABASE_URL points at a throwaway one (CI starts
PostgreSQL for them; locally: docker compose up -d postgres, then see README). Each test starts from an
empty schema, migrated the same way a deployment does. The no-database tests always run.
"""
import os
import uuid

import pytest
import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext

import db
import migrate
from test_serve import TRIP, client  # noqa: F401  (pytest fixture)

URL = os.environ.get("BSL_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not URL, reason="set BSL_TEST_DATABASE_URL to a throwaway PostgreSQL database")
BOOKING = {k: v for k, v in TRIP.items() if k not in ("vendor_id", "ratecode_id")}


@pytest.fixture
def fresh_db():
    name = sa.engine.make_url(URL).database or ""
    assert "test" in name, f"refusing to wipe database {name!r}: its name must contain 'test'"
    eng = sa.create_engine(URL, poolclass=sa.pool.NullPool)
    with eng.begin() as conn:
        conn.exec_driver_sql("DROP SCHEMA public CASCADE")
        conn.exec_driver_sql("CREATE SCHEMA public")
    migrate.upgrade(URL)
    db.configure(URL)
    yield eng
    db.configure(None)


@pytest.fixture
def no_db():
    db.configure(None)
    yield
    db.configure(None)


def table_names(eng):
    return set(sa.inspect(eng).get_table_names()) - {"alembic_version"}


@needs_db
def test_migrations_create_exactly_the_tables_the_code_uses(fresh_db):
    with fresh_db.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), db.metadata)
    assert diff == []                        # a model change without a migration fails here


@needs_db
def test_migrations_go_down_and_up_again(fresh_db):
    migrate.downgrade(URL, "base")
    assert table_names(fresh_db) == set()
    migrate.upgrade(URL)
    assert table_names(fresh_db) == {"bookings", "predictions", "outcomes"}


@needs_db
def test_a_booking_is_saved_with_the_prediction_it_was_shown(client, fresh_db):
    shown = client.post("/predict", json=BOOKING).json()
    r = client.post("/bookings", json=BOOKING)
    assert r.status_code == 201
    b = r.json()
    assert b["prediction"] == shown and b["actual_min"] is None
    assert client.get(f"/bookings/{b['booking_id']}").json() == b
    assert client.get("/health").json()["database"] == "ok"


@needs_db
def test_a_retry_with_the_same_key_is_not_a_second_booking(client, fresh_db):
    key = {"Idempotency-Key": "retry-" + uuid.uuid4().hex}
    first = client.post("/bookings", json=BOOKING, headers=key)
    again = client.post("/bookings", json=BOOKING, headers=key)
    assert (first.status_code, again.status_code) == (201, 200)
    assert again.json()["booking_id"] == first.json()["booking_id"]
    with fresh_db.connect() as conn:
        assert conn.execute(sa.text("SELECT count(*) FROM bookings")).scalar() == 1


@needs_db
def test_the_same_key_for_a_different_trip_is_refused(client, fresh_db):
    key = {"Idempotency-Key": "reused-" + uuid.uuid4().hex}
    assert client.post("/bookings", json=BOOKING, headers=key).status_code == 201
    r = client.post("/bookings", json={**BOOKING, "dropoff_zone": 4}, headers=key)
    assert r.status_code == 409


@needs_db
def test_outcomes_feed_the_live_accuracy_view(client, fresh_db):
    b = client.post("/bookings", json=BOOKING).json()
    predicted = b["prediction"]["duration_min"]
    r = client.post(f"/bookings/{b['booking_id']}/outcome", json={"actual_min": predicted + 4})
    assert r.status_code == 200 and r.json()["actual_min"] == pytest.approx(predicted + 4)
    rows = client.get("/accuracy").json()
    assert len(rows) == 1
    assert rows[0]["trips"] == 1 and rows[0]["model_version"] == "v0"
    assert rows[0]["mae_min"] == pytest.approx(4, abs=0.01) and rows[0]["bias_min"] == pytest.approx(-4, abs=0.01)
    assert client.get("/accuracy", params={"since": "2099-01-01"}).json() == []


@needs_db
def test_unknown_bookings_are_404(client, fresh_db):
    missing = uuid.uuid4()
    assert client.get(f"/bookings/{missing}").status_code == 404
    assert client.post(f"/bookings/{missing}/outcome", json={"actual_min": 10}).status_code == 404
    assert client.post(f"/bookings/{missing}/outcome", json={"actual_min": -1}).status_code == 422


def test_without_a_database_bookings_are_503_and_predictions_still_work(client, no_db):
    r = client.post("/bookings", json=BOOKING)
    assert r.status_code == 503 and "BSL_DATABASE_URL" in r.json()["detail"]
    assert client.post("/predict", json=BOOKING).status_code == 200
    assert client.get("/health").json()["database"] == "not configured"


def test_a_database_that_is_down_gives_503_not_500(client, no_db):
    db.configure("postgresql+psycopg://bsl:wrong@127.0.0.1:1/none")      # nothing listens on port 1
    r = client.post("/bookings", json=BOOKING)
    assert r.status_code == 503 and r.json()["detail"] == "database unavailable"
    assert client.post("/predict", json=BOOKING).status_code == 200
    assert client.get("/health").json()["database"].startswith("error")
