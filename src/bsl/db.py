"""PostgreSQL prediction store: each booking, the prediction made for it, and the real outcome once known.

Optional: without BSL_DATABASE_URL the service still predicts and only the booking endpoints answer 503.
The tables below mirror the migrations in src/bsl/migrations (tests/test_db.py checks they agree);
migrations create them (src/bsl/migrate.py), the service never does.
"""
import os
import uuid

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID, distinct_on, insert

POOL = int(os.environ.get("BSL_DB_POOL", "5"))  # connections per process: pods x workers x (pool + 2) < max_connections


class NotConfigured(Exception):
    """No database URL: bookings are switched off, predictions are not."""


metadata = sa.MetaData()

bookings = sa.Table(
    "bookings", metadata,
    sa.Column("id", UUID(as_uuid=True), primary_key=True),
    sa.Column("request_key", sa.String(100), nullable=False),        # idempotency key: a retry is not a new booking
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    sa.Column("pickup_at", sa.DateTime(timezone=False), nullable=False),  # New York local time, as TLC records it
    sa.Column("pickup_zone", sa.SmallInteger, nullable=False),
    sa.Column("dropoff_zone", sa.SmallInteger, nullable=False),
    sa.Column("passengers", sa.SmallInteger),
    sa.PrimaryKeyConstraint("id", name="pk_bookings"),
    sa.UniqueConstraint("request_key", name="uq_bookings_request_key"),
    sa.CheckConstraint("pickup_zone BETWEEN 1 AND 265", name="ck_bookings_pickup_zone"),
    sa.CheckConstraint("dropoff_zone BETWEEN 1 AND 265", name="ck_bookings_dropoff_zone"),
    sa.Index("ix_bookings_pickup_at", "pickup_at"),
)

predictions = sa.Table(                     # one row per model and booking: room for a shadow model later
    "predictions", metadata,
    sa.Column("booking_id", UUID(as_uuid=True), nullable=False),
    sa.Column("model_version", sa.String(40), nullable=False),
    sa.Column("predicted_min", sa.Float, nullable=False),
    sa.Column("route_median_min", sa.Float),
    sa.Column("route_band_median_min", sa.Float),
    sa.Column("zone_distance_km", sa.Float),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    sa.PrimaryKeyConstraint("booking_id", "model_version", name="pk_predictions"),
    sa.ForeignKeyConstraint(["booking_id"], ["bookings.id"], ondelete="CASCADE",
                            name="fk_predictions_booking_id_bookings"),
    sa.Index("ix_predictions_model_version", "model_version"),
)

outcomes = sa.Table(                        # the ground truth, which arrives after the trip
    "outcomes", metadata,
    sa.Column("booking_id", UUID(as_uuid=True), nullable=False),
    sa.Column("actual_min", sa.Float, nullable=False),
    sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    sa.PrimaryKeyConstraint("booking_id", name="pk_outcomes"),
    sa.ForeignKeyConstraint(["booking_id"], ["bookings.id"], ondelete="CASCADE",
                            name="fk_outcomes_booking_id_bookings"),
    sa.CheckConstraint("actual_min > 0", name="ck_outcomes_actual_min_positive"),
)

URL = None
_engine = None
state = {"database": "not configured"}      # last thing seen, for /health: no extra query per probe


def configure(url):
    """Point the service at a database (None: bookings off). Closes the old pool."""
    global URL, _engine
    if _engine is not None:
        _engine.dispose()
    URL, _engine = url or None, None
    state["database"] = "configured" if URL else "not configured"


def engine():
    global _engine
    if URL is None:
        raise NotConfigured
    if _engine is None:
        _engine = sa.create_engine(
            URL,
            pool_size=POOL, max_overflow=2,
            pool_timeout=3,                 # a request waits at most 3 s for a free connection
            pool_pre_ping=True,             # a connection the database dropped is replaced, not used
            pool_recycle=1800,
            connect_args={"connect_timeout": 3},
        )
    return _engine


def create_booking(conn, key, trip, pred):
    """Insert the booking and its prediction in the caller's transaction.
    Returns the new id, or None when this key was already used (the caller looks the booking up)."""
    booking_id = conn.execute(
        insert(bookings).values(id=uuid.uuid4(), request_key=key, **trip)
        .on_conflict_do_nothing(index_elements=["request_key"])
        .returning(bookings.c.id)
    ).scalar()
    if booking_id is not None:
        conn.execute(predictions.insert().values(booking_id=booking_id, **pred))
    return booking_id


def _first_prediction():
    """The prediction the customer was shown: the earliest for each booking."""
    p = predictions
    return (sa.select(p).ext(distinct_on(p.c.booking_id))
            .order_by(p.c.booking_id, p.c.created_at, p.c.model_version).subquery())


def get_booking(conn, booking_id=None, key=None):
    p = _first_prediction()
    q = (sa.select(bookings, p.c.model_version, p.c.predicted_min, p.c.route_median_min,
                   p.c.route_band_median_min, p.c.zone_distance_km, outcomes.c.actual_min)
         .join(p, p.c.booking_id == bookings.c.id)
         .outerjoin(outcomes, outcomes.c.booking_id == bookings.c.id))
    q = q.where(bookings.c.id == booking_id) if booking_id is not None else q.where(bookings.c.request_key == key)
    row = conn.execute(q).mappings().first()
    return dict(row) if row else None


def record_outcome(conn, booking_id, actual_min):
    """Store the real duration; recording it again replaces it. False if the booking does not exist."""
    exists = conn.execute(sa.select(bookings.c.id).where(bookings.c.id == booking_id)).first()
    if exists is None:
        return False
    stmt = insert(outcomes).values(booking_id=booking_id, actual_min=actual_min)
    conn.execute(stmt.on_conflict_do_update(index_elements=["booking_id"],
                                            set_={"actual_min": stmt.excluded.actual_min,
                                                  "recorded_at": sa.func.now()}))
    return True


def accuracy(conn, since=None):
    """Live accuracy by pickup day and model version, from the live_accuracy view."""
    q = "SELECT * FROM live_accuracy" + (" WHERE day >= :since" if since else "") + " ORDER BY day DESC, model_version"
    return [dict(r) for r in conn.execute(sa.text(q), {"since": since} if since else {}).mappings()]


configure(os.environ.get("BSL_DATABASE_URL"))   # postgresql+psycopg://user:password@host:5432/database
