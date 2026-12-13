"""bookings, predictions, outcomes and the live_accuracy view

Revision ID: 0001
Revises:
Create Date: 2026-12-13
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

# Live accuracy: every booking whose real duration is known, by pickup day and model.
# bias > 0: the model overestimates.
LIVE_ACCURACY = """
CREATE VIEW live_accuracy AS
SELECT b.pickup_at::date                                            AS day,
       p.model_version,
       count(*)                                                     AS trips,
       round(avg(abs(p.predicted_min - o.actual_min))::numeric, 2)::float8 AS mae_min,
       round(avg(p.predicted_min - o.actual_min)::numeric, 2)::float8      AS bias_min
FROM bookings b
JOIN predictions p ON p.booking_id = b.id
JOIN outcomes o    ON o.booking_id = b.id
GROUP BY 1, 2
"""


def upgrade():
    op.create_table(
        "bookings",
        sa.Column("id", UUID(as_uuid=True), nullable=False),
        sa.Column("request_key", sa.String(100), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("pickup_at", sa.DateTime(timezone=False), nullable=False),
        sa.Column("pickup_zone", sa.SmallInteger, nullable=False),
        sa.Column("dropoff_zone", sa.SmallInteger, nullable=False),
        sa.Column("passengers", sa.SmallInteger),
        sa.PrimaryKeyConstraint("id", name="pk_bookings"),
        sa.UniqueConstraint("request_key", name="uq_bookings_request_key"),
        sa.CheckConstraint("pickup_zone BETWEEN 1 AND 265", name="ck_bookings_pickup_zone"),
        sa.CheckConstraint("dropoff_zone BETWEEN 1 AND 265", name="ck_bookings_dropoff_zone"),
    )
    op.create_index("ix_bookings_pickup_at", "bookings", ["pickup_at"])

    op.create_table(
        "predictions",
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
    )
    op.create_index("ix_predictions_model_version", "predictions", ["model_version"])

    op.create_table(
        "outcomes",
        sa.Column("booking_id", UUID(as_uuid=True), nullable=False),
        sa.Column("actual_min", sa.Float, nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("booking_id", name="pk_outcomes"),
        sa.ForeignKeyConstraint(["booking_id"], ["bookings.id"], ondelete="CASCADE",
                                name="fk_outcomes_booking_id_bookings"),
        sa.CheckConstraint("actual_min > 0", name="ck_outcomes_actual_min_positive"),
    )
    op.execute(LIVE_ACCURACY)


def downgrade():
    op.execute("DROP VIEW live_accuracy")
    op.drop_table("outcomes")
    op.drop_table("predictions")
    op.drop_table("bookings")
