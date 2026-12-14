"""turn_metrics: time from sending the reply request to its first token

Revision ID: a41c7be02d95
Revises: d8fa9c63e3bc
Create Date: 2026-12-14 07:10:00
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = 'a41c7be02d95'
down_revision = 'd8fa9c63e3bc'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('turn_metrics', sa.Column('llm_request_ttft_ms', sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column('turn_metrics', 'llm_request_ttft_ms')
