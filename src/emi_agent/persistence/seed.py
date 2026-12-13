"""Idempotently load the eight fictional borrower fixtures into PostgreSQL."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from sqlalchemy.dialects.postgresql import insert

from ..config import Settings
from ..domain import BorrowerRecord
from .database import Database
from .models import BorrowerRow


async def seed_borrowers(database: Database, source: Path | None = None) -> int:
    fixture_path = source or Path(__file__).resolve().parents[3] / "data" / "borrowers.json"
    fixtures = json.loads(fixture_path.read_text(encoding="utf-8"))
    rows = []
    for raw in fixtures:
        borrower = BorrowerRecord.model_validate(raw)
        rows.append(
            {
                "borrower_id": borrower.borrower_id,
                "fictional_name": borrower.fictional_name,
                "verification_type": borrower.verification_type,
                "verification_value": borrower.verification_value.get_secret_value(),
                "loan_type": borrower.loan_type,
                "emi_amount_paise": borrower.emi_amount_paise,
                "due_date": borrower.due_date,
                "days_overdue": borrower.days_overdue,
                "preferred_language": borrower.preferred_language.value,
            }
        )
    async with database.sessions() as session, session.begin():
        statement = insert(BorrowerRow).values(rows)
        await session.execute(
            statement.on_conflict_do_update(
                index_elements=[BorrowerRow.borrower_id],
                set_={
                    key: getattr(statement.excluded, key) for key in rows[0] if key != "borrower_id"
                },
            )
        )
    return len(rows)


async def main() -> None:
    database = Database.from_settings(Settings())
    try:
        count = await seed_borrowers(database)
        print(f"Loaded {count} fictional borrower fixtures (idempotent upsert).")
    finally:
        await database.close()


if __name__ == "__main__":
    asyncio.run(main())
