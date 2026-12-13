"""Compare the LLM's structured verifier value with the stored borrower value."""

from ..domain import BorrowerRecord


def verify_borrower_value(borrower: BorrowerRecord, supplied_value: str) -> bool:
    """Compare canonical JSON values directly; transcript parsing happens nowhere here."""
    return supplied_value == borrower.verification_value.get_secret_value()
