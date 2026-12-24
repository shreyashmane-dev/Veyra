from __future__ import annotations

from pathlib import Path
from typing import Any

from ..memory.database import MemoryDB
from ..memory.manager import _clean


class FeedbackManager:
    """Captures user feedback and exports only explicitly approved examples.

    Raw private conversations are never automatically converted into training
    data. Export requires ``approved_for_training=True`` plus a cleaning step.
    """

    def __init__(self, db: MemoryDB) -> None:
        self.db = db

    def add_rating(
        self,
        rating: int,
        conversation_id: str | None = None,
        message_id: int | None = None,
        comment: str | None = None,
        user_text: str | None = None,
        response_text: str | None = None,
    ) -> int:
        if rating not in {-1, 0, 1}:
            raise ValueError("rating must be -1, 0, or 1")
        return self.db.add_feedback(
            rating=rating,
            conversation_id=conversation_id,
            message_id=message_id,
            comment=comment,
            user_text=user_text,
            response_text=response_text,
        )

    def add_correction(
        self,
        correction: str,
        conversation_id: str | None = None,
        message_id: int | None = None,
        user_text: str | None = None,
        response_text: str | None = None,
        approved_for_training: bool = False,
    ) -> int:
        correction = _clean(correction)
        if not correction:
            raise ValueError("correction must be non-empty")
        return self.db.add_feedback(
            rating=-1,
            correction=correction,
            conversation_id=conversation_id,
            message_id=message_id,
            user_text=user_text,
            response_text=response_text,
            approved_for_training=approved_for_training,
        )

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.db.list_feedback(limit=limit)

    def approve(self, feedback_id: int, approved: bool = True) -> bool:
        return self.db.set_feedback_approval(feedback_id, approved)

    def export_approved(self) -> list[dict[str, Any]]:
        """Return SFT-ready records for approved corrections only.

        PII redaction/minimisation is intentionally conservative here: only
        records with explicit user text and a correction are exported, and a
        simple email/phone scrub is applied. The result must still be reviewed
        by the dataset auditor before any training run.
        """
        import re

        def scrub(text: str) -> str:
            text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "[EMAIL]", text)
            text = re.sub(r"\+?\d[\d\s()-]{7,}\d", "[PHONE]", text)
            return text.strip()

        records: list[dict[str, Any]] = []
        for fb in reversed(self.db.list_feedback(limit=10000)):
            if not fb.get("approved_for_training"):
                continue
            if not fb.get("user_text") or not fb.get("correction"):
                continue
            records.append(
                {
                    "messages": [
                        {"role": "user", "content": scrub(str(fb["user_text"]))},
                        {"role": "assistant", "content": scrub(str(fb["correction"]))},
                    ],
                    "provenance": {
                        "source": "user_feedback",
                        "feedback_id": fb["id"],
                        "approved": True,
                    },
                }
            )
        return records
