from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from .database import MemoryDB


def _clean(value: Any) -> str:
    """Normalize whitespace and strip control characters from memory text."""
    if value is None:
        return ""
    text = str(value).replace("\x00", " ")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class MemoryRecord:
    id: int
    kind: str
    scope: str  # working | episodic | semantic | procedural
    content: str
    source: str = "user"
    confidence: float = 1.0
    score: float = 0.0
    created_at: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "scope": self.scope,
            "content": self.content,
            "source": self.source,
            "confidence": self.confidence,
            "score": self.score,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }


class MemoryManager:
    """High-level manager for VEYRA's four memory classes.

    - Working memory: conversation messages (``messages`` table).
    - Episodic memory: notable events/summaries (``memories`` kind=episodic).
    - Semantic memory: facts and preferences (``facts`` table).
    - Procedural memory: reusable workflows/instructions (``memories`` kind=procedural).

    Explicit user memories are stored immediately. Implicit extraction should
    go through ``approval_policy='confirm'`` so callers can ask the user first.
    """

    def __init__(self, db: MemoryDB, approval_policy: str = "auto_explicit") -> None:
        if approval_policy not in {"auto_explicit", "confirm", "manual"}:
            raise ValueError("approval_policy must be auto_explicit, confirm, or manual")
        self.db = db
        self.approval_policy = approval_policy

    # Semantic memory
    def add_fact(self, subject: str, predicate: str, obj: str, **kwargs: Any) -> int:
        return self.db.add_fact(subject, predicate, obj, **kwargs)

    def update_fact(self, fact_id: int, **changes: Any) -> bool:
        return self.db.update_fact(fact_id, **changes)

    def delete_fact(self, fact_id: int) -> bool:
        return self.db.delete_fact(fact_id)

    def list_facts(self, limit: int = 100, kind: str | None = None) -> list[dict[str, Any]]:
        return self.db.list_facts(limit=limit, kind=kind)

    # Episodic / procedural memory
    def add_episodic(self, content: str, **kwargs: Any) -> int:
        return self.db.add_memory("episodic", content, **kwargs)

    def add_procedural(self, content: str, **kwargs: Any) -> int:
        return self.db.add_memory("procedural", content, **kwargs)

    def delete_memory(self, memory_id: int) -> bool:
        return self.db.delete_memory(memory_id)

    def list_memories(self, kind: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return self.db.search_memories(query="", kind=kind, limit=limit)

    def search(self, query: str, limit: int = 10, conversation_id: str | None = None) -> list[MemoryRecord]:
        """Search all memory classes and return ranked, provenance-carrying records."""
        records: list[MemoryRecord] = []

        for row in self.db.search_fact_records(query=query, limit=limit):
            records.append(
                MemoryRecord(
                    id=int(row["id"]),
                    kind=str(row.get("kind") or "semantic"),
                    scope="semantic",
                    content=f"{row['subject']} {row['predicate']} {row['object']}",
                    source=row.get("source") or "user",
                    confidence=float(row.get("confidence", 1.0)),
                    score=float(row.get("score", 0.0)),
                    created_at=row.get("created_at"),
                    metadata={"subject": row["subject"], "predicate": row["predicate"], "object": row["object"]},
                )
            )

        for row in self.db.search_memories(query=query, limit=limit):
            records.append(
                MemoryRecord(
                    id=int(row["id"]),
                    kind=str(row["kind"]),
                    scope=str(row["kind"]),
                    content=str(row["content"]),
                    source=str(row.get("source") or "user"),
                    confidence=float(row.get("confidence", 1.0)),
                    score=float(row.get("score", 0.0)),
                    created_at=row.get("created_at"),
                    metadata=row.get("metadata") or {},
                )
            )

        if conversation_id:
            for role, content in self.db.recent_messages(limit=limit, conversation_id=conversation_id):
                q_tokens = set(re.findall(r"[a-z0-9_+#]+", query.lower()))
                score = sum(1 for t in q_tokens if t in content.lower()) / max(1, len(q_tokens))
                if score > 0:
                    records.append(
                        MemoryRecord(
                            id=0,
                            kind="working",
                            scope="working",
                            content=content,
                            source=role,
                            score=float(score),
                        )
                    )

        records.sort(key=lambda r: r.score, reverse=True)
        return records[:limit]

    def context_block(self, query: str, conversation_id: str | None = None, limit: int = 5) -> str:
        hits = [r for r in self.search(query, limit=limit, conversation_id=None) if r.score > 0]
        if not hits:
            return ""
        lines = ["Relevant user memory (use only if relevant):"]
        for r in hits:
            lines.append(f"- [{r.scope}] {r.content} (confidence {r.confidence:.2f}, source {r.source})")
        return "\n".join(lines)

    def forget(self, query_or_id: str) -> int:
        """Delete memories matching an id or text query. Returns number deleted."""
        deleted = 0
        query_or_id = query_or_id.strip()
        if query_or_id.isdigit():
            fid = int(query_or_id)
            deleted += int(self.db.delete_fact(fid))
            deleted += int(self.db.delete_memory(fid))
            if deleted:
                return deleted
        for row in self.db.search_fact_records(query=query_or_id, limit=20):
            deleted += int(self.db.delete_fact(int(row["id"])))
        for row in self.db.search_memories(query=query_or_id, limit=20):
            deleted += int(self.db.delete_memory(int(row["id"])))
        return deleted
