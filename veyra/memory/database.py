from __future__ import annotations

from datetime import datetime, timezone
import json
import re
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any, Iterable


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for",
    "from", "had", "has", "have", "i", "in", "is", "it", "me", "my", "of", "on",
    "or", "that", "the", "to", "was", "were", "what", "when", "where", "which",
    "who", "why", "you", "your", "about", "remember", "asked", "tell", "please",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean(text: str) -> str:
    return " ".join(str(text).strip().split())


def _tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_+#]+", text.lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    }


class MemoryDB:
    """SQLite-backed persistent store for VEYRA conversations and memories.

    Tables:
    - ``conversations`` / ``messages``: working memory and conversation history.
    - ``facts``: semantic memory (subject-predicate-object facts and preferences).
    - ``memories``: episodic and procedural memory records.
    - ``feedback``: user ratings/corrections captured for reviewed, offline
      dataset export (never used to train automatically).
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    # ------------------------------------------------------------------ schema
    def _columns(self, table: str) -> set[str]:
        rows = self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {row["name"] for row in rows}

    def _ensure_column(self, table: str, column: str, definition: str) -> None:
        if column not in self._columns(table):
            self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _init_schema(self) -> None:
        with self._lock:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'user',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'user',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    conversation_id TEXT,
                    tags TEXT NOT NULL DEFAULT '',
                    metadata TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT,
                    message_id INTEGER,
                    rating INTEGER,
                    label TEXT,
                    correction TEXT,
                    comment TEXT,
                    user_text TEXT,
                    response_text TEXT,
                    approved_for_training INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )

            # Migrate older databases created by VEYRA 0.1.
            for column, definition in [
                ("conversation_id", "TEXT"),
                ("updated_at", "TEXT"),
            ]:
                self._ensure_column("messages", column, definition)
            for column, definition in [
                ("source", "TEXT NOT NULL DEFAULT 'user'"),
                ("kind", "TEXT NOT NULL DEFAULT 'semantic'"),
                ("conversation_id", "TEXT"),
                ("status", "TEXT NOT NULL DEFAULT 'active'"),
                ("superseded_by", "INTEGER"),
                ("tags", "TEXT NOT NULL DEFAULT ''"),
                ("metadata", "TEXT NOT NULL DEFAULT '{}'"),
                ("updated_at", "TEXT"),
            ]:
                self._ensure_column("facts", column, definition)

            self.conn.executescript(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                    ON messages(conversation_id, id);
                CREATE INDEX IF NOT EXISTS idx_facts_lookup
                    ON facts(subject, predicate, status);
                CREATE INDEX IF NOT EXISTS idx_memories_kind
                    ON memories(kind, status);
                CREATE INDEX IF NOT EXISTS idx_feedback_conversation
                    ON feedback(conversation_id);
                """
            )
            self.conn.commit()

    # ----------------------------------------------------------- conversations
    def create_conversation(self, title: str | None = None, conversation_id: str | None = None) -> str:
        cid = conversation_id or uuid.uuid4().hex
        now = _utc_now()
        with self._lock:
            self.conn.execute(
                "INSERT OR IGNORE INTO conversations(id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (cid, title or "Conversation", now, now),
            )
            self.conn.commit()
        return cid

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM conversations ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._lock:
            cur = self.conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            self.conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            self.conn.commit()
        return cur.rowcount > 0

    # --------------------------------------------------------------- messages
    def add_message(
        self,
        role: str,
        content: str,
        conversation_id: str | None = None,
    ) -> int:
        now = _utc_now()
        with self._lock:
            if conversation_id:
                self.conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id)
                )
            cur = self.conn.execute(
                "INSERT INTO messages(role, content, conversation_id, created_at) VALUES (?, ?, ?, ?)",
                (role, content, conversation_id, now),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def recent_messages(
        self,
        limit: int = 8,
        conversation_id: str | None = None,
    ) -> list[tuple[str, str]]:
        with self._lock:
            if conversation_id:
                rows = self.conn.execute(
                    "SELECT role, content FROM messages WHERE conversation_id = ? "
                    "ORDER BY id DESC LIMIT ?",
                    (conversation_id, limit),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT role, content FROM messages ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
        return [(r["role"], r["content"]) for r in reversed(rows)]

    def message_records(
        self,
        conversation_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        with self._lock:
            if conversation_id:
                rows = self.conn.execute(
                    "SELECT * FROM (SELECT * FROM messages WHERE conversation_id = ? "
                    "ORDER BY id DESC LIMIT ?) ORDER BY id ASC",
                    (conversation_id, limit),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT * FROM (SELECT * FROM messages ORDER BY id DESC LIMIT ?) ORDER BY id ASC",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_message(self, message_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
        return dict(row) if row else None

    def clear_messages(self, conversation_id: str | None = None) -> None:
        """Clears all messages, or only one conversation when an id is given."""
        with self._lock:
            if conversation_id:
                self.conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            else:
                self.conn.execute("DELETE FROM messages")
            self.conn.commit()

    # -------------------------------------------------------- semantic memory
    def add_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        confidence: float = 1.0,
        source: str = "user",
        kind: str = "semantic",
        conversation_id: str | None = None,
        tags: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        subject, predicate, obj = _clean(subject), _clean(predicate), _clean(obj)
        if not subject or not predicate or not obj:
            raise ValueError("subject, predicate and object must be non-empty")
        now = _utc_now()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self._lock:
            existing = self.conn.execute(
                "SELECT id, confidence FROM facts WHERE lower(subject)=lower(?) "
                "AND lower(predicate)=lower(?) AND lower(object)=lower(?) AND status='active'",
                (subject, predicate, obj),
            ).fetchone()
            if existing:
                self.conn.execute(
                    "UPDATE facts SET confidence=?, updated_at=?, source=COALESCE(?, source) WHERE id=?",
                    (max(float(confidence), float(existing["confidence"])), now, source, existing["id"]),
                )
                self.conn.commit()
                return int(existing["id"])

            cur = self.conn.execute(
                "INSERT INTO facts(subject, predicate, object, source, confidence, kind, "
                "conversation_id, status, tags, metadata, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?)",
                (subject, predicate, obj, source, confidence, kind, conversation_id, tags, meta_json, now, now),
            )
            new_id = int(cur.lastrowid)

            # Contradiction handling: newer explicit fact supersedes an older
            # active fact with the same subject+predicate and a different object.
            self.conn.execute(
                "UPDATE facts SET status='superseded', superseded_by=?, updated_at=? "
                "WHERE lower(subject)=lower(?) AND lower(predicate)=lower(?) "
                "AND lower(object)<>lower(?) AND kind=? AND status='active'",
                (new_id, now, subject, predicate, obj, kind),
            )
            self.conn.commit()
            return new_id

    def _fact_row_to_tuple(self, row: sqlite3.Row) -> tuple[str, str, str, float]:
        return (row["subject"], row["predicate"], row["object"], float(row["confidence"]))

    def _fact_row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["metadata"] = json.loads(d.get("metadata") or "{}")
        except (TypeError, json.JSONDecodeError):
            d["metadata"] = {}
        return d

    def search_facts(
        self,
        query: str = "",
        limit: int = 20,
        kind: str | None = None,
        include_inactive: bool = False,
    ) -> list[tuple[str, str, str, float]]:
        """Backward-compatible fact search returning (subject, predicate, object, confidence)."""
        records = self.search_fact_records(
            query=query, limit=limit, kind=kind, include_inactive=include_inactive
        )
        return [(r["subject"], r["predicate"], r["object"], r["confidence"]) for r in records]

    def search_fact_records(
        self,
        query: str = "",
        limit: int = 20,
        kind: str | None = None,
        include_inactive: bool = False,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM facts WHERE 1=1"
        params: list[Any] = []
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        if not include_inactive:
            sql += " AND status = 'active'"
        with self._lock:
            if not query.strip():
                sql += " ORDER BY id DESC LIMIT ?"
                rows = self.conn.execute(sql, (*params, limit)).fetchall()
                return [self._fact_row_to_dict(r) for r in rows]

            # Limit candidate scan to keep local search fast on modest data.
            rows = self.conn.execute(sql + " ORDER BY id DESC LIMIT 500", params).fetchall()

        query_tokens = _tokens(query)
        lowered = query.strip().lower()
        scored: list[tuple[float, int, sqlite3.Row]] = []
        for row in rows:
            haystack = f"{row['subject']} {row['predicate']} {row['object']} {row['tags'] or ''}".lower()
            score = 0.0
            if lowered and lowered in haystack:
                score += 5.0
            for tok in query_tokens:
                if tok in haystack:
                    score += 2.0
                elif any(tok in word or word in tok for word in haystack.split()):
                    score += 1.0
            if score > 0:
                scored.append((score, int(row["id"]), row))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        results = []
        for score, _id, row in scored[:limit]:
            record = self._fact_row_to_dict(row)
            record["score"] = score
            results.append(record)
        return results

    def list_facts(self, limit: int = 100, kind: str | None = None) -> list[dict[str, Any]]:
        return self.search_fact_records(query="", limit=limit, kind=kind)

    def get_fact(self, fact_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
        return self._fact_row_to_dict(row) if row else None

    def update_fact(self, fact_id: int, **changes: Any) -> bool:
        allowed = {"subject", "predicate", "object", "confidence", "kind", "tags", "source", "status"}
        fields = {k: v for k, v in changes.items() if k in allowed and v is not None}
        if not fields:
            return False
        for key in ("subject", "predicate", "object"):
            if key in fields:
                fields[key] = _clean(fields[key])
        fields["updated_at"] = _utc_now()
        assignments = ", ".join(f"{k} = ?" for k in fields)
        with self._lock:
            cur = self.conn.execute(
                f"UPDATE facts SET {assignments} WHERE id = ?",
                (*fields.values(), fact_id),
            )
            self.conn.commit()
        return cur.rowcount > 0

    def delete_fact(self, fact_id: int) -> bool:
        with self._lock:
            cur = self.conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
            self.conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------ episodic / procedural memory
    def add_memory(
        self,
        kind: str,
        content: str,
        source: str = "user",
        confidence: float = 1.0,
        conversation_id: str | None = None,
        tags: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        if kind not in {"episodic", "procedural"}:
            raise ValueError("kind must be 'episodic' or 'procedural'")
        content = _clean(content)
        if not content:
            raise ValueError("memory content must be non-empty")
        now = _utc_now()
        with self._lock:
            existing = self.conn.execute(
                "SELECT id FROM memories WHERE kind=? AND lower(content)=lower(?) AND status='active'",
                (kind, content),
            ).fetchone()
            if existing:
                self.conn.execute(
                    "UPDATE memories SET updated_at=?, confidence=MAX(confidence, ?) WHERE id=?",
                    (now, confidence, existing["id"]),
                )
                self.conn.commit()
                return int(existing["id"])
            cur = self.conn.execute(
                "INSERT INTO memories(kind, content, source, confidence, conversation_id, tags, "
                "metadata, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)",
                (
                    kind, content, source, confidence, conversation_id, tags,
                    json.dumps(metadata or {}, ensure_ascii=False), now, now,
                ),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def search_memories(
        self,
        query: str = "",
        kind: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM memories WHERE status='active'"
        params: list[Any] = []
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        with self._lock:
            rows = self.conn.execute(sql + " ORDER BY id DESC LIMIT 500", params).fetchall()
        records = []
        for row in rows:
            d = dict(row)
            try:
                d["metadata"] = json.loads(d.get("metadata") or "{}")
            except (TypeError, json.JSONDecodeError):
                d["metadata"] = {}
            records.append(d)
        if not query.strip():
            return records[:limit]
        q = query.lower()
        qt = _tokens(query)
        scored = []
        for rec in records:
            hay = f"{rec['content']} {rec['tags']}".lower()
            score = (2.0 if q in hay else 0.0) + sum(1.0 for tok in qt if tok in hay)
            if score > 0:
                rec["score"] = score
                scored.append((score, rec["id"], rec))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [rec for _, _, rec in scored[:limit]]

    def delete_memory(self, memory_id: int) -> bool:
        with self._lock:
            cur = self.conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self.conn.commit()
        return cur.rowcount > 0

    # --------------------------------------------------------------- feedback
    def add_feedback(
        self,
        rating: int | None = None,
        label: str | None = None,
        correction: str | None = None,
        comment: str | None = None,
        conversation_id: str | None = None,
        message_id: int | None = None,
        user_text: str | None = None,
        response_text: str | None = None,
        approved_for_training: bool = False,
    ) -> int:
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO feedback(conversation_id, message_id, rating, label, correction, "
                "comment, user_text, response_text, approved_for_training, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    conversation_id, message_id, rating, label, correction, comment,
                    user_text, response_text, int(approved_for_training), _utc_now(),
                ),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def list_feedback(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM feedback ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def set_feedback_approval(self, feedback_id: int, approved: bool) -> bool:
        with self._lock:
            cur = self.conn.execute(
                "UPDATE feedback SET approved_for_training = ? WHERE id = ?",
                (int(approved), feedback_id),
            )
            self.conn.commit()
        return cur.rowcount > 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "conversations": self.conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0],
                "messages": self.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0],
                "facts": self.conn.execute("SELECT COUNT(*) FROM facts WHERE status='active'").fetchone()[0],
                "memories": self.conn.execute("SELECT COUNT(*) FROM memories WHERE status='active'").fetchone()[0],
                "feedback": self.conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0],
            }

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def __enter__(self) -> "MemoryDB":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
