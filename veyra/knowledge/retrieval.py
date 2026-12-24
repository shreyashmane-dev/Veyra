from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Iterable

TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".rst", ".py", ".js", ".ts", ".tsx", ".jsx",
    ".java", ".c", ".h", ".cpp", ".cc", ".hpp", ".cs", ".go", ".rs", ".rb",
    ".php", ".sh", ".bat", ".ps1", ".json", ".jsonl", ".yaml", ".yml", ".toml",
    ".csv", ".html", ".htm", ".xml", ".sql", ".ini", ".cfg",
}
OPTIONAL_DOC_EXTENSIONS = {".pdf", ".docx"}


class DocumentIngestionError(RuntimeError):
    pass


@dataclass
class RetrievalHit:
    document_id: int
    chunk_id: int
    source: str
    title: str
    content: str
    score: float
    chunk_index: int = 0
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    """Deterministic character chunker that prefers paragraph boundaries."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    if overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        candidate = para if not current else current + "\n\n" + para
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = (tail + "\n\n" + para).strip() if tail else para
            # If a single paragraph is still too large, split it by characters.
            while len(current) > chunk_size:
                chunks.append(current[:chunk_size])
                tail = current[chunk_size - overlap : chunk_size] if overlap else ""
                current = (tail + current[chunk_size:]).strip() if tail else current[chunk_size:]
        else:
            while len(para) > chunk_size:
                chunks.append(para[:chunk_size])
                tail = para[chunk_size - overlap : chunk_size] if overlap else ""
                para = (tail + para[chunk_size:]).strip() if tail else para[chunk_size:]
            current = para
    if current:
        chunks.append(current)
    return [c.strip() for c in chunks if c.strip()]


def _extract_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError as exc:
        raise DocumentIngestionError(
            "PDF ingestion requires the optional dependency 'pypdf'. "
            "Install with: pip install -e '.[documents]'"
        ) from exc
    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def _extract_docx(path: Path) -> str:
    try:
        import docx  # type: ignore
    except ImportError as exc:
        raise DocumentIngestionError(
            "DOCX ingestion requires the optional dependency 'python-docx'. "
            "Install with: pip install -e '.[documents]'"
        ) from exc
    document = docx.Document(str(path))
    return "\n\n".join(p.text for p in document.paragraphs if p.text.strip())


class RetrievalEngine:
    """SQLite-backed document ingestion and lexical retrieval (RAG)."""

    def __init__(
        self,
        db_path: str | Path = "knowledge.db",
        chunk_size: int = 900,
        chunk_overlap: int = 120,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.fts_enabled = False
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    content TEXT NOT NULL,
                    license TEXT DEFAULT 'Unknown',
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    token_count INTEGER NOT NULL DEFAULT 0,
                    embedding BLOB,
                    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
                """
            )
            try:
                self.conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                        content,
                        content='chunks',
                        content_rowid='id'
                    )
                    """
                )
                self.conn.executescript(
                    """
                    CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                        INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
                    END;
                    CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                        INSERT INTO chunks_fts(chunks_fts, rowid, content)
                            VALUES('delete', old.id, old.content);
                    END;
                    CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
                        INSERT INTO chunks_fts(chunks_fts, rowid, content)
                            VALUES('delete', old.id, old.content);
                        INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
                    END;
                    """
                )
                self.fts_enabled = True
            except sqlite3.OperationalError:
                # SQLite build without FTS5: fall back to LIKE-based search.
                self.fts_enabled = False
            self.conn.commit()

    # ------------------------------------------------------------- ingestion
    def _read_source(self, path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return _extract_pdf(path)
        if suffix == ".docx":
            return _extract_docx(path)
        if suffix in TEXT_EXTENSIONS:
            return path.read_text(encoding="utf-8", errors="replace")
        raise DocumentIngestionError(
            f"Unsupported document format '{suffix}'. Supported: text/code formats, .pdf, .docx"
        )

    def ingest_file(
        self,
        path: str | Path,
        license: str = "Unknown",
        metadata: dict[str, Any] | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        path = Path(path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Document not found: {path}")
        text = self._read_source(path)
        source = str(path.resolve())
        return self.ingest_text(
            text=text,
            source=source,
            title=title or path.name,
            license=license,
            metadata=metadata or {},
        )

    def ingest_directory(
        self,
        directory: str | Path,
        glob: str = "**/*",
        license: str = "Unknown",
    ) -> list[dict[str, Any]]:
        directory = Path(directory)
        if not directory.exists() or not directory.is_dir():
            raise FileNotFoundError(f"Directory not found: {directory}")
        results: list[dict[str, Any]] = []
        for path in sorted(directory.glob(glob)):
            if not path.is_file():
                continue
            if path.suffix.lower() not in (TEXT_EXTENSIONS | OPTIONAL_DOC_EXTENSIONS):
                continue
            try:
                results.append(self.ingest_file(path, license=license))
            except DocumentIngestionError:
                continue
        return results

    def ingest_text(
        self,
        text: str,
        source: str,
        title: str | None = None,
        license: str = "Unknown",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not text or not text.strip():
            raise DocumentIngestionError("Document text is empty")
        content_hash = _hash_text(text)
        chunks = chunk_text(text, self.chunk_size, self.chunk_overlap)
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self._lock:
            existing = self.conn.execute(
                "SELECT id, content_hash FROM documents WHERE source = ?", (source,)
            ).fetchone()
            if existing and existing["content_hash"] == content_hash:
                doc_id = int(existing["id"])
                action = "unchanged"
            else:
                if existing:
                    doc_id = int(existing["id"])
                    self.conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
                    self.conn.execute(
                        "UPDATE documents SET title=?, content_hash=?, content=?, license=?, "
                        "metadata=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                        (title or source, content_hash, text, license, meta_json, doc_id),
                    )
                    action = "updated"
                else:
                    cur = self.conn.execute(
                        "INSERT INTO documents(source, title, content_hash, content, license, metadata) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (source, title or source, content_hash, text, license, meta_json),
                    )
                    doc_id = int(cur.lastrowid)
                    action = "created"
                for idx, chunk in enumerate(chunks):
                    self.conn.execute(
                        "INSERT INTO chunks(document_id, chunk_index, content, token_count) "
                        "VALUES (?, ?, ?, ?)",
                        (doc_id, idx, chunk, len(chunk.split())),
                    )
                self.conn.commit()
        return {
            "document_id": doc_id,
            "source": source,
            "title": title or source,
            "chunks": len(chunks),
            "action": action,
        }

    def delete_document(self, document_id: int | None = None, source: str | None = None) -> bool:
        with self._lock:
            row = None
            if document_id is not None:
                row = self.conn.execute("SELECT id FROM documents WHERE id = ?", (document_id,)).fetchone()
            elif source is not None:
                row = self.conn.execute("SELECT id FROM documents WHERE source = ?", (source,)).fetchone()
            else:
                return False
            if row is None:
                return False
            doc_id = int(row["id"])
            # Delete chunks explicitly so FTS triggers run even on older DB files.
            self.conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            cur = self.conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            self.conn.commit()
        return cur.rowcount > 0

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT d.id, d.source, d.title, d.license, d.created_at, d.updated_at, "
                "COUNT(c.id) AS chunks FROM documents d LEFT JOIN chunks c "
                "ON c.document_id = d.id GROUP BY d.id ORDER BY d.id DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict[str, int]:
        with self._lock:
            docs = self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"documents": docs, "chunks": chunks}

    # --------------------------------------------------------------- search
    @staticmethod
    def _fts_query(query: str) -> str:
        terms = re.findall(r"[A-Za-z0-9_]{2,}", query)
        # Quote each term to avoid FTS5 syntax errors from user punctuation.
        return " OR ".join('"' + t.replace('"', '""') + '"' for t in terms[:12])

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        if not query or not query.strip() or top_k <= 0:
            return []
        q_terms = {t.lower() for t in re.findall(r"[A-Za-z0-9_+#]{2,}", query)}
        with self._lock:
            if self.fts_enabled:
                fts_q = self._fts_query(query)
                if not fts_q:
                    return []
                try:
                    rows = self.conn.execute(
                        """
                        SELECT c.id AS chunk_id, c.document_id, c.chunk_index, c.content,
                               d.source, d.title, d.metadata,
                               bm25(chunks_fts) AS rank
                        FROM chunks_fts
                        JOIN chunks c ON c.id = chunks_fts.rowid
                        JOIN documents d ON d.id = c.document_id
                        WHERE chunks_fts MATCH ?
                        ORDER BY rank
                        LIMIT ?
                        """,
                        (fts_q, top_k * 4),
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = []
            else:
                like = f"%{query.strip()}%"
                rows = self.conn.execute(
                    """
                    SELECT c.id AS chunk_id, c.document_id, c.chunk_index, c.content,
                           d.source, d.title, d.metadata, 0.0 AS rank
                    FROM chunks c JOIN documents d ON d.id = c.document_id
                    WHERE c.content LIKE ? LIMIT ?
                    """,
                    (like, top_k * 4),
                ).fetchall()

        hits: list[RetrievalHit] = []
        for row in rows:
            content = str(row["content"])
            lowered = content.lower()
            overlap = sum(1 for t in q_terms if t in lowered)
            # Rank combines FTS match with lexical overlap; skip completely
            # irrelevant chunks instead of padding to a fixed result count.
            if q_terms and overlap == 0:
                continue
            try:
                metadata = json.loads(row["metadata"] or "{}")
            except json.JSONDecodeError:
                metadata = {}
            # bm25 is lower-is-better (negative); convert to a stable score.
            score = float(overlap) - (float(row["rank"]) if row["rank"] is not None else 0.0)
            hits.append(
                RetrievalHit(
                    document_id=int(row["document_id"]),
                    chunk_id=int(row["chunk_id"]),
                    source=str(row["source"]),
                    title=str(row["title"]),
                    content=content,
                    score=score,
                    chunk_index=int(row["chunk_index"]),
                    metadata=metadata,
                )
            )
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def format_context(self, hits: list[RetrievalHit], max_chars: int = 4000) -> str:
        if not hits:
            return ""
        lines = ["Retrieved document context (cite sources; do not invent content):"]
        used = 0
        for i, hit in enumerate(hits, start=1):
            snippet = hit.content.strip()
            entry = f"[{i}] {hit.source} (chunk {hit.chunk_index}): {snippet}"
            if used + len(entry) > max_chars:
                break
            lines.append(entry)
            used += len(entry)
        return "\n".join(lines)

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def __enter__(self) -> "RetrievalEngine":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
