"""SQLite 存储层：文档元数据、SHA-256 哈希去重、Parent/Child 切块存储"""
import os
import sqlite3
from datetime import datetime
from typing import Optional

from app.config import get_settings
from app.schemas import ChildChunk, DocumentInfo, ParentChunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    filename     TEXT NOT NULL UNIQUE,
    category     TEXT NOT NULL DEFAULT '通用',
    sha256       TEXT NOT NULL,
    parent_count INTEGER NOT NULL DEFAULT 0,
    child_count  INTEGER NOT NULL DEFAULT 0,
    updated_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS parent_chunks (
    parent_id TEXT PRIMARY KEY,
    doc_id    TEXT NOT NULL,
    filename  TEXT NOT NULL,
    section   TEXT NOT NULL DEFAULT '',
    page      INTEGER,
    category  TEXT NOT NULL DEFAULT '通用',
    content   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_parent_doc ON parent_chunks(doc_id);

CREATE TABLE IF NOT EXISTS child_chunks (
    chunk_id  TEXT PRIMARY KEY,
    parent_id TEXT NOT NULL,
    doc_id    TEXT NOT NULL,
    filename  TEXT NOT NULL,
    section   TEXT NOT NULL DEFAULT '',
    page      INTEGER,
    category  TEXT NOT NULL DEFAULT '通用',
    content   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_child_doc ON child_chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_child_cat ON child_chunks(category);
"""


class DocStore:
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or get_settings().db_path

    def _connect(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.executescript(_SCHEMA)
        return conn

    def get_document_by_filename(self, filename: str) -> Optional[DocumentInfo]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE filename = ?", (filename,)
            ).fetchone()
        return DocumentInfo(**dict(row)) if row else None

    def get_document(self, doc_id: str) -> Optional[DocumentInfo]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return DocumentInfo(**dict(row)) if row else None

    def list_documents(self) -> list[DocumentInfo]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY updated_at DESC"
            ).fetchall()
        return [DocumentInfo(**dict(r)) for r in rows]

    def save_document(
        self,
        doc_id: str,
        filename: str,
        category: str,
        sha256: str,
        parents: list[ParentChunk],
        children: list[ChildChunk],
    ) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            # 覆盖更新时先清旧块，保证父子块与文档版本严格一致
            conn.execute("DELETE FROM child_chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM parent_chunks WHERE doc_id = ?", (doc_id,))
            conn.execute(
                """
                INSERT INTO documents (doc_id, filename, category, sha256, parent_count, child_count, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename=excluded.filename,
                    category=excluded.category,
                    sha256=excluded.sha256,
                    parent_count=excluded.parent_count,
                    child_count=excluded.child_count,
                    updated_at=excluded.updated_at
                """,
                (doc_id, filename, category, sha256, len(parents), len(children), now),
            )
            conn.executemany(
                """
                INSERT INTO parent_chunks (parent_id, doc_id, filename, section, page, category, content)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (p.parent_id, p.doc_id, p.filename, p.section, p.page, p.category, p.content)
                    for p in parents
                ],
            )
            conn.executemany(
                """
                INSERT INTO child_chunks (chunk_id, parent_id, doc_id, filename, section, page, category, content)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (c.chunk_id, c.parent_id, c.doc_id, c.filename, c.section, c.page, c.category, c.content)
                    for c in children
                ],
            )

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM child_chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM parent_chunks WHERE doc_id = ?", (doc_id,))
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def list_child_chunks(self, category: Optional[str] = None) -> list[ChildChunk]:
        with self._connect() as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM child_chunks WHERE category = ?", (category,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM child_chunks").fetchall()
        return [ChildChunk(**dict(r)) for r in rows]

    def get_parents_by_ids(self, parent_ids: list[str]) -> dict[str, ParentChunk]:
        if not parent_ids:
            return {}
        placeholders = ",".join("?" for _ in parent_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM parent_chunks WHERE parent_id IN ({placeholders})",
                parent_ids,
            ).fetchall()
        return {r["parent_id"]: ParentChunk(**dict(r)) for r in rows}
