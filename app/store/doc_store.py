"""SQLite 存储层：文档元数据、RBAC 权限字段、SHA-256 哈希去重、Parent/Child 切块存储"""
import json
import os
import sqlite3
from datetime import datetime
from typing import Optional

from app.config import get_settings
from app.schemas import ChildChunk, DocumentInfo, ParentChunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id        TEXT PRIMARY KEY,
    filename      TEXT NOT NULL UNIQUE,
    category      TEXT NOT NULL DEFAULT '通用',
    sha256        TEXT NOT NULL,
    parent_count  INTEGER NOT NULL DEFAULT 0,
    child_count   INTEGER NOT NULL DEFAULT 0,
    updated_at    TEXT NOT NULL,
    allowed_roles TEXT NOT NULL DEFAULT '["*"]'
);

CREATE TABLE IF NOT EXISTS parent_chunks (
    parent_id     TEXT PRIMARY KEY,
    doc_id        TEXT NOT NULL,
    filename      TEXT NOT NULL,
    section       TEXT NOT NULL DEFAULT '',
    page          INTEGER,
    category      TEXT NOT NULL DEFAULT '通用',
    allowed_roles TEXT NOT NULL DEFAULT '["*"]',
    content       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_parent_doc ON parent_chunks(doc_id);

CREATE TABLE IF NOT EXISTS child_chunks (
    chunk_id      TEXT PRIMARY KEY,
    parent_id     TEXT NOT NULL,
    doc_id        TEXT NOT NULL,
    filename      TEXT NOT NULL,
    section       TEXT NOT NULL DEFAULT '',
    page          INTEGER,
    category      TEXT NOT NULL DEFAULT '通用',
    allowed_roles TEXT NOT NULL DEFAULT '["*"]',
    content       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_child_doc ON child_chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_child_cat ON child_chunks(category);
"""


def normalize_roles(roles: Optional[list[str] | str]) -> list[str]:
    """将角色列表或逗号分隔字符串规范化为去重小写列表，空时默认 ['*']"""
    if not roles:
        return ["*"]
    raw_items = roles.split(",") if isinstance(roles, str) else roles
    cleaned = []
    for item in raw_items:
        r = str(item).strip().lower()
        if r and r not in cleaned:
            cleaned.append(r)
    return cleaned or ["*"]


def can_access(user_role: Optional[str], allowed_roles: list[str]) -> bool:
    """RBAC 访问判定：未指定角色或 admin 可访问全部；否则需命中 '*' 或匹配当前角色"""
    if not user_role:
        return True
    role = user_role.strip().lower()
    if role == "admin":
        return True
    return "*" in allowed_roles or role in allowed_roles


def _parse_roles(raw: Optional[str]) -> list[str]:
    if not raw:
        return ["*"]
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list) and parsed:
            return [str(x).strip().lower() for x in parsed if str(x).strip()]
    except Exception:
        pass
    return normalize_roles(raw)


def _row_to_doc(row: sqlite3.Row) -> DocumentInfo:
    d = dict(row)
    d["allowed_roles"] = _parse_roles(d.get("allowed_roles"))
    return DocumentInfo(**d)


def _row_to_parent(row: sqlite3.Row) -> ParentChunk:
    d = dict(row)
    d["allowed_roles"] = _parse_roles(d.get("allowed_roles"))
    return ParentChunk(**d)


def _row_to_child(row: sqlite3.Row) -> ChildChunk:
    d = dict(row)
    d["allowed_roles"] = _parse_roles(d.get("allowed_roles"))
    return ChildChunk(**d)


class DocStore:
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or get_settings().db_path

    def _connect(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.executescript(_SCHEMA)
        self._ensure_columns(conn)
        return conn

    @staticmethod
    def _ensure_columns(conn: sqlite3.Connection) -> None:
        """无损平滑迁移旧库：补充 allowed_roles 列"""
        for tbl in ("documents", "parent_chunks", "child_chunks"):
            cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
            if "allowed_roles" not in cols:
                conn.execute(
                    f"ALTER TABLE {tbl} ADD COLUMN allowed_roles TEXT NOT NULL DEFAULT '[\"*\"]'"
                )

    def get_document_by_filename(self, filename: str) -> Optional[DocumentInfo]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE filename = ?", (filename,)
            ).fetchone()
        return _row_to_doc(row) if row else None

    def get_document(self, doc_id: str) -> Optional[DocumentInfo]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return _row_to_doc(row) if row else None

    def list_documents(self, user_role: Optional[str] = None) -> list[DocumentInfo]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY updated_at DESC"
            ).fetchall()
        docs = [_row_to_doc(r) for r in rows]
        if user_role:
            docs = [d for d in docs if can_access(user_role, d.allowed_roles)]
        return docs

    def save_document(
        self,
        doc_id: str,
        filename: str,
        category: str,
        sha256: str,
        parents: list[ParentChunk],
        children: list[ChildChunk],
        allowed_roles: Optional[list[str]] = None,
    ) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        roles_json = json.dumps(normalize_roles(allowed_roles), ensure_ascii=False)
        with self._connect() as conn:
            # 覆盖更新时先清旧块，保证父子块与文档版本严格一致
            conn.execute("DELETE FROM child_chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM parent_chunks WHERE doc_id = ?", (doc_id,))
            conn.execute(
                """
                INSERT INTO documents (doc_id, filename, category, sha256, parent_count, child_count, updated_at, allowed_roles)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename=excluded.filename,
                    category=excluded.category,
                    sha256=excluded.sha256,
                    parent_count=excluded.parent_count,
                    child_count=excluded.child_count,
                    updated_at=excluded.updated_at,
                    allowed_roles=excluded.allowed_roles
                """,
                (doc_id, filename, category, sha256, len(parents), len(children), now, roles_json),
            )
            conn.executemany(
                """
                INSERT INTO parent_chunks (parent_id, doc_id, filename, section, page, category, allowed_roles, content)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        p.parent_id,
                        p.doc_id,
                        p.filename,
                        p.section,
                        p.page,
                        p.category,
                        json.dumps(normalize_roles(p.allowed_roles), ensure_ascii=False),
                        p.content,
                    )
                    for p in parents
                ],
            )
            conn.executemany(
                """
                INSERT INTO child_chunks (chunk_id, parent_id, doc_id, filename, section, page, category, allowed_roles, content)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.parent_id,
                        c.doc_id,
                        c.filename,
                        c.section,
                        c.page,
                        c.category,
                        json.dumps(normalize_roles(c.allowed_roles), ensure_ascii=False),
                        c.content,
                    )
                    for c in children
                ],
            )

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM child_chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM parent_chunks WHERE doc_id = ?", (doc_id,))
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def corpus_version(self) -> str:
        """返回轻量级语料版本指纹（用于 BM25 内存索引缓存自动失效与跨进程一致性）"""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt,
                       COALESCE(MAX(updated_at), '') AS last_ts,
                       COALESCE(SUM(child_count), 0) AS total_children,
                       COALESCE(GROUP_CONCAT(sha256 || ':' || allowed_roles, '|'), '') AS sig
                FROM documents
                """
            ).fetchone()
        return f"{row['cnt']}:{row['last_ts']}:{row['total_children']}:{hash(row['sig'])}"

    def list_child_chunks(
        self,
        category: Optional[str] = None,
        user_role: Optional[str] = None,
    ) -> list[ChildChunk]:
        with self._connect() as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM child_chunks WHERE category = ?", (category,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM child_chunks").fetchall()
        chunks = [_row_to_child(r) for r in rows]
        if user_role:
            chunks = [c for c in chunks if can_access(user_role, c.allowed_roles)]
        return chunks

    def get_parents_by_ids(self, parent_ids: list[str]) -> dict[str, ParentChunk]:
        if not parent_ids:
            return {}
        placeholders = ",".join("?" for _ in parent_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM parent_chunks WHERE parent_id IN ({placeholders})",
                parent_ids,
            ).fetchall()
        return {r["parent_id"]: _row_to_parent(r) for r in rows}
