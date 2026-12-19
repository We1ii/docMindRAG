"""异步文档入库任务存储（SQLite）：追踪 pending → parsing → embedding → completed / failed 状态机"""
import json
import os
import sqlite3
import uuid
from datetime import datetime
from typing import Optional

from app.config import get_settings
from app.schemas import IngestJobInfo
from app.store.doc_store import normalize_roles

_JOB_SCHEMA = """
CREATE TABLE IF NOT EXISTS ingest_jobs (
    job_id         TEXT PRIMARY KEY,
    filename       TEXT NOT NULL,
    category       TEXT NOT NULL DEFAULT '通用',
    allowed_roles  TEXT NOT NULL DEFAULT '["*"]',
    status         TEXT NOT NULL DEFAULT 'pending',
    result_status  TEXT,
    doc_id         TEXT,
    parent_chunks  INTEGER NOT NULL DEFAULT 0,
    child_chunks   INTEGER NOT NULL DEFAULT 0,
    vector_indexed INTEGER NOT NULL DEFAULT 0,
    error          TEXT NOT NULL DEFAULT '',
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON ingest_jobs(created_at DESC);
"""


def _row_to_job(row: sqlite3.Row) -> IngestJobInfo:
    d = dict(row)
    try:
        d["allowed_roles"] = json.loads(d.get("allowed_roles") or '["*"]')
    except Exception:
        d["allowed_roles"] = ["*"]
    d["vector_indexed"] = bool(d.get("vector_indexed"))
    return IngestJobInfo(**d)


class JobStore:
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or get_settings().db_path

    def _connect(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.executescript(_JOB_SCHEMA)
        return conn

    def create_job(
        self,
        filename: str,
        category: str = "通用",
        allowed_roles: Optional[list[str] | str] = None,
    ) -> IngestJobInfo:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        roles = normalize_roles(allowed_roles)
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ingest_jobs (
                    job_id, filename, category, allowed_roles, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'pending', ?, ?)
                """,
                (job_id, filename, category, json.dumps(roles, ensure_ascii=False), now, now),
            )
            row = conn.execute("SELECT * FROM ingest_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return _row_to_job(row)

    def update_job(
        self,
        job_id: str,
        *,
        status: str,
        result_status: Optional[str] = None,
        doc_id: Optional[str] = None,
        parent_chunks: Optional[int] = None,
        child_chunks: Optional[int] = None,
        vector_indexed: Optional[bool] = None,
        error: Optional[str] = None,
    ) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        sets = ["status = ?", "updated_at = ?"]
        params: list = [status, now]
        if result_status is not None:
            sets.append("result_status = ?")
            params.append(result_status)
        if doc_id is not None:
            sets.append("doc_id = ?")
            params.append(doc_id)
        if parent_chunks is not None:
            sets.append("parent_chunks = ?")
            params.append(parent_chunks)
        if child_chunks is not None:
            sets.append("child_chunks = ?")
            params.append(child_chunks)
        if vector_indexed is not None:
            sets.append("vector_indexed = ?")
            params.append(1 if vector_indexed else 0)
        if error is not None:
            sets.append("error = ?")
            params.append(error)
        params.append(job_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE ingest_jobs SET {', '.join(sets)} WHERE job_id = ?", params)

    def get_job(self, job_id: str) -> Optional[IngestJobInfo]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM ingest_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return _row_to_job(row) if row else None

    def list_jobs(self, limit: int = 20) -> list[IngestJobInfo]:
        limit = max(1, min(100, limit))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM ingest_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_row_to_job(r) for r in rows]
