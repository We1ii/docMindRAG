"""问答审计日志与可观测性存储（SQLite）：记录全链路 trace_id、延迟、拒答状态与用户 👍/👎 反馈"""
import os
import sqlite3
from collections import Counter
from datetime import datetime
from typing import Optional

from app.config import get_settings
from app.schemas import AuditLogEntry, MetricsResponse

_AUDIT_SCHEMA = """
CREATE TABLE IF NOT EXISTS qa_audit_logs (
    trace_id         TEXT PRIMARY KEY,
    created_at       TEXT NOT NULL,
    user_role        TEXT NOT NULL DEFAULT 'admin',
    query            TEXT NOT NULL,
    rewritten_query  TEXT NOT NULL,
    category         TEXT,
    retrieval_mode   TEXT NOT NULL,
    refused          INTEGER NOT NULL DEFAULT 0,
    top1_file        TEXT,
    top1_score       REAL,
    citation_count   INTEGER NOT NULL DEFAULT 0,
    ttft_ms          INTEGER,
    latency_ms       INTEGER NOT NULL DEFAULT 0,
    feedback         INTEGER,
    feedback_comment TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_audit_created ON qa_audit_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_feedback ON qa_audit_logs(feedback);
"""


def _percentile(values: list[int], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))
    return round(float(xs[idx]), 1)


class AuditStore:
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or get_settings().db_path

    def _connect(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.executescript(_AUDIT_SCHEMA)
        return conn

    def record(
        self,
        *,
        trace_id: str,
        user_role: str,
        query: str,
        rewritten_query: str,
        category: Optional[str],
        retrieval_mode: str,
        refused: bool,
        top1_file: Optional[str],
        top1_score: Optional[float],
        citation_count: int,
        ttft_ms: Optional[int],
        latency_ms: int,
    ) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO qa_audit_logs (
                    trace_id, created_at, user_role, query, rewritten_query, category,
                    retrieval_mode, refused, top1_file, top1_score, citation_count,
                    ttft_ms, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    now,
                    user_role or "admin",
                    query,
                    rewritten_query,
                    category,
                    retrieval_mode,
                    1 if refused else 0,
                    top1_file,
                    top1_score,
                    citation_count,
                    ttft_ms,
                    latency_ms,
                ),
            )

    def set_feedback(self, trace_id: str, rating: int, comment: str = "") -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE qa_audit_logs SET feedback = ?, feedback_comment = ? WHERE trace_id = ?",
                (rating, comment.strip(), trace_id),
            )
            return cur.rowcount > 0

    def list_logs(self, limit: int = 30, only_bad_cases: bool = False) -> list[AuditLogEntry]:
        limit = max(1, min(200, limit))
        sql = "SELECT * FROM qa_audit_logs"
        if only_bad_cases:
            sql += " WHERE feedback = -1 OR refused = 1"
        sql += " ORDER BY created_at DESC LIMIT ?"
        with self._connect() as conn:
            rows = conn.execute(sql, (limit,)).fetchall()
        entries: list[AuditLogEntry] = []
        for r in rows:
            d = dict(r)
            d["refused"] = bool(d["refused"])
            entries.append(AuditLogEntry(**d))
        return entries

    def get_metrics(self) -> MetricsResponse:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT user_role, retrieval_mode, refused, ttft_ms, latency_ms, feedback FROM qa_audit_logs"
            ).fetchall()

        total = len(rows)
        if total == 0:
            return MetricsResponse(
                total_queries=0,
                refused_count=0,
                refusal_rate=0.0,
                p50_latency_ms=0.0,
                p95_latency_ms=0.0,
                avg_ttft_ms=0.0,
                feedback_total=0,
                thumbs_up=0,
                thumbs_down=0,
                satisfaction_rate=None,
                mode_distribution={},
                role_distribution={},
            )

        refused_cnt = sum(1 for r in rows if r["refused"])
        latencies = [int(r["latency_ms"]) for r in rows if r["latency_ms"] is not None]
        ttfts = [int(r["ttft_ms"]) for r in rows if r["ttft_ms"] is not None]
        thumbs_up = sum(1 for r in rows if r["feedback"] == 1)
        thumbs_down = sum(1 for r in rows if r["feedback"] == -1)
        fb_total = thumbs_up + thumbs_down
        mode_dist = Counter(r["retrieval_mode"] for r in rows)
        role_dist = Counter(r["user_role"] for r in rows)

        return MetricsResponse(
            total_queries=total,
            refused_count=refused_cnt,
            refusal_rate=round(refused_cnt / total, 4),
            p50_latency_ms=_percentile(latencies, 50),
            p95_latency_ms=_percentile(latencies, 95),
            avg_ttft_ms=round(sum(ttfts) / len(ttfts), 1) if ttfts else 0.0,
            feedback_total=fb_total,
            thumbs_up=thumbs_up,
            thumbs_down=thumbs_down,
            satisfaction_rate=round(thumbs_up / fb_total, 4) if fb_total else None,
            mode_distribution=dict(mode_dist),
            role_distribution=dict(role_dist),
        )
