"""Pydantic v2 数据契约（API 请求/响应 + 内部文档/切块/引用模型）"""
from typing import Literal, Optional
from pydantic import BaseModel, Field


class Section(BaseModel):
    """解析后的文档章节/页面单元"""
    title: str = ""
    page: Optional[int] = None
    content: str


class ParentChunk(BaseModel):
    """父块：用于命中后回填给 LLM 的完整上下文"""
    parent_id: str
    doc_id: str
    filename: str
    section: str = ""
    page: Optional[int] = None
    content: str
    category: str = "通用"
    allowed_roles: list[str] = Field(default_factory=lambda: ["*"])


class ChildChunk(BaseModel):
    """子块：粒度更小，用于高精度 BM25 + 向量检索"""
    chunk_id: str
    parent_id: str
    doc_id: str
    filename: str
    section: str = ""
    page: Optional[int] = None
    content: str
    category: str = "通用"
    allowed_roles: list[str] = Field(default_factory=lambda: ["*"])


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    category: str
    sha256: str
    parent_count: int
    child_count: int
    updated_at: str
    allowed_roles: list[str] = Field(default_factory=lambda: ["*"])


class IngestResponse(BaseModel):
    status: Literal["indexed", "updated", "skipped_unchanged"]
    doc_id: str
    filename: str
    parent_chunks: int
    child_chunks: int
    vector_indexed: bool
    allowed_roles: list[str] = Field(default_factory=lambda: ["*"])


class IngestJobInfo(BaseModel):
    job_id: str
    filename: str
    category: str = "通用"
    allowed_roles: list[str] = Field(default_factory=lambda: ["*"])
    status: Literal["pending", "parsing", "embedding", "completed", "failed"]
    result_status: Optional[str] = None
    doc_id: Optional[str] = None
    parent_chunks: int = 0
    child_chunks: int = 0
    vector_indexed: bool = False
    error: str = ""
    created_at: str
    updated_at: str


class RetrievedContext(BaseModel):
    parent_id: str
    chunk_id: str
    doc_id: str
    filename: str
    section: str = ""
    page: Optional[int] = None
    category: str = "通用"
    matched_child: str
    parent_content: str
    score: float
    bm25_rank: Optional[int] = None
    vector_rank: Optional[int] = None
    vector_score: Optional[float] = None
    rerank_score: Optional[float] = None

    def citation_label(self) -> str:
        loc = []
        if self.section:
            loc.append(self.section)
        if self.page is not None:
            loc.append(f"第{self.page}页")
        suffix = f"#{' / '.join(loc)}" if loc else ""
        return f"[{self.filename}{suffix}]"


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list)
    category: Optional[str] = Field(None, description="可选：按知识库分类过滤")
    user_role: Optional[str] = Field(None, description="用户角色（用于 RBAC 检索前权限过滤，如 employee/rd/ops/hr/finance/admin）")
    top_k: int = Field(5, ge=1, le=20)
    use_rewrite: bool = Field(True, description="是否开启多轮指代消解/Query改写")
    use_rerank: bool = Field(True, description="是否开启 Cross-Encoder 精排")


class Citation(BaseModel):
    label: str
    filename: str
    section: str = ""
    page: Optional[int] = None
    score: float
    snippet: str


class ChatResponse(BaseModel):
    trace_id: str = ""
    answer: str
    rewritten_query: str
    refused: bool = False
    retrieval_mode: str
    citations: list[Citation] = Field(default_factory=list)
    latency_ms: int


class FeedbackRequest(BaseModel):
    trace_id: str = Field(..., min_length=4, max_length=64)
    rating: Literal[1, -1]
    comment: str = Field("", max_length=500)


class AuditLogEntry(BaseModel):
    trace_id: str
    created_at: str
    user_role: str
    query: str
    rewritten_query: str
    category: Optional[str] = None
    retrieval_mode: str
    refused: bool
    top1_file: Optional[str] = None
    top1_score: Optional[float] = None
    citation_count: int
    ttft_ms: Optional[int] = None
    latency_ms: int
    feedback: Optional[int] = None
    feedback_comment: str = ""


class MetricsResponse(BaseModel):
    total_queries: int
    refused_count: int
    refusal_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_ttft_ms: float
    feedback_total: int
    thumbs_up: int
    thumbs_down: int
    satisfaction_rate: Optional[float] = None
    mode_distribution: dict[str, int] = Field(default_factory=dict)
    role_distribution: dict[str, int] = Field(default_factory=dict)
