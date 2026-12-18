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


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    category: str
    sha256: str
    parent_count: int
    child_count: int
    updated_at: str


class IngestResponse(BaseModel):
    status: Literal["indexed", "updated", "skipped_unchanged"]
    doc_id: str
    filename: str
    parent_chunks: int
    child_chunks: int
    vector_indexed: bool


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
    answer: str
    rewritten_query: str
    refused: bool = False
    retrieval_mode: str
    citations: list[Citation] = Field(default_factory=list)
    latency_ms: int
