"""DocMindRAG FastAPI 服务入口"""
import os
from functools import lru_cache
from typing import Optional
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.generation.qa_engine import QAEngine
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.embeddings import is_embedding_enabled
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import is_rerank_enabled
from app.retrieval.vector_store import VectorStore
from app.schemas import (
    AuditLogEntry,
    ChatRequest,
    ChatResponse,
    DocumentInfo,
    FeedbackRequest,
    IngestJobInfo,
    IngestResponse,
    MetricsResponse,
)
from app.store.audit_store import AuditStore
from app.store.doc_store import DocStore
from app.store.job_store import JobStore

app = FastAPI(
    title="DocMindRAG — 企业级文档知识库问答 API",
    description="支持 Parent-Child 父子切块、Qdrant + BM25 + RRF + Cross-Encoder 两阶段检索、Query 改写与严格出处引用。",
    version="1.0.0",
)

_STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.isdir(_STATIC_DIR):
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index():
    index_path = os.path.join(_STATIC_DIR, "index.html")
    if not os.path.isfile(index_path):
        raise HTTPException(status_code=404, detail="Web UI 未找到")
    return FileResponse(index_path)


class ServiceContainer:
    def __init__(self, doc_store: DocStore, vector_store: VectorStore, llm_client=None):
        self.doc_store = doc_store
        self.vector_store = vector_store
        self.audit_store = AuditStore(db_path=doc_store.db_path)
        self.job_store = JobStore(db_path=doc_store.db_path)
        self.pipeline = IngestionPipeline(doc_store, vector_store)
        self.retriever = HybridRetriever(doc_store, vector_store)
        self.qa_engine = QAEngine(self.retriever, llm_client=llm_client, audit_store=self.audit_store)


@lru_cache(maxsize=1)
def get_services() -> ServiceContainer:
    return ServiceContainer(DocStore(), VectorStore())


@app.get("/health")
def health(svc: ServiceContainer = Depends(get_services)):
    s = get_settings()
    return {
        "status": "ok",
        "documents": len(svc.doc_store.list_documents()),
        "embedding_enabled": is_embedding_enabled(),
        "rerank_enabled": is_rerank_enabled(),
        "qdrant_mode": "server" if s.qdrant_url else "local_embedded",
    }


@app.get("/api/documents", response_model=list[DocumentInfo])
def list_documents(
    x_user_role: Optional[str] = Header(None, alias="X-User-Role"),
    svc: ServiceContainer = Depends(get_services),
):
    return svc.doc_store.list_documents(user_role=x_user_role)


@app.post("/api/documents/upload", response_model=IngestResponse)
async def upload_document(
    file: UploadFile = File(...),
    category: str = Form("通用"),
    allowed_roles: str = Form("*"),
    force: bool = Form(False),
    svc: ServiceContainer = Depends(get_services),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="上传文件为空")
    try:
        return svc.pipeline.ingest_bytes(
            file.filename,
            raw,
            category=category,
            allowed_roles=allowed_roles,
            force=force,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))


def _run_ingest_job(
    svc: ServiceContainer,
    job_id: str,
    filename: str,
    raw: bytes,
    category: str,
    allowed_roles: str,
    force: bool,
) -> None:
    try:
        res = svc.pipeline.ingest_bytes(
            filename,
            raw,
            category=category,
            allowed_roles=allowed_roles,
            force=force,
            on_stage=lambda st: svc.job_store.update_job(job_id, status=st),
        )
        svc.job_store.update_job(
            job_id,
            status="completed",
            result_status=res.status,
            doc_id=res.doc_id,
            parent_chunks=res.parent_chunks,
            child_chunks=res.child_chunks,
            vector_indexed=res.vector_indexed,
        )
    except Exception as e:
        svc.job_store.update_job(job_id, status="failed", error=str(e))


@app.post("/api/documents/upload/async", response_model=IngestJobInfo, status_code=202)
async def upload_document_async(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    category: str = Form("通用"),
    allowed_roles: str = Form("*"),
    force: bool = Form(False),
    svc: ServiceContainer = Depends(get_services),
):
    """异步文档上传：立即返回 202 + job_id，后台执行解析、切块与向量化，防大文件请求超时"""
    if not file.filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="上传文件为空")
    job = svc.job_store.create_job(file.filename, category=category, allowed_roles=allowed_roles)
    background_tasks.add_task(
        _run_ingest_job, svc, job.job_id, file.filename, raw, category, allowed_roles, force
    )
    return job


@app.get("/api/jobs", response_model=list[IngestJobInfo])
def list_jobs(
    limit: int = Query(20, ge=1, le=100),
    svc: ServiceContainer = Depends(get_services),
):
    return svc.job_store.list_jobs(limit=limit)


@app.get("/api/jobs/{job_id}", response_model=IngestJobInfo)
def get_job(job_id: str, svc: ServiceContainer = Depends(get_services)):
    job = svc.job_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"未找到入库任务: {job_id}")
    return job


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str, svc: ServiceContainer = Depends(get_services)):
    deleted = svc.pipeline.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"未找到文档: {doc_id}")
    return {"status": "deleted", "doc_id": doc_id}


def _resolve_role(req: ChatRequest, header_role: Optional[str]) -> ChatRequest:
    if not req.user_role and header_role:
        return req.model_copy(update={"user_role": header_role})
    return req


@app.post("/api/chat", response_model=ChatResponse)
def chat(
    req: ChatRequest,
    x_user_role: Optional[str] = Header(None, alias="X-User-Role"),
    svc: ServiceContainer = Depends(get_services),
):
    try:
        return svc.qa_engine.answer(_resolve_role(req, x_user_role))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat/stream")
def chat_stream(
    req: ChatRequest,
    x_user_role: Optional[str] = Header(None, alias="X-User-Role"),
    svc: ServiceContainer = Depends(get_services),
):
    return StreamingResponse(
        svc.qa_engine.stream_answer(_resolve_role(req, x_user_role)),
        media_type="text/event-stream",
    )


@app.post("/api/feedback")
def submit_feedback(req: FeedbackRequest, svc: ServiceContainer = Depends(get_services)):
    ok = svc.audit_store.set_feedback(req.trace_id, req.rating, req.comment)
    if not ok:
        raise HTTPException(status_code=404, detail=f"未找到对应问答记录: {req.trace_id}")
    return {"status": "recorded", "trace_id": req.trace_id, "rating": req.rating}


@app.get("/api/metrics", response_model=MetricsResponse)
def get_metrics(svc: ServiceContainer = Depends(get_services)):
    return svc.audit_store.get_metrics()


@app.get("/api/audit/logs", response_model=list[AuditLogEntry])
def list_audit_logs(
    limit: int = Query(30, ge=1, le=200),
    only_bad_cases: bool = Query(False),
    svc: ServiceContainer = Depends(get_services),
):
    return svc.audit_store.list_logs(limit=limit, only_bad_cases=only_bad_cases)
