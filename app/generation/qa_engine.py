"""
可信问答生成引擎（Grounded QA Engine）：
  - 严格依据检索到的 Parent Chunk 回答，并在关键结论后标注引用 [文件名#章节]
  - 低置信度拒答门控（Reranker/向量分过低或无命中时直接拒答，杜绝幻觉）
  - 支持同步接口与 SSE 流式接口
"""
import json
import time
import uuid
from typing import Iterator, Optional

from app.config import get_settings
from app.generation.query_rewrite import rewrite_query
from app.retrieval.hybrid import HybridRetriever
from app.schemas import ChatRequest, ChatResponse, Citation, RetrievedContext
from app.store.audit_store import AuditStore

REFUSAL_MESSAGE = "抱歉，当前知识库中未检索到足够相关的权威文档，无法确定答案，建议补充相关文档或更换关键词重试。"

_QA_SYSTEM_PROMPT = """你是企业级知识库问答助手 DocMindRAG。你必须严格遵守以下规则：
1. 只能根据下方【参考文档】中的事实回答问题，禁止编造文档中未提及的数字、流程或条款。
2. 每个关键结论或数据后必须附带对应出处标签，格式与参考文档标题一致，例如 [01_差旅与报销管理制度.md#二、住宿标准]。
3. 如果【参考文档】不足以回答用户问题，请直接明确说明“当前知识库未收录相关信息”，不要猜测。
4. 回答使用清晰简洁的中文，条理分明。"""


def _build_context_block(contexts: list[RetrievedContext]) -> str:
    blocks = []
    for idx, ctx in enumerate(contexts, start=1):
        blocks.append(f"### 参考片段 {idx} {ctx.citation_label()}\n{ctx.parent_content}")
    return "\n\n".join(blocks)


def _to_citations(contexts: list[RetrievedContext]) -> list[Citation]:
    return [
        Citation(
            label=c.citation_label(),
            filename=c.filename,
            section=c.section,
            page=c.page,
            score=c.score,
            snippet=c.matched_child[:180],
        )
        for c in contexts
    ]


def _should_refuse(contexts: list[RetrievedContext]) -> bool:
    """低置信度拒答门控：避免弱相关片段强行送入 LLM 诱发幻觉"""
    if not contexts:
        return True
    s = get_settings()
    top = contexts[0]
    if top.rerank_score is not None:
        return top.rerank_score < s.min_rerank_score
    if top.vector_score is not None and top.bm25_rank is None:
        return top.vector_score < s.min_vector_score
    return False


class QAEngine:
    def __init__(
        self,
        retriever: HybridRetriever,
        llm_client=None,
        audit_store: Optional[AuditStore] = None,
    ):
        self.retriever = retriever
        self._llm_client = llm_client
        self.audit_store = audit_store

    def _record_audit(
        self,
        *,
        trace_id: str,
        req: ChatRequest,
        rewritten: str,
        contexts: list[RetrievedContext],
        mode: str,
        refused: bool,
        ttft_ms: Optional[int],
        latency_ms: int,
    ) -> None:
        if self.audit_store is None:
            return
        top = contexts[0] if contexts else None
        try:
            self.audit_store.record(
                trace_id=trace_id,
                user_role=req.user_role or "admin",
                query=req.query,
                rewritten_query=rewritten,
                category=req.category,
                retrieval_mode=mode,
                refused=refused,
                top1_file=top.filename if top else None,
                top1_score=round(top.score, 4) if top else None,
                citation_count=0 if refused else len(contexts),
                ttft_ms=ttft_ms,
                latency_ms=latency_ms,
            )
        except Exception:
            # 审计落盘异常绝不影响主问答链路
            pass

    def _get_client(self):
        if self._llm_client is not None:
            return self._llm_client
        s = get_settings()
        if not s.llm_api_key:
            raise RuntimeError("未配置 LLM_API_KEY，请在 .env 中配置后重试")
        from openai import OpenAI
        return OpenAI(
            api_key=s.llm_api_key,
            base_url=s.llm_base_url or None,
            timeout=45.0,
            max_retries=1,
        )

    def _prepare(self, req: ChatRequest):
        rewritten = (
            rewrite_query(req.query, req.history, client=self._llm_client)
            if req.use_rewrite
            else req.query
        )
        contexts, mode = self.retriever.retrieve(
            rewritten,
            top_k=req.top_k,
            category=req.category,
            user_role=req.user_role,
            use_rerank=req.use_rerank,
        )
        refused = _should_refuse(contexts)
        return rewritten, contexts, mode, refused

    def _build_messages(self, query: str, contexts: list[RetrievedContext], history) -> list[dict]:
        msgs = [{"role": "system", "content": _QA_SYSTEM_PROMPT}]
        for m in history[-4:]:
            msgs.append({"role": m.role, "content": m.content})
        ctx_block = _build_context_block(contexts)
        msgs.append({
            "role": "user",
            "content": f"【参考文档】\n{ctx_block}\n\n【用户问题】\n{query}",
        })
        return msgs

    def answer(self, req: ChatRequest) -> ChatResponse:
        t0 = time.time()
        trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        rewritten, contexts, mode, refused = self._prepare(req)
        if refused:
            latency_ms = int((time.time() - t0) * 1000)
            self._record_audit(
                trace_id=trace_id,
                req=req,
                rewritten=rewritten,
                contexts=contexts,
                mode=mode,
                refused=True,
                ttft_ms=latency_ms,
                latency_ms=latency_ms,
            )
            return ChatResponse(
                trace_id=trace_id,
                answer=REFUSAL_MESSAGE,
                rewritten_query=rewritten,
                refused=True,
                retrieval_mode=mode,
                citations=[],
                latency_ms=latency_ms,
            )

        client = self._get_client()
        s = get_settings()
        resp = client.chat.completions.create(
            model=s.llm_model,
            messages=self._build_messages(rewritten, contexts, req.history),
            temperature=0.2,
        )
        text = (resp.choices[0].message.content or "").strip()
        latency_ms = int((time.time() - t0) * 1000)
        self._record_audit(
            trace_id=trace_id,
            req=req,
            rewritten=rewritten,
            contexts=contexts,
            mode=mode,
            refused=False,
            ttft_ms=latency_ms,
            latency_ms=latency_ms,
        )
        return ChatResponse(
            trace_id=trace_id,
            answer=text,
            rewritten_query=rewritten,
            refused=False,
            retrieval_mode=mode,
            citations=_to_citations(contexts),
            latency_ms=latency_ms,
        )

    def stream_answer(self, req: ChatRequest) -> Iterator[str]:
        """SSE 事件流生成器：依次输出 meta、delta、done"""
        t0 = time.time()
        trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        rewritten, contexts, mode, refused = self._prepare(req)
        citations = [] if refused else [c.model_dump() for c in _to_citations(contexts)]

        yield "data: " + json.dumps(
            {
                "type": "meta",
                "trace_id": trace_id,
                "rewritten_query": rewritten,
                "retrieval_mode": mode,
                "refused": refused,
                "citations": citations,
            },
            ensure_ascii=False,
        ) + "\n\n"

        if refused:
            latency_ms = int((time.time() - t0) * 1000)
            self._record_audit(
                trace_id=trace_id,
                req=req,
                rewritten=rewritten,
                contexts=contexts,
                mode=mode,
                refused=True,
                ttft_ms=latency_ms,
                latency_ms=latency_ms,
            )
            yield "data: " + json.dumps({"type": "delta", "content": REFUSAL_MESSAGE}, ensure_ascii=False) + "\n\n"
            yield "data: " + json.dumps({"type": "done", "trace_id": trace_id, "latency_ms": latency_ms}) + "\n\n"
            return

        client = self._get_client()
        s = get_settings()
        stream = client.chat.completions.create(
            model=s.llm_model,
            messages=self._build_messages(rewritten, contexts, req.history),
            temperature=0.2,
            stream=True,
        )
        ttft_ms: Optional[int] = None
        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            piece = getattr(delta, "content", None) if delta else None
            if piece:
                if ttft_ms is None:
                    ttft_ms = int((time.time() - t0) * 1000)
                yield "data: " + json.dumps({"type": "delta", "content": piece}, ensure_ascii=False) + "\n\n"

        latency_ms = int((time.time() - t0) * 1000)
        self._record_audit(
            trace_id=trace_id,
            req=req,
            rewritten=rewritten,
            contexts=contexts,
            mode=mode,
            refused=False,
            ttft_ms=ttft_ms or latency_ms,
            latency_ms=latency_ms,
        )
        yield "data: " + json.dumps(
            {"type": "done", "trace_id": trace_id, "ttft_ms": ttft_ms or latency_ms, "latency_ms": latency_ms}
        ) + "\n\n"
