"""
可信问答生成引擎（Grounded QA Engine）：
  - 严格依据检索到的 Parent Chunk 回答，并在关键结论后标注引用 [文件名#章节]
  - 低置信度拒答门控（Reranker/向量分过低或无命中时直接拒答，杜绝幻觉）
  - 支持同步接口与 SSE 流式接口
"""
import json
import time
from typing import Iterator

from app.config import get_settings
from app.generation.query_rewrite import rewrite_query
from app.retrieval.hybrid import HybridRetriever
from app.schemas import ChatRequest, ChatResponse, Citation, RetrievedContext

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
    def __init__(self, retriever: HybridRetriever, llm_client=None):
        self.retriever = retriever
        self._llm_client = llm_client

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
        rewritten, contexts, mode, refused = self._prepare(req)
        if refused:
            return ChatResponse(
                answer=REFUSAL_MESSAGE,
                rewritten_query=rewritten,
                refused=True,
                retrieval_mode=mode,
                citations=[],
                latency_ms=int((time.time() - t0) * 1000),
            )

        client = self._get_client()
        s = get_settings()
        resp = client.chat.completions.create(
            model=s.llm_model,
            messages=self._build_messages(rewritten, contexts, req.history),
            temperature=0.2,
        )
        text = (resp.choices[0].message.content or "").strip()
        return ChatResponse(
            answer=text,
            rewritten_query=rewritten,
            refused=False,
            retrieval_mode=mode,
            citations=_to_citations(contexts),
            latency_ms=int((time.time() - t0) * 1000),
        )

    def stream_answer(self, req: ChatRequest) -> Iterator[str]:
        """SSE 事件流生成器：依次输出 meta、delta、done"""
        t0 = time.time()
        rewritten, contexts, mode, refused = self._prepare(req)
        citations = [] if refused else [c.model_dump() for c in _to_citations(contexts)]

        yield "data: " + json.dumps(
            {
                "type": "meta",
                "rewritten_query": rewritten,
                "retrieval_mode": mode,
                "refused": refused,
                "citations": citations,
            },
            ensure_ascii=False,
        ) + "\n\n"

        if refused:
            yield "data: " + json.dumps({"type": "delta", "content": REFUSAL_MESSAGE}, ensure_ascii=False) + "\n\n"
            yield "data: " + json.dumps({"type": "done", "latency_ms": int((time.time() - t0) * 1000)}) + "\n\n"
            return

        client = self._get_client()
        s = get_settings()
        stream = client.chat.completions.create(
            model=s.llm_model,
            messages=self._build_messages(rewritten, contexts, req.history),
            temperature=0.2,
            stream=True,
        )
        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            piece = getattr(delta, "content", None) if delta else None
            if piece:
                yield "data: " + json.dumps({"type": "delta", "content": piece}, ensure_ascii=False) + "\n\n"

        yield "data: " + json.dumps({"type": "done", "latency_ms": int((time.time() - t0) * 1000)}) + "\n\n"
