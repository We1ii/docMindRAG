"""
两阶段混合检索引擎（Two-Stage Hybrid Retrieval + Parent-Child Hydration）：
  Stage 1（粗排）：BM25 稀疏检索 + Qdrant 向量稠密检索 → RRF 倒排融合
  Stage 2（精排）：Cross-Encoder Reranker 语义重排（未配置/异常时平滑降级）
  Stage 3（回填）：按 parent_id 去重并回填完整 Parent Chunk 上下文给生成层
"""
import logging
import threading
from typing import Optional

from app.retrieval.bm25 import BM25Index, rrf_fuse
from app.retrieval.embeddings import embed_texts, is_embedding_enabled
from app.retrieval.reranker import is_rerank_enabled, rerank
from app.retrieval.vector_store import VectorStore
from app.schemas import ChildChunk, RetrievedContext
from app.store.doc_store import DocStore, can_access

logger = logging.getLogger("docmind.retrieval")


class HybridRetriever:
    def __init__(self, doc_store: DocStore, vector_store: VectorStore):
        self.doc_store = doc_store
        self.vector_store = vector_store
        self._lock = threading.RLock()
        self._cache_version: Optional[str] = None
        self._cached_chunks: list[ChildChunk] = []
        self._cached_bm25: Optional[BM25Index] = None
        self.bm25_cache_builds: int = 0
        self.bm25_cache_hits: int = 0

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cache_version = None
            self._cached_chunks = []
            self._cached_bm25 = None

    def _get_cached_corpus(self) -> tuple[list[ChildChunk], BM25Index]:
        ver = self.doc_store.corpus_version()
        with self._lock:
            if self._cache_version == ver and self._cached_bm25 is not None:
                self.bm25_cache_hits += 1
                return self._cached_chunks, self._cached_bm25
            all_chunks = self.doc_store.list_child_chunks()
            bm25_idx = BM25Index(all_chunks)
            self._cache_version = ver
            self._cached_chunks = all_chunks
            self._cached_bm25 = bm25_idx
            self.bm25_cache_builds += 1
            return all_chunks, bm25_idx

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        category: Optional[str] = None,
        user_role: Optional[str] = None,
        use_vector: bool = True,
        use_bm25: bool = True,
        use_rerank: bool = True,
        rrf_k: int = 60,
    ) -> tuple[list[RetrievedContext], str]:
        """
        返回 (contexts, retrieval_mode)。
        支持 category / user_role 检索前过滤（Pre-filtering）以及 use_vector / use_bm25 / use_rerank 消融开关。
        """
        all_chunks, bm25_idx = self._get_cached_corpus()
        if not all_chunks:
            return [], "empty"

        # 检索前权限与分类过滤（Pre-filtering）
        filtered_chunks = [
            c
            for c in all_chunks
            if (not category or c.category == category)
            and (not user_role or can_access(user_role, c.allowed_roles))
        ]
        if not filtered_chunks:
            return [], "empty"

        by_id: dict[str, ChildChunk] = {c.chunk_id: c for c in filtered_chunks}
        allowed_ids: Optional[set[str]] = (
            set(by_id.keys()) if len(filtered_chunks) < len(all_chunks) else None
        )
        recall_k = max(top_k * 4, 20)

        # ---- Stage 1A: BM25 稀疏召回（命中内存倒排索引缓存） ----
        bm25_hits: list[tuple[ChildChunk, float]] = []
        if use_bm25:
            bm25_hits = bm25_idx.search(query, top_k=recall_k, allowed_ids=allowed_ids)
        bm25_ranks = {c.chunk_id: idx + 1 for idx, (c, _) in enumerate(bm25_hits)}

        # ---- Stage 1B: Qdrant 稠密向量召回 ----
        vec_hits: list[tuple[str, float]] = []
        vec_active = False
        if use_vector and is_embedding_enabled():
            try:
                q_vec = embed_texts([query])[0]
                raw_vec = self.vector_store.search(
                    q_vec,
                    top_k=recall_k,
                    category=category,
                    user_role=user_role,
                )
                vec_hits = [(cid, sc) for cid, sc in raw_vec if cid in by_id]
                vec_active = bool(vec_hits)
            except Exception as e:
                logger.warning("向量通道异常，已降级为 BM25: %s", e)

        vec_ranks = {cid: idx + 1 for idx, (cid, _) in enumerate(vec_hits)}
        vec_scores = {cid: sc for cid, sc in vec_hits}

        # ---- Stage 1C: RRF 融合 ----
        ranked_lists: list[list[str]] = []
        if bm25_hits:
            ranked_lists.append([c.chunk_id for c, _ in bm25_hits])
        if vec_hits:
            ranked_lists.append([cid for cid, _ in vec_hits])

        if not ranked_lists:
            return [], "no_match"

        fused = rrf_fuse(ranked_lists, k=rrf_k)
        coarse_candidates = fused[: max(top_k * 3, 15)]

        if bm25_hits and vec_active:
            mode = "hybrid"
        elif vec_active:
            mode = "vector_only"
        else:
            mode = "bm25_only" if not use_vector else "bm25_fallback"

        # ---- Stage 2: Cross-Encoder 精排 ----
        rerank_scores: dict[str, float] = {}
        final_order: list[tuple[str, float]] = coarse_candidates

        if use_rerank and is_rerank_enabled() and coarse_candidates:
            cand_ids = [cid for cid, _ in coarse_candidates]
            cand_texts = [by_id[cid].content for cid in cand_ids]
            try:
                rr = rerank(query, cand_texts, top_n=len(cand_ids))
                if rr:
                    final_order = [(cand_ids[idx], sc) for idx, sc in rr]
                    rerank_scores = {cid: sc for cid, sc in final_order}
                    mode = f"{mode}+rerank"
            except Exception as e:
                logger.warning("Reranker 精排失败，降级使用粗排顺序: %s", e)

        # ---- Stage 3: Parent-Child 回填 + 按 parent_id 去重 ----
        selected_children: list[tuple[ChildChunk, float]] = []
        seen_parents: set[str] = set()
        for cid, sc in final_order:
            ch = by_id[cid]
            if ch.parent_id in seen_parents:
                continue
            seen_parents.add(ch.parent_id)
            selected_children.append((ch, sc))
            if len(selected_children) >= top_k:
                break

        parent_map = self.doc_store.get_parents_by_ids(
            [ch.parent_id for ch, _ in selected_children]
        )

        contexts: list[RetrievedContext] = []
        for ch, sc in selected_children:
            parent = parent_map.get(ch.parent_id)
            contexts.append(
                RetrievedContext(
                    parent_id=ch.parent_id,
                    chunk_id=ch.chunk_id,
                    doc_id=ch.doc_id,
                    filename=ch.filename,
                    section=ch.section,
                    page=ch.page,
                    category=ch.category,
                    matched_child=ch.content,
                    parent_content=parent.content if parent else ch.content,
                    score=sc,
                    bm25_rank=bm25_ranks.get(ch.chunk_id),
                    vector_rank=vec_ranks.get(ch.chunk_id),
                    vector_score=vec_scores.get(ch.chunk_id),
                    rerank_score=rerank_scores.get(ch.chunk_id),
                )
            )

        return contexts, mode
