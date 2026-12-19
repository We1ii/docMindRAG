from app.ingestion.pipeline import IngestionPipeline
from app.retrieval import embeddings, hybrid, reranker
from app.retrieval.bm25 import rrf_fuse
from app.retrieval.vector_store import VectorStore
from app.store.doc_store import DocStore


def test_rrf_fuse_combines_ranks():
    fused = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]], k=60)
    # a(rank1+rank2) 与 b(rank2+rank1) 分数相等且高于仅出现一次的 c/d
    top2 = {x[0] for x in fused[:2]}
    assert top2 == {"a", "b"}
    assert fused[0][1] > fused[2][1]


def test_two_stage_hybrid_with_qdrant_and_rerank(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "mock-embed")
    monkeypatch.setenv("EMBEDDING_API_KEY", "mock-key")
    monkeypatch.setenv("RERANK_MODEL", "mock-rerank")
    monkeypatch.setenv("RERANK_BASE_URL", "https://mock.local/v1")
    monkeypatch.setenv("RERANK_API_KEY", "mock-key")

    # 确定性 4 维伪向量：按关键词映射到不同方向
    def fake_embed(texts, retries=3):
        vecs = []
        for t in texts:
            v = [
                1.0 if ("住宿" in t or "北京" in t) else 0.05,
                1.0 if ("502" in t or "回滚" in t) else 0.05,
                1.0 if ("Redis" in t or "SCAN" in t) else 0.05,
                0.1,
            ]
            vecs.append(v)
        return vecs

    def fake_rerank(query, documents, top_n=5, timeout=20.0):
        scored = [
            (i, 0.92 if "550" in doc else 0.12)
            for i, doc in enumerate(documents)
        ]
        scored.sort(key=lambda x: -x[1])
        return scored[:top_n]

    monkeypatch.setattr(embeddings, "embed_texts", fake_embed)
    monkeypatch.setattr("app.ingestion.pipeline.embed_texts", fake_embed)
    monkeypatch.setattr(hybrid, "embed_texts", fake_embed)
    monkeypatch.setattr(hybrid, "rerank", fake_rerank)

    doc_store = DocStore(db_path=str(tmp_path / "docmind.db"))
    vec_store = VectorStore(url="", path=str(tmp_path / "qdrant"))
    pipeline = IngestionPipeline(doc_store, vec_store)

    pipeline.ingest_bytes(
        "travel.md",
        "# 差旅制度\n\n## 住宿标准\n\n北京出差住宿上限 550 元/晚。".encode("utf-8"),
        category="行政制度",
    )
    pipeline.ingest_bytes(
        "ops.md",
        "# 运维手册\n\n## 502 排查\n\n502 暴增时先回滚，Redis 禁止用 KEYS * 改用 SCAN。".encode("utf-8"),
        category="运维SOP",
    )

    retriever = hybrid.HybridRetriever(doc_store, vec_store)
    contexts, mode = retriever.retrieve("北京出差住宿上限是多少", top_k=3)
    assert mode == "hybrid+rerank"
    assert len(contexts) >= 1
    assert contexts[0].filename == "travel.md"
    assert contexts[0].rerank_score == 0.92
    assert "550" in contexts[0].parent_content

    # 验证 Metadata 分类过滤
    ops_only, _ = retriever.retrieve("Redis 告警怎么排查", top_k=3, category="运维SOP", use_rerank=False)
    assert all(c.category == "运维SOP" for c in ops_only)
    vec_store.close()


def test_bm25_memory_cache_hits_and_invalidates_on_update(tmp_path, monkeypatch):
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("RERANK_MODEL", raising=False)

    doc_store = DocStore(db_path=str(tmp_path / "docmind.db"))
    vec_store = VectorStore(url="", path=str(tmp_path / "qdrant"))
    pipeline = IngestionPipeline(doc_store, vec_store)
    pipeline.ingest_bytes("a.md", "# 制度\n\n北京住宿上限 550 元。".encode("utf-8"))

    retriever = hybrid.HybridRetriever(doc_store, vec_store)
    ctx1, _ = retriever.retrieve("北京住宿", top_k=3, use_vector=False, use_rerank=False)
    assert len(ctx1) == 1
    assert retriever.bm25_cache_builds == 1
    assert retriever.bm25_cache_hits == 0

    # 第二次查询命中内存倒排索引缓存，不重复建索引
    ctx2, _ = retriever.retrieve("北京住宿", top_k=3, use_vector=False, use_rerank=False)
    assert len(ctx2) == 1
    assert retriever.bm25_cache_builds == 1
    assert retriever.bm25_cache_hits == 1

    # 新增文档后 corpus_version 变化 -> 自动失效并重建缓存
    pipeline.ingest_bytes("b.md", "# 运维\n\n错误码 ERR_PAY_5003 禁止立即重试扣款。".encode("utf-8"))
    ctx3, _ = retriever.retrieve("ERR_PAY_5003", top_k=3, use_vector=False, use_rerank=False)
    assert retriever.bm25_cache_builds == 2
    assert any(c.filename == "b.md" for c in ctx3)
    vec_store.close()
