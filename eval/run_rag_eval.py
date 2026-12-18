#!/usr/bin/env python3
"""
RAG 分层消融评测脚本（Retrieval Ablation + Grounded QA Eval）：

对比不同检索配置在 qa_dataset.json 上的核心指标：
  - Hit@1 / Hit@K（Top-K 召回命中率，要求命中正确源文件且包含期望关键词）
  - MRR（Mean Reciprocal Rank，平均倒数排名）

用法：
  python eval/run_rag_eval.py                  # 跑当前已启用能力的消融对比（自动检测 Embedding/Rerank）
  python eval/run_rag_eval.py --modes bm25     # 仅跑 BM25（零外部 API 开销）
  python eval/run_rag_eval.py --top-k 5 --report eval/report.json
"""
import argparse
import json
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.retrieval.embeddings import is_embedding_enabled  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402
from app.retrieval.reranker import is_rerank_enabled  # noqa: E402
from app.retrieval.vector_store import VectorStore  # noqa: E402
from app.store.doc_store import DocStore  # noqa: E402

DATASET_PATH = os.path.join(ROOT, "eval", "qa_dataset.json")
DEFAULT_REPORT = os.path.join(ROOT, "eval", "report.json")

MODE_FLAGS = {
    "bm25": dict(use_bm25=True, use_vector=False, use_rerank=False),
    "vector": dict(use_bm25=False, use_vector=True, use_rerank=False),
    "hybrid": dict(use_bm25=True, use_vector=True, use_rerank=False),
    "hybrid+rerank": dict(use_bm25=True, use_vector=True, use_rerank=True),
}


def _match_rank(case: dict, contexts) -> int | None:
    expect_file = case.get("expect_file")
    expect_kws = case.get("expect_keywords") or []
    for idx, ctx in enumerate(contexts, start=1):
        if expect_file and ctx.filename != expect_file:
            continue
        if all(kw.lower() in ctx.parent_content.lower() for kw in expect_kws):
            return idx
    return None


def eval_mode(retriever: HybridRetriever, cases: list[dict], mode_name: str, top_k: int) -> dict:
    flags = MODE_FLAGS[mode_name]
    pos_cases = [c for c in cases if not c.get("expect_refuse")]
    hit1 = 0
    hitk = 0
    mrr_sum = 0.0
    details = []

    for c in pos_cases:
        contexts, actual_mode = retriever.retrieve(c["query"], top_k=top_k, **flags)
        rank = _match_rank(c, contexts)
        if rank == 1:
            hit1 += 1
        if rank is not None:
            hitk += 1
            mrr_sum += 1.0 / rank
        details.append({
            "id": c["id"],
            "rank": rank,
            "actual_mode": actual_mode,
            "top1_file": contexts[0].filename if contexts else None,
            "top1_score": contexts[0].score if contexts else None,
        })

    n = len(pos_cases) or 1
    return {
        "mode": mode_name,
        "cases": len(pos_cases),
        "hit_at_1": round(hit1 / n, 4),
        "hit_at_k": round(hitk / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser(description="DocMindRAG 检索消融评测")
    parser.add_argument("--modes", default="", help="逗号分隔模式，如 bm25,vector,hybrid,hybrid+rerank")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    args = parser.parse_args()

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        cases = json.load(f)["cases"]

    if args.modes:
        modes = [m.strip() for m in args.modes.split(",") if m.strip() in MODE_FLAGS]
    else:
        modes = ["bm25"]
        if is_embedding_enabled():
            modes.extend(["vector", "hybrid"])
            if is_rerank_enabled():
                modes.append("hybrid+rerank")

    doc_store = DocStore()
    if not doc_store.list_documents():
        print("❌ 知识库为空，请先运行：python scripts/ingest_samples.py")
        return 1

    vec_store = VectorStore()
    retriever = HybridRetriever(doc_store, vec_store)

    summary = []
    print(f"运行 RAG 消融评测 | top_k={args.top_k} | 模式={modes}\n")
    print(f"{'模式':<16} {'Hit@1':>8} {'Hit@' + str(args.top_k):>8} {'MRR':>8}")
    print("-" * 44)
    for m in modes:
        res = eval_mode(retriever, cases, m, args.top_k)
        summary.append(res)
        print(f"{m:<16} {res['hit_at_1']:>7.1%} {res['hit_at_k']:>7.1%} {res['mrr']:>8.4f}")

    vec_store.close()
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "top_k": args.top_k,
        "results": summary,
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n报告已保存至: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
