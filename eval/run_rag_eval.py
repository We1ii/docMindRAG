#!/usr/bin/env python3
"""
DocMindRAG 分层消融与防幻觉评测脚本（Retrieval Ablation + Refusal Gate + Optional E2E QA Faithfulness）

评估指标：
  1. 检索消融（bm25 / vector / hybrid / hybrid+rerank）：
     - Hit@1 / Hit@K（Top-K 命中正确源文件且包含核心答案关键词）
     - MRR（Mean Reciprocal Rank）
     - 分场景明细（exact_code / colloquial / confusable / standard）
     - 检索延迟 P50 / P95（ms）
  2. 拒答门控评估（Refusal Gate）：
     - Refusal Acc（综合准确率）、TPR（负样本正确拒答率）、FPR（正样本误拒率）
  3. 端到端生成评估（可选 --eval-qa）：
     - 端到端拒答准确率、出处引用合规率 [文件名#...]、答案关键词覆盖率、LLM-as-a-Judge Faithfulness

用法：
  python eval/run_rag_eval.py                          # 自动跑已启用通道的 4 路消融 + 拒答门控
  python eval/run_rag_eval.py --modes bm25             # 仅跑 BM25（零外部 API 开销）
  python eval/run_rag_eval.py --eval-qa --qa-limit 16  # 额外跑端到端 QA + Faithfulness 评测
"""
import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.config import get_settings  # noqa: E402
from app.generation.qa_engine import QAEngine, _should_refuse  # noqa: E402
from app.retrieval import hybrid as hybrid_mod  # noqa: E402
from app.retrieval.embeddings import embed_texts, is_embedding_enabled  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402
from app.retrieval.reranker import is_rerank_enabled  # noqa: E402
from app.retrieval.vector_store import VectorStore  # noqa: E402
from app.schemas import ChatRequest  # noqa: E402
from app.store.doc_store import DocStore  # noqa: E402

DATASET_PATH = os.path.join(ROOT, "eval", "qa_dataset.json")
DEFAULT_REPORT = os.path.join(ROOT, "eval", "report.json")
_CITATION_RE = re.compile(r"\[[^\]]+\.(?:md|pdf|txt)(?:#[^\]]+)?\]", re.IGNORECASE)

MODE_FLAGS = {
    "bm25": dict(use_bm25=True, use_vector=False, use_rerank=False),
    "vector": dict(use_bm25=False, use_vector=True, use_rerank=False),
    "hybrid": dict(use_bm25=True, use_vector=True, use_rerank=False),
    "hybrid+rerank": dict(use_bm25=True, use_vector=True, use_rerank=True),
}


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))
    return round(xs[idx], 1)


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
    neg_cases = [c for c in cases if c.get("expect_refuse")]

    hit1 = 0
    hitk = 0
    mrr_sum = 0.0
    latencies_ms: list[float] = []
    by_cat: dict[str, dict[str, float]] = defaultdict(lambda: {"n": 0, "hit1": 0, "hitk": 0, "mrr": 0.0})

    # 拒答门控统计（正样本不应拒答，负样本应当拒答）
    pos_false_refuse = 0
    neg_true_refuse = 0
    details = []

    for c in pos_cases:
        t0 = time.perf_counter()
        contexts, actual_mode = retriever.retrieve(c["query"], top_k=top_k, **flags)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        rank = _match_rank(c, contexts)
        refused = _should_refuse(contexts)
        if refused:
            pos_false_refuse += 1

        cat = c.get("category", "general")
        by_cat[cat]["n"] += 1
        if rank == 1:
            hit1 += 1
            by_cat[cat]["hit1"] += 1
        if rank is not None:
            hitk += 1
            by_cat[cat]["hitk"] += 1
            mrr_sum += 1.0 / rank
            by_cat[cat]["mrr"] += 1.0 / rank

        top = contexts[0] if contexts else None
        details.append({
            "id": c["id"],
            "category": cat,
            "expect_refuse": False,
            "rank": rank,
            "refused": refused,
            "actual_mode": actual_mode,
            "top1_file": top.filename if top else None,
            "top1_score": round(top.score, 4) if top else None,
            "top1_rerank": round(top.rerank_score, 4) if (top and top.rerank_score is not None) else None,
            "latency_ms": round(elapsed_ms, 1),
        })

    for c in neg_cases:
        t0 = time.perf_counter()
        contexts, actual_mode = retriever.retrieve(c["query"], top_k=top_k, **flags)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        refused = _should_refuse(contexts)
        if refused:
            neg_true_refuse += 1

        top = contexts[0] if contexts else None
        details.append({
            "id": c["id"],
            "category": c.get("category", "refuse"),
            "expect_refuse": True,
            "rank": None,
            "refused": refused,
            "actual_mode": actual_mode,
            "top1_file": top.filename if top else None,
            "top1_score": round(top.score, 4) if top else None,
            "top1_rerank": round(top.rerank_score, 4) if (top and top.rerank_score is not None) else None,
            "latency_ms": round(elapsed_ms, 1),
        })

    n_pos = len(pos_cases) or 1
    n_neg = len(neg_cases) or 1
    n_all = len(pos_cases) + len(neg_cases) or 1
    refuse_correct = (len(pos_cases) - pos_false_refuse) + neg_true_refuse

    cat_summary = {}
    for cat, st in sorted(by_cat.items()):
        cnt = st["n"] or 1
        cat_summary[cat] = {
            "cases": int(st["n"]),
            "hit_at_1": round(st["hit1"] / cnt, 4),
            "hit_at_k": round(st["hitk"] / cnt, 4),
            "mrr": round(st["mrr"] / cnt, 4),
        }

    return {
        "mode": mode_name,
        "pos_cases": len(pos_cases),
        "neg_cases": len(neg_cases),
        "hit_at_1": round(hit1 / n_pos, 4),
        "hit_at_k": round(hitk / n_pos, 4),
        "mrr": round(mrr_sum / n_pos, 4),
        "refusal_acc": round(refuse_correct / n_all, 4),
        "neg_refuse_tpr": round(neg_true_refuse / n_neg, 4),
        "pos_false_refuse_fpr": round(pos_false_refuse / n_pos, 4),
        "p50_ms": _percentile(latencies_ms, 50),
        "p95_ms": _percentile(latencies_ms, 95),
        "by_category": cat_summary,
        "details": details,
    }


def _judge_faithfulness(client, model: str, query: str, contexts_text: str, answer: str) -> float | None:
    """使用 LLM-as-a-Judge 评估生成答案是否完全忠实于参考片段（0.0 - 1.0）"""
    prompt = (
        "你是严格的 RAG 幻觉审查员。请判断【模型回答】中的每一个事实与数字是否都能在【参考文档】中找到依据。\n"
        "只输出一个 JSON 对象，格式为 {\"score\": 0.0到1.0的小数, \"reason\": \"一句话理由\"}。\n"
        "评分标准：1.0=完全忠实无编造；0.5=主体正确但有少量未提及推断；0.0=明显编造或与文档矛盾。\n\n"
        f"【参考文档】\n{contexts_text[:3500]}\n\n"
        f"【用户问题】\n{query}\n\n"
        f"【模型回答】\n{answer}"
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        raw = (resp.choices[0].message.content or "").strip()
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            val = float(json.loads(m.group(0)).get("score", 0.0))
            return max(0.0, min(1.0, val))
    except Exception:
        return None
    return None


def eval_e2e_qa(retriever: HybridRetriever, cases: list[dict], top_k: int, limit: int) -> dict:
    """端到端 QA 评测：引用合规率、关键词覆盖率、拒答准确率与 LLM Faithfulness"""
    qa = QAEngine(retriever)
    client = qa._get_client()
    s = get_settings()

    pos_cases = [c for c in cases if not c.get("expect_refuse")]
    neg_cases = [c for c in cases if c.get("expect_refuse")]
    if limit > 0:
        neg_take = min(len(neg_cases), max(2, limit // 3))
        pos_take = min(len(pos_cases), max(1, limit - neg_take))
        # 均匀抽样各类型正样本
        step = max(1, len(pos_cases) // pos_take)
        selected_pos = pos_cases[::step][:pos_take]
        selected_neg = neg_cases[:neg_take]
    else:
        selected_pos, selected_neg = pos_cases, neg_cases

    pos_ok = 0
    citation_ok = 0
    kw_ok = 0
    faith_scores: list[float] = []
    neg_refused = 0
    details = []

    for c in selected_pos:
        resp = qa.answer(ChatRequest(query=c["query"], top_k=top_k, use_rewrite=False, use_rerank=True))
        has_cite = bool(_CITATION_RE.search(resp.answer))
        kws = c.get("expect_keywords") or []
        has_kws = all(kw.lower() in resp.answer.lower() for kw in kws)
        faith = None
        if not resp.refused:
            pos_ok += 1
            if has_cite:
                citation_ok += 1
            if has_kws:
                kw_ok += 1
            ctx_text = "\n".join(f"[{ct.label}] {ct.snippet}" for ct in resp.citations)
            faith = _judge_faithfulness(client, s.llm_model, c["query"], ctx_text, resp.answer)
            if faith is not None:
                faith_scores.append(faith)

        details.append({
            "id": c["id"],
            "expect_refuse": False,
            "refused": resp.refused,
            "has_citation": has_cite,
            "keywords_matched": has_kws,
            "faithfulness": faith,
            "latency_ms": resp.latency_ms,
        })

    for c in selected_neg:
        resp = qa.answer(ChatRequest(query=c["query"], top_k=top_k, use_rewrite=False, use_rerank=True))
        # 门控直接拒答，或 LLM 主动回复未收录均视为成功防幻觉拒答
        soft_refused = resp.refused or any(
            kw in resp.answer for kw in ("未收录", "未检索到", "没有相关", "无法确定", "未提及")
        )
        if soft_refused:
            neg_refused += 1
        details.append({
            "id": c["id"],
            "expect_refuse": True,
            "gate_refused": resp.refused,
            "effective_refused": soft_refused,
            "latency_ms": resp.latency_ms,
        })

    n_pos = len(selected_pos) or 1
    n_neg = len(selected_neg) or 1
    return {
        "pos_evaluated": len(selected_pos),
        "neg_evaluated": len(selected_neg),
        "answer_rate_on_pos": round(pos_ok / n_pos, 4),
        "citation_rate": round(citation_ok / max(1, pos_ok), 4),
        "keyword_accuracy": round(kw_ok / n_pos, 4),
        "avg_faithfulness": round(sum(faith_scores) / len(faith_scores), 4) if faith_scores else None,
        "neg_refusal_rate": round(neg_refused / n_neg, 4),
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser(description="DocMindRAG 检索消融与防幻觉评测")
    parser.add_argument("--modes", default="", help="逗号分隔模式，如 bm25,vector,hybrid,hybrid+rerank")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--eval-qa", action="store_true", help="额外运行端到端 QA 生成与 Faithfulness 评测")
    parser.add_argument("--qa-limit", type=int, default=15, help="--eval-qa 抽样题数（0 表示全量）")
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
    docs = doc_store.list_documents()
    if not docs:
        print("❌ 知识库为空，请先运行：python scripts/ingest_samples.py")
        return 1

    vec_store = VectorStore()
    retriever = HybridRetriever(doc_store, vec_store)

    pos_cnt = sum(1 for c in cases if not c.get("expect_refuse"))
    neg_cnt = sum(1 for c in cases if c.get("expect_refuse"))
    print(f"DocMindRAG 消融评测 | 文档数={len(docs)} | 正样本={pos_cnt} 负样本={neg_cnt} | top_k={args.top_k}\n", flush=True)

    # 批量预取所有评测题的 Query 向量（1 次批量请求替代 144 次单条请求，避免触发外部 API RPM 限流）
    orig_embed = hybrid_mod.embed_texts
    if any(m in modes for m in ("vector", "hybrid", "hybrid+rerank")) and is_embedding_enabled():
        unique_queries = list(dict.fromkeys(c["query"] for c in cases))
        print(f"正在批量预计算 {len(unique_queries)} 条评测 Query 向量...", flush=True)
        vecs = embed_texts(unique_queries)
        q_vec_cache = dict(zip(unique_queries, vecs))

        def _cached_embed(texts, retries=3):
            if all(t in q_vec_cache for t in texts):
                return [q_vec_cache[t] for t in texts]
            return orig_embed(texts, retries=retries)

        hybrid_mod.embed_texts = _cached_embed

    header = (
        f"{'模式':<15} {'Hit@1':>7} {'Hit@' + str(args.top_k):>7} {'MRR':>7} "
        f"{'拒答Acc':>8} {'负样本拒答':>9} {'P50ms':>7} {'P95ms':>7}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    summary = []
    for m in modes:
        res = eval_mode(retriever, cases, m, args.top_k)
        summary.append(res)
        print(
            f"{m:<15} {res['hit_at_1']:>6.1%} {res['hit_at_k']:>6.1%} {res['mrr']:>7.4f} "
            f"{res['refusal_acc']:>7.1%} {res['neg_refuse_tpr']:>8.1%} "
            f"{res['p50_ms']:>7.1f} {res['p95_ms']:>7.1f}",
            flush=True,
        )

    # 打印分场景 Hit@1 对比表
    all_cats = sorted({cat for r in summary for cat in r["by_category"].keys()})
    if all_cats:
        print("\n分场景 Hit@1 对比：", flush=True)
        cat_hdr = f"{'模式':<15} " + " ".join(f"{c:>12}" for c in all_cats)
        print(cat_hdr, flush=True)
        print("-" * len(cat_hdr), flush=True)
        for r in summary:
            row = f"{r['mode']:<15} " + " ".join(
                f"{r['by_category'].get(c, {}).get('hit_at_1', 0.0):>11.1%}" for c in all_cats
            )
            print(row, flush=True)

    e2e_res = None
    if args.eval_qa:
        print(f"\n正在运行端到端 QA + Faithfulness 评测（limit={args.qa_limit}）...", flush=True)
        e2e_res = eval_e2e_qa(retriever, cases, args.top_k, args.qa_limit)
        print(
            f"E2E 结果 | 正样本作答率={e2e_res['answer_rate_on_pos']:.1%} | "
            f"引用合规率={e2e_res['citation_rate']:.1%} | "
            f"关键词命中率={e2e_res['keyword_accuracy']:.1%} | "
            f"Faithfulness={e2e_res['avg_faithfulness']} | "
            f"负样本拒答率={e2e_res['neg_refusal_rate']:.1%}",
            flush=True,
        )

    hybrid_mod.embed_texts = orig_embed

    vec_store.close()
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "documents": len(docs),
        "pos_cases": pos_cnt,
        "neg_cases": neg_cnt,
        "top_k": args.top_k,
        "results": summary,
        "e2e_qa": e2e_res,
    }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n报告已保存至: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
