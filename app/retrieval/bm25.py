"""零外部依赖中英文 Okapi BM25 稀疏检索与 RRF（Reciprocal Rank Fusion）融合重排"""
import math
import re
from app.schemas import ChildChunk

_ZH_STOPWORDS = frozenset("的了和与或有在是我你他她它这那什么怎么如何吗呢吧啊及对把被让给")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_RE = re.compile(r"[a-zA-Z0-9_.-]+")


def tokenize(text: str) -> list[str]:
    """中英文混合分词：英文/数字按词小写，中文抽取去停用词单字 + 2-gram"""
    text = text or ""
    tokens = [w.lower() for w in _ASCII_RE.findall(text)]
    for span in _CJK_RE.findall(text):
        tokens.extend(ch for ch in span if ch not in _ZH_STOPWORDS)
        for i in range(len(span) - 1):
            bg = span[i:i + 2]
            if not (bg[0] in _ZH_STOPWORDS and bg[1] in _ZH_STOPWORDS):
                tokens.append(bg)
    return tokens


def bm25_search(
    query: str,
    chunks: list[ChildChunk],
    top_k: int = 20,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[ChildChunk, float]]:
    """对子块执行 Okapi BM25 检索，返回按分数降序排列的 [(ChildChunk, score), ...]"""
    q_tokens = tokenize(query)
    if not q_tokens or not chunks:
        return []

    docs = [tokenize(c.content) for c in chunks]
    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / n_docs if n_docs else 1.0

    df: dict[str, int] = {}
    tfs: list[dict[str, int]] = []
    for doc in docs:
        tf: dict[str, int] = {}
        for tok in doc:
            tf[tok] = tf.get(tok, 0) + 1
        tfs.append(tf)
        for tok in tf:
            df[tok] = df.get(tok, 0) + 1

    unique_q = list(dict.fromkeys(q_tokens))
    scored: list[tuple[ChildChunk, float]] = []
    for chunk, doc, tf in zip(chunks, docs, tfs):
        dl = len(doc) or 1
        score = 0.0
        for tok in unique_q:
            f = tf.get(tok, 0)
            if f == 0:
                continue
            n_q = df.get(tok, 0)
            idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            denom = f + k1 * (1.0 - b + b * dl / avgdl)
            score += idf * (f * (k1 + 1.0)) / denom
        if score > 0:
            scored.append((chunk, round(score, 4)))

    scored.sort(key=lambda x: -x[1])
    return scored[:top_k]


def rrf_fuse(
    ranked_lists: list[list[str]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """
    Reciprocal Rank Fusion (RRF):
      score(d) = sum_i weight_i / (k + rank_i(d))   (1-based rank)
    """
    if not ranked_lists:
        return []
    weights = weights or [1.0] * len(ranked_lists)
    scores: dict[str, float] = {}
    for w, ids in zip(weights, ranked_lists):
        for rank, item_id in enumerate(ids, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + w / (k + rank)
    ordered = sorted(scores.items(), key=lambda x: -x[1])
    return [(item_id, round(s, 6)) for item_id, s in ordered]
