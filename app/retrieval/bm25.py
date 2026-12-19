"""零外部依赖中英文 Okapi BM25 稀疏检索（支持预构建倒排索引缓存）与 RRF 融合重排"""
import math
import re
from typing import Optional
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


class BM25Index:
    """预分词倒排 BM25 内存索引：一次建索引，多次毫秒级检索（支持按 chunk_id 集合做 Pre-filtering）"""

    def __init__(self, chunks: list[ChildChunk]):
        self.chunks = list(chunks)
        self.n_docs = len(self.chunks)
        self.doc_lens: list[int] = []
        self.tfs: list[dict[str, int]] = []
        self.df: dict[str, int] = {}
        self.postings: dict[str, list[int]] = {}

        total_len = 0
        for idx, c in enumerate(self.chunks):
            toks = tokenize(c.content)
            dl = len(toks) or 1
            self.doc_lens.append(dl)
            total_len += dl

            tf: dict[str, int] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1
            self.tfs.append(tf)

            for tok in tf:
                self.df[tok] = self.df.get(tok, 0) + 1
                self.postings.setdefault(tok, []).append(idx)

        self.avgdl = (total_len / self.n_docs) if self.n_docs else 1.0

    def search(
        self,
        query: str,
        top_k: int = 20,
        allowed_ids: Optional[set[str]] = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[tuple[ChildChunk, float]]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.n_docs:
            return []

        unique_q = list(dict.fromkeys(q_tokens))
        scores: dict[int, float] = {}
        for tok in unique_q:
            doc_indices = self.postings.get(tok)
            if not doc_indices:
                continue
            n_q = self.df[tok]
            idf = math.log((self.n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            for idx in doc_indices:
                if allowed_ids is not None and self.chunks[idx].chunk_id not in allowed_ids:
                    continue
                f = self.tfs[idx][tok]
                dl = self.doc_lens[idx]
                denom = f + k1 * (1.0 - b + b * dl / self.avgdl)
                scores[idx] = scores.get(idx, 0.0) + idf * (f * (k1 + 1.0)) / denom

        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        return [(self.chunks[idx], round(sc, 4)) for idx, sc in ranked]


def bm25_search(
    query: str,
    chunks: list[ChildChunk],
    top_k: int = 20,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[ChildChunk, float]]:
    """对子块执行 Okapi BM25 检索，返回按分数降序排列的 [(ChildChunk, score), ...]"""
    if not query or not chunks:
        return []
    return BM25Index(chunks).search(query, top_k=top_k, k1=k1, b=b)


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
