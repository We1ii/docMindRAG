"""
Cross-Encoder 精排模块（Reranker）：
支持 SiliconFlow / Jina / Cohere 兼容的 POST /rerank 协议（如 BAAI/bge-reranker-v2-m3）。
未配置或网络异常时由调用方平滑降级为 RRF 排序。
"""
import httpx
from app.config import get_settings


def is_rerank_enabled() -> bool:
    s = get_settings()
    return bool(s.rerank_model and s.rerank_base_url and s.rerank_api_key)


def rerank(
    query: str,
    documents: list[str],
    top_n: int = 5,
    timeout: float = 20.0,
) -> list[tuple[int, float]]:
    """
    调用 Cross-Encoder 精排接口，返回 [(原 documents 下标, relevance_score), ...]（按分降序）。
    """
    if not documents:
        return []
    s = get_settings()
    if not is_rerank_enabled():
        raise RuntimeError("未配置 RERANK_MODEL / RERANK_BASE_URL / RERANK_API_KEY")

    url = s.rerank_base_url.rstrip("/") + "/rerank"
    headers = {
        "Authorization": f"Bearer {s.rerank_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": s.rerank_model,
        "query": query,
        "documents": documents,
        "top_n": min(top_n, len(documents)),
    }

    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    results = data.get("results") or []
    ranked = [
        (int(r["index"]), round(float(r.get("relevance_score", 0.0)), 4))
        for r in results
        if "index" in r
    ]
    ranked.sort(key=lambda x: -x[1])
    return ranked[:top_n]
