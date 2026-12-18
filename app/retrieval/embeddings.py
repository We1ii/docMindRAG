"""OpenAI 兼容 Embedding API 封装（批量分片 + 指数退避重试）"""
import time
from app.config import get_settings

_BATCH_SIZE = 64


def is_embedding_enabled() -> bool:
    s = get_settings()
    return bool(s.embedding_model and s.embedding_api_key)


def embed_texts(texts: list[str], retries: int = 3) -> list[list[float]]:
    if not texts:
        return []
    s = get_settings()
    if not s.embedding_model:
        raise RuntimeError("未配置 EMBEDDING_MODEL")

    from openai import OpenAI

    client = OpenAI(
        api_key=s.embedding_api_key,
        base_url=s.embedding_base_url or None,
        timeout=25.0,
        max_retries=1,
    )
    vectors: list[list[float]] = []

    for i in range(0, len(texts), _BATCH_SIZE):
        batch = texts[i:i + _BATCH_SIZE]
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                resp = client.embeddings.create(model=s.embedding_model, input=batch)
                vectors.extend(d.embedding for d in resp.data)
                last_err = None
                break
            except Exception as e:
                last_err = e
                if attempt < retries - 1:
                    time.sleep(1.0 * (2 ** attempt))
        if last_err is not None:
            raise last_err

    return vectors
