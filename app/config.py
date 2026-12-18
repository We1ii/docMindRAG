"""统一配置管理（支持 .env 与环境变量覆盖）"""
import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    load_dotenv(os.path.join(_ROOT, ".env"))
except ImportError:
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASE_DIR = _ROOT
DATA_DIR = os.path.join(BASE_DIR, "data")


@dataclass(frozen=True)
class Settings:
    # LLM
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    # Embedding
    embedding_model: str
    embedding_base_url: str
    embedding_api_key: str
    # Reranker
    rerank_model: str
    rerank_base_url: str
    rerank_api_key: str
    # Storage
    db_path: str
    qdrant_url: str
    qdrant_path: str
    qdrant_collection: str
    # Retrieval & Grounding
    top_k: int
    min_rerank_score: float
    min_vector_score: float


def get_settings() -> Settings:
    llm_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    llm_url = os.getenv("LLM_BASE_URL") or "https://api.xiaomimimo.com/v1"
    return Settings(
        llm_api_key=llm_key,
        llm_base_url=llm_url,
        llm_model=os.getenv("LLM_MODEL") or "mimo-v2.6-flash",
        embedding_model=os.getenv("EMBEDDING_MODEL") or "",
        embedding_base_url=os.getenv("EMBEDDING_BASE_URL") or llm_url,
        embedding_api_key=os.getenv("EMBEDDING_API_KEY") or llm_key,
        rerank_model=os.getenv("RERANK_MODEL") or "",
        rerank_base_url=os.getenv("RERANK_BASE_URL") or os.getenv("EMBEDDING_BASE_URL") or "",
        rerank_api_key=os.getenv("RERANK_API_KEY") or os.getenv("EMBEDDING_API_KEY") or llm_key,
        db_path=os.getenv("DOCMIND_DB_PATH") or os.path.join(DATA_DIR, "docmind.db"),
        qdrant_url=os.getenv("QDRANT_URL") or "",
        qdrant_path=os.getenv("QDRANT_PATH") or os.path.join(DATA_DIR, "qdrant"),
        qdrant_collection=os.getenv("QDRANT_COLLECTION") or "docmind_chunks",
        top_k=int(os.getenv("RAG_TOP_K") or 5),
        min_rerank_score=float(os.getenv("RAG_MIN_RERANK_SCORE") or 0.15),
        min_vector_score=float(os.getenv("RAG_MIN_VECTOR_SCORE") or 0.35),
    )
