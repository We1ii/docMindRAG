"""
Qdrant 向量存储封装：
  - 若配置了 QDRANT_URL（如 Docker Compose 中的 http://qdrant:6333），连接远端 Qdrant Server；
  - 否则默认启用 Qdrant 本地嵌入式持久化（data/qdrant），本地开发零依赖一键启动；
  - 支持按 category Metadata 过滤与按 doc_id 增量删除。
"""
import os
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.config import get_settings
from app.schemas import ChildChunk


class VectorStore:
    def __init__(
        self,
        url: Optional[str] = None,
        path: Optional[str] = None,
        collection: Optional[str] = None,
    ):
        s = get_settings()
        self.url = url if url is not None else s.qdrant_url
        self.path = path if path is not None else s.qdrant_path
        self.collection = collection or s.qdrant_collection
        self._client: Optional[QdrantClient] = None

    def _get_client(self) -> QdrantClient:
        if self._client is None:
            if self.url:
                self._client = QdrantClient(url=self.url)
            else:
                os.makedirs(self.path, exist_ok=True)
                self._client = QdrantClient(path=self.path)
        return self._client

    def _collection_exists(self, client: QdrantClient) -> bool:
        cols = [c.name for c in client.get_collections().collections]
        return self.collection in cols

    def _ensure_collection(self, dim: int) -> QdrantClient:
        client = self._get_client()
        if not self._collection_exists(client):
            client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
        return client

    def upsert_chunks(self, chunks: list[ChildChunk], vectors: list[list[float]]) -> None:
        if not chunks or not vectors:
            return
        client = self._ensure_collection(len(vectors[0]))
        points = [
            PointStruct(
                id=c.chunk_id,
                vector=vec,
                payload={
                    "chunk_id": c.chunk_id,
                    "parent_id": c.parent_id,
                    "doc_id": c.doc_id,
                    "filename": c.filename,
                    "section": c.section,
                    "page": c.page,
                    "category": c.category,
                    "allowed_roles": c.allowed_roles,
                    "content": c.content,
                },
            )
            for c, vec in zip(chunks, vectors)
        ]
        client.upsert(collection_name=self.collection, points=points)

    def delete_by_doc_id(self, doc_id: str) -> None:
        client = self._get_client()
        if not self._collection_exists(client):
            return
        client.delete(
            collection_name=self.collection,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
        )

    def search(
        self,
        query_vector: list[float],
        top_k: int = 20,
        category: Optional[str] = None,
        user_role: Optional[str] = None,
    ) -> list[tuple[str, float]]:
        """返回 [(chunk_id, cosine_score), ...]，支持 category 与 RBAC 角色检索前过滤（Pre-filtering）"""
        client = self._get_client()
        if not self._collection_exists(client):
            return []

        must_conds = []
        if category:
            must_conds.append(FieldCondition(key="category", match=MatchValue(value=category)))
        if user_role and user_role.strip().lower() != "admin":
            role = user_role.strip().lower()
            must_conds.append(
                FieldCondition(key="allowed_roles", match=MatchAny(any=["*", role]))
            )
        q_filter = Filter(must=must_conds) if must_conds else None

        # 兼容 qdrant-client >=1.10 的 query_points 与旧版 search
        if hasattr(client, "query_points"):
            resp = client.query_points(
                collection_name=self.collection,
                query=query_vector,
                query_filter=q_filter,
                limit=top_k,
            )
            hits = resp.points
        else:
            hits = client.search(
                collection_name=self.collection,
                query_vector=query_vector,
                query_filter=q_filter,
                limit=top_k,
            )

        return [(str(h.id), round(float(h.score), 4)) for h in hits]

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
