"""文档入库流水线：SHA-256 哈希去重 → 解析 → Parent-Child 切块 → SQLite + 向量库同步"""
import hashlib
import logging
import uuid
from typing import Callable, Optional

from app.ingestion.chunker import build_parent_child_chunks
from app.ingestion.parser import parse_bytes
from app.retrieval.embeddings import embed_texts, is_embedding_enabled
from app.retrieval.vector_store import VectorStore
from app.schemas import IngestResponse
from app.store.doc_store import DocStore, normalize_roles

logger = logging.getLogger("docmind.ingestion")


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class IngestionPipeline:
    def __init__(self, doc_store: DocStore, vector_store: VectorStore):
        self.doc_store = doc_store
        self.vector_store = vector_store

    def ingest_bytes(
        self,
        filename: str,
        data: bytes,
        category: str = "通用",
        allowed_roles: Optional[list[str] | str] = None,
        force: bool = False,
        on_stage: Optional[Callable[[str], None]] = None,
    ) -> IngestResponse:
        digest = compute_sha256(data)
        roles = normalize_roles(allowed_roles)
        existing = self.doc_store.get_document_by_filename(filename)

        if (
            existing
            and existing.sha256 == digest
            and existing.category == category
            and existing.allowed_roles == roles
            and not force
        ):
            return IngestResponse(
                status="skipped_unchanged",
                doc_id=existing.doc_id,
                filename=filename,
                parent_chunks=existing.parent_count,
                child_chunks=existing.child_count,
                vector_indexed=is_embedding_enabled(),
                allowed_roles=existing.allowed_roles,
            )

        is_update = existing is not None
        doc_id = existing.doc_id if existing else str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"doc:{filename}")
        )

        if on_stage:
            on_stage("parsing")
        sections = parse_bytes(filename, data)
        parents, children = build_parent_child_chunks(
            doc_id=doc_id,
            filename=filename,
            sections=sections,
            category=category,
            allowed_roles=roles,
        )

        # 增量更新：先清向量库中旧文档切块，再写新库
        if is_update:
            self.vector_store.delete_by_doc_id(doc_id)

        self.doc_store.save_document(
            doc_id=doc_id,
            filename=filename,
            category=category,
            sha256=digest,
            parents=parents,
            children=children,
            allowed_roles=roles,
        )

        vector_indexed = False
        if children and is_embedding_enabled():
            if on_stage:
                on_stage("embedding")
            try:
                vectors = embed_texts([c.content for c in children])
                self.vector_store.upsert_chunks(children, vectors)
                vector_indexed = True
            except Exception as e:
                logger.warning("向量索引写入失败，已保留 BM25 索引（可稍后重建）: %s", e)

        return IngestResponse(
            status="updated" if is_update else "indexed",
            doc_id=doc_id,
            filename=filename,
            parent_chunks=len(parents),
            child_chunks=len(children),
            vector_indexed=vector_indexed,
            allowed_roles=roles,
        )

    def delete_document(self, doc_id: str) -> bool:
        self.vector_store.delete_by_doc_id(doc_id)
        return self.doc_store.delete_document(doc_id)
