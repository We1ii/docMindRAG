from fastapi.testclient import TestClient

from app.main import ServiceContainer, app, get_services
from app.retrieval import hybrid
from app.retrieval.vector_store import VectorStore
from app.store.doc_store import DocStore


class _NS:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class _FakeLLM:
    def __init__(self):
        self.chat = _NS(completions=_NS(create=self._create))

    def _create(self, **kw):
        if kw.get("stream"):
            return [
                _NS(choices=[_NS(delta=_NS(content="北京住宿上限为 550 元/晚"))]),
                _NS(choices=[_NS(delta=_NS(content=" [travel.md#差旅 > 住宿]。"))]),
            ]
        msgs = kw.get("messages") or []
        if "改写" in (msgs[0].get("content") or ""):
            return _NS(choices=[_NS(message=_NS(content="北京出差住宿费上限是多少？"))])
        return _NS(choices=[_NS(message=_NS(content="北京住宿上限为 550 元/晚 [travel.md#差旅 > 住宿]。"))])


def test_fastapi_upload_chat_refusal_stream_and_delete(tmp_path, monkeypatch):
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("RERANK_MODEL", raising=False)

    doc_store = DocStore(db_path=str(tmp_path / "docmind.db"))
    vec_store = VectorStore(url="", path=str(tmp_path / "qdrant"))
    svc = ServiceContainer(doc_store, vec_store, llm_client=_FakeLLM())
    app.dependency_overrides[get_services] = lambda: svc

    try:
        with TestClient(app) as client:
            # 0) 极简 Web UI 首页
            ui = client.get("/")
            assert ui.status_code == 200
            assert "DocMindRAG" in ui.text

            # 1) 健康检查
            h = client.get("/health")
            assert h.status_code == 200
            assert h.json()["status"] == "ok"

            # 2) 上传文档
            up = client.post(
                "/api/documents/upload",
                files={"file": ("travel.md", "# 差旅\n\n## 住宿\n\n北京出差住宿上限 550 元/晚。".encode("utf-8"))},
                data={"category": "行政制度"},
            )
            assert up.status_code == 200
            doc_id = up.json()["doc_id"]
            assert up.json()["status"] == "indexed"

            # 3) 正常多轮问答（含 Query 改写与出处引用）
            chat = client.post(
                "/api/chat",
                json={
                    "query": "那上限是多少？",
                    "history": [{"role": "user", "content": "我想问北京出差住宿标准"}],
                },
            )
            assert chat.status_code == 200
            body = chat.json()
            assert body["refused"] is False
            assert "北京" in body["rewritten_query"]
            assert "550" in body["answer"]
            assert len(body["citations"]) >= 1

            # 4) SSE 流式问答
            with client.stream("POST", "/api/chat/stream", json={"query": "北京住宿上限"}) as resp:
                assert resp.status_code == 200
                stream_text = "".join(resp.iter_text())
                assert '"type": "meta"' in stream_text
                assert '"type": "delta"' in stream_text
                assert '"type": "done"' in stream_text

            # 5) 知识库未命中 -> 触发低置信度拒答
            refuse = client.post("/api/chat", json={"query": "火星殖民地社保怎么缴纳？"})
            assert refuse.status_code == 200
            assert refuse.json()["refused"] is True
            assert refuse.json()["citations"] == []

            # 6) 删除文档
            dl = client.delete(f"/api/documents/{doc_id}")
            assert dl.status_code == 200
            assert client.get("/api/documents").json() == []
    finally:
        app.dependency_overrides.clear()
        vec_store.close()
