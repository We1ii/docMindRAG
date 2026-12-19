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


def test_rbac_prefiltering_and_audit_feedback_metrics(tmp_path, monkeypatch):
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("RERANK_MODEL", raising=False)

    doc_store = DocStore(db_path=str(tmp_path / "docmind.db"))
    vec_store = VectorStore(url="", path=str(tmp_path / "qdrant"))
    svc = ServiceContainer(doc_store, vec_store, llm_client=_FakeLLM())
    app.dependency_overrides[get_services] = lambda: svc

    try:
        with TestClient(app) as client:
            # 上传全员公开文档 + 仅 ops/admin 可见机密文档
            r_pub = client.post(
                "/api/documents/upload",
                files={"file": ("public_travel.md", "# 差旅\n\n北京出差住宿上限 550 元。".encode("utf-8"))},
                data={"category": "行政制度", "allowed_roles": "*"},
            )
            assert r_pub.status_code == 200
            r_sec = client.post(
                "/api/documents/upload",
                files={"file": ("secret_prod.md", "# 生产机密\n\n堡垒机动态口令每 30 秒刷新一次。".encode("utf-8"))},
                data={"category": "运维SOP", "allowed_roles": "ops,admin"},
            )
            assert r_sec.status_code == 200
            assert r_sec.json()["allowed_roles"] == ["ops", "admin"]

            # 1) 文档列表按角色隔离
            emp_docs = client.get("/api/documents", headers={"X-User-Role": "employee"}).json()
            assert [d["filename"] for d in emp_docs] == ["public_travel.md"]
            ops_docs = client.get("/api/documents", headers={"X-User-Role": "ops"}).json()
            assert len(ops_docs) == 2

            # 2) 普通员工检索机密内容 -> Pre-filtering 拦截，直接拒答无泄露
            emp_chat = client.post(
                "/api/chat",
                headers={"X-User-Role": "employee"},
                json={"query": "堡垒机动态口令多久刷新一次？", "use_rewrite": False},
            ).json()
            assert emp_chat["refused"] is True
            assert emp_chat["citations"] == []
            assert emp_chat["trace_id"].startswith("tr_")

            # 3) ops 角色检索机密内容 -> 正常命中
            ops_chat = client.post(
                "/api/chat",
                headers={"X-User-Role": "ops"},
                json={"query": "堡垒机动态口令多久刷新一次？", "use_rewrite": False},
            ).json()
            assert ops_chat["refused"] is False
            assert any(c["filename"] == "secret_prod.md" for c in ops_chat["citations"])

            # 4) 提交 👍 / 👎 反馈并校验可观测指标与 Bad Case 审计日志
            fb_up = client.post("/api/feedback", json={"trace_id": ops_chat["trace_id"], "rating": 1})
            assert fb_up.status_code == 200
            fb_down = client.post(
                "/api/feedback",
                json={"trace_id": emp_chat["trace_id"], "rating": -1, "comment": "需要权限说明"},
            )
            assert fb_down.status_code == 200

            metrics = client.get("/api/metrics").json()
            assert metrics["total_queries"] == 2
            assert metrics["refused_count"] == 1
            assert metrics["thumbs_up"] == 1
            assert metrics["thumbs_down"] == 1
            assert metrics["satisfaction_rate"] == 0.5

            bad_logs = client.get("/api/audit/logs?only_bad_cases=true").json()
            assert len(bad_logs) == 1
            assert bad_logs[0]["trace_id"] == emp_chat["trace_id"]
            assert bad_logs[0]["feedback"] == -1
    finally:
        app.dependency_overrides.clear()
        vec_store.close()


def test_async_upload_job_queue_and_docx_ingestion(tmp_path, monkeypatch):
    import io
    import zipfile

    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("RERANK_MODEL", raising=False)

    doc_store = DocStore(db_path=str(tmp_path / "docmind.db"))
    vec_store = VectorStore(url="", path=str(tmp_path / "qdrant"))
    svc = ServiceContainer(doc_store, vec_store, llm_client=_FakeLLM())
    app.dependency_overrides[get_services] = lambda: svc

    xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body>
        <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>财务规范</w:t></w:r></w:p>
        <w:p><w:r><w:t>北京出差住宿上限 550 元/晚。</w:t></w:r></w:p>
      </w:body>
    </w:document>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xml.encode("utf-8"))

    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/documents/upload/async",
                files={"file": ("finance.docx", buf.getvalue())},
                data={"category": "行政制度", "allowed_roles": "*"},
            )
            assert resp.status_code == 202
            job = resp.json()
            assert job["job_id"].startswith("job_")

            # TestClient 会在请求结束时同步执行完 BackgroundTasks，因此查询应已 completed
            polled = client.get(f"/api/jobs/{job['job_id']}")
            assert polled.status_code == 200
            body = polled.json()
            assert body["status"] == "completed"
            assert body["result_status"] == "indexed"
            assert body["child_chunks"] >= 1

            jobs_list = client.get("/api/jobs").json()
            assert any(j["job_id"] == job["job_id"] for j in jobs_list)

            chat = client.post("/api/chat", json={"query": "北京出差住宿上限", "use_rewrite": False}).json()
            assert chat["refused"] is False
            assert any(c["filename"] == "finance.docx" for c in chat["citations"])
    finally:
        app.dependency_overrides.clear()
        vec_store.close()
