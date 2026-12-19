import io
import zipfile
from app.ingestion.chunker import build_parent_child_chunks
from app.ingestion.parser import parse_bytes, parse_markdown
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.vector_store import VectorStore
from app.store.doc_store import DocStore


def test_markdown_parser_preserves_heading_hierarchy():
    md = """# 总标题

前言说明。

## 一、住宿标准

### 1.1 一线城市

北京上海上限 550 元/晚。
"""
    sections = parse_markdown(md)
    titles = [s.title for s in sections]
    assert "总标题" in titles
    assert "总标题 > 一、住宿标准 > 1.1 一线城市" in titles


def test_parent_child_chunking_links_parent_ids():
    md = "# 运维手册\n\n## 故障排查\n\n" + ("线上接口出现 502 超时时请先执行回滚操作并检查连接池。" * 25)
    sections = parse_markdown(md)
    parents, children = build_parent_child_chunks(
        doc_id="doc-1", filename="ops.md", sections=sections,
        parent_size=400, child_size=120, child_overlap=20,
    )
    assert len(parents) >= 1
    assert len(children) > len(parents)
    parent_ids = {p.parent_id for p in parents}
    assert all(c.parent_id in parent_ids for c in children)
    assert all("运维手册 > 故障排查" in c.content for c in children)


def test_pipeline_dedup_incremental_update_and_delete(tmp_path, monkeypatch):
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    doc_store = DocStore(db_path=str(tmp_path / "docmind.db"))
    vec_store = VectorStore(url="", path=str(tmp_path / "qdrant"))
    pipeline = IngestionPipeline(doc_store, vec_store)

    v1 = "# 制度\n\n北京住宿上限 500 元。".encode("utf-8")
    r1 = pipeline.ingest_bytes("rule.md", v1, category="行政制度")
    assert r1.status == "indexed"
    assert r1.child_chunks >= 1

    # 内容未变 -> 自动跳过
    r2 = pipeline.ingest_bytes("rule.md", v1, category="行政制度")
    assert r2.status == "skipped_unchanged"

    # 内容更新 -> 增量覆盖
    v2 = "# 制度\n\n北京住宿上限调整为 550 元。".encode("utf-8")
    r3 = pipeline.ingest_bytes("rule.md", v2, category="行政制度")
    assert r3.status == "updated"
    assert r3.doc_id == r1.doc_id
    chunks = doc_store.list_child_chunks()
    assert any("550" in c.content for c in chunks)
    assert not any("500" in c.content for c in chunks)

    # 级联删除
    assert pipeline.delete_document(r1.doc_id) is True
    assert doc_store.list_documents() == []
    assert doc_store.list_child_chunks() == []
    vec_store.close()


def _make_sample_docx() -> bytes:
    xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body>
        <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>差旅制度</w:t></w:r></w:p>
        <w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr><w:r><w:t>住宿标准</w:t></w:r></w:p>
        <w:p><w:r><w:t>一线城市普通员工上限 550 元/晚。</w:t></w:r></w:p>
        <w:tbl>
          <w:tr><w:tc><w:p><w:r><w:t>城市</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>标准</w:t></w:r></w:p></w:tc></w:tr>
          <w:tr><w:tc><w:p><w:r><w:t>北京</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>550元</w:t></w:r></w:p></w:tc></w:tr>
        </w:tbl>
      </w:body>
    </w:document>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xml.encode("utf-8"))
    return buf.getvalue()


def test_docx_parser_extracts_headings_paragraphs_and_tables():
    sections = parse_bytes("policy.docx", _make_sample_docx())
    assert len(sections) == 1
    assert sections[0].title == "差旅制度 > 住宿标准"
    assert "550 元/晚" in sections[0].content
    assert "| 北京 | 550元 |" in sections[0].content
