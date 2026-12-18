# DocMindRAG — 企业级文档知识库问答系统

面向企业内部制度、技术规范与运维 SOP 的生产级 **RAG（Retrieval-Augmented Generation）知识库后端服务**，基于 **FastAPI + Qdrant + 两阶段混合检索（BM25 + 向量 + RRF + Cross-Encoder Rerank）+ Parent-Child 父子切块** 构建。

## 核心架构与特性

```
文档上传 (MD / PDF / TXT)
  │
  ▼ [SHA-256 哈希去重 & 增量更新]
多格式解析（保留 Markdown 标题层级 / PDF 页码）
  │
  ▼ [Parent-Child 父子切块]
SQLite（文档元数据 + Parent 完整上下文 + Child 子块） ──► Qdrant 向量库（Child 向量 + Metadata）

用户提问（支持多轮历史）
  │
  ▼ [Query 改写 / 指代消解]
Stage 1 粗排：Okapi BM25 稀疏检索 + Qdrant 向量检索 ──► RRF 倒排融合
  │
  ▼
Stage 2 精排：Cross-Encoder Reranker（如 BAAI/bge-reranker-v2-m3，失败平滑降级）
  │
  ▼
Stage 3 回填：按 parent_id 去重并回填完整 Parent 上下文 ──► 低置信度拒答门控
  │
  ▼
LLM 可信生成（同步 / SSE 流式）+ 严格出处引用 [文件名#章节/页码]
```

- **Parent-Child 父子切块**：小块（~220 字带重叠与章节前缀）做高精度检索，命中后回填完整大块（~800 字）给 LLM，兼顾检索精度与上下文完整度。
- **增量更新与哈希去重**：基于 SHA-256 自动跳过未变更文件；文档修订重新上传时先清旧向量再重建，杜绝脏切片残留。
- **两阶段混合检索 + 优雅降级**：支持 Qdrant Server（Docker）与 Qdrant 本地嵌入式存储双模式；Embedding / Reranker 未配置或异常时自动平滑降级，主流程零中断。
- **可信引用与拒答门控**：低置信度自动拒答（防幻觉），高置信度强制附带 `[文件名#章节]` 溯源引用。
- **RAG 消融评测**：内置 16 条企业制度/运维/安全 QA 与拒答测试集，支持 `bm25` / `vector` / `hybrid` / `hybrid+rerank` 消融对比（`Hit@1` / `Hit@K` / `MRR`）。

## 快速开始

### 1. 安装依赖与配置

```bash
pip install -r requirements.txt
copy .env.example .env   # 填入 LLM_API_KEY / EMBEDDING_* / RERANK_*
```

### 2. 导入示例企业知识库（3 份内置文档）

```bash
python scripts/ingest_samples.py
```

### 3. 启动 FastAPI 服务

```bash
uvicorn app.main:app --reload --port 8000
```

访问交互式 API 文档：`http://localhost:8000/docs`

核心接口：
- `GET /health` — 健康检查与检索通道状态
- `POST /api/documents/upload` — 上传并索引 `.md` / `.pdf` / `.txt` 文档
- `GET /api/documents` / `DELETE /api/documents/{doc_id}` — 文档管理与级联删除
- `POST /api/chat` — 同步问答（返回回答、改写后 Query、引用列表、是否拒答）
- `POST /api/chat/stream` — SSE 流式问答

### 4. 运行单元测试与 RAG 消融评测

```bash
python -m pytest -v
python eval/run_rag_eval.py
```

### 5. Docker Compose 一键部署（FastAPI + Qdrant Server）

```bash
docker compose up -d
```
