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
- **多格式解析与异步入库队列**：支持 `.md` / `.pdf` / `.docx`（零依赖保留标题层级与表格）/ `.txt`；提供 `POST /api/documents/upload/async`（`202 Accepted` + `job_id`）与 `GET /api/jobs/{job_id}` 状态机轮询（`pending → parsing → embedding → completed`），防止大文件阻塞请求。
- **倒排 BM25 内存索引缓存**：基于 SQLite 语料版本指纹自动失效与线程安全重建，高频检索零重复分词、零全表扫描。
- **可信引用与拒答门控**：低置信度自动拒答（防幻觉），高置信度强制附带 `[文件名#章节]` 溯源引用。
- **RBAC 文档级权限隔离（Pre-filtering）**：文档支持角色访问控制（`allowed_roles`），在 SQLite BM25 与 Qdrant 向量检索阶段强制执行**检索前过滤**，杜绝跨角色机密信息泄露。
- **全链路可观测性与反馈闭环**：每次问答自动分配 `trace_id` 并落盘审计日志（角色、检索模式、拒答状态、TTFT 与总耗时），配合前端 👍/👎 反馈与 `/api/metrics`、`/api/audit/logs` 监控面板形成 Bad Case 收集闭环。
- **RAG 消融与防幻觉评测**：内置 **10 份跨领域企业文档**与 **48 题分级评测集**（精确专词 / 口语转述 / 跨文档强干扰 / 域外与擦边拒答），支持 `bm25` / `vector` / `hybrid` / `hybrid+rerank` 四路消融对比与拒答门控评估。

## 消融评测结果（10 文档 / 48 题，Top-K=5）

| 检索方案 | 整体 Hit@1 | Hit@5 | MRR | 口语转述 Hit@1 | 跨文档干扰 Hit@1 | 拒答门控 Acc | 负样本拒答率 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25`（稀疏关键词） | 92.1% | 100.0% | 0.9539 | 75.0% | 100.0% | 79.2% | 0.0% |
| `vector`（`bge-m3` 稠密） | 89.5% | 100.0% | 0.9474 | 75.0% | 91.7% | 79.2% | 0.0% |
| `hybrid`（BM25 + 向量 + RRF） | **97.4%** | **100.0%** | **0.9868** | **91.7%** | **100.0%** | 79.2% | 0.0% |
| `hybrid+rerank`（+ `bge-reranker-v2-m3`） | **97.4%** | **100.0%** | **0.9868** | **91.7%** | **100.0%** | **91.7%** | **90.0%** |

> **核心结论**：
> 1. **混合检索 RRF 互补增益显著**：在口语化转述场景下，单路 `bm25` 和 `vector` Hit@1 均为 `75.0%`，融合后跃升至 **`91.7%`（+16.7 pp）**；整体 Hit@1 从 `89.5% / 92.1%` 提升至 **`97.4%`**，MRR 达 **`0.9868`**。
> 2. **Cross-Encoder 精排是防幻觉门控的关键**：无精排时缺乏绝对语义相关性尺度，负样本拒答率为 `0.0%`；引入 `bge-reranker-v2-m3` + 阈值门控后，**域外/擦边负样本拒答率跃升至 `90.0%`**，综合拒答准确率提升至 **`91.7%`**（按得分分布将阈值从 `0.15` 校准至 `0.06` 后可进一步将口语正样本误拒率从 `7.9%` 降至 `2.6%`，综合门控准确率达 `95.8%`）。

## 快速开始

### 1. 安装依赖与配置

```bash
pip install -r requirements.txt
copy .env.example .env   # 填入 LLM_API_KEY / EMBEDDING_* / RERANK_*
```

### 2. 导入示例企业知识库（10 份内置文档）

```bash
python scripts/ingest_samples.py
```

### 3. 启动 FastAPI 服务

```bash
uvicorn app.main:app --reload --port 8000
```

访问交互式 Web UI：`http://localhost:8000`（支持文档拖拽上传/删除、多轮 SSE 流式问答、引用溯源卡片展开及 Rerank / Query 改写实时开关）
访问 Swagger API 文档：`http://localhost:8000/docs`

核心接口：
- `GET /` — 内置单页 Web UI（支持角色切换、拖拽上传、SSE 流式问答、引用溯源卡片与监控审计面板）
- `GET /health` — 健康检查与检索通道状态
- `POST /api/documents/upload` / `POST /api/documents/upload/async` — 同步与异步上传 `.md` / `.pdf` / `.docx` / `.txt`（异步返回 `202` + `job_id`）
- `GET /api/jobs` / `GET /api/jobs/{job_id}` — 查询异步文档解析与向量化任务进度
- `GET /api/documents` / `DELETE /api/documents/{doc_id}` — 按 `X-User-Role` 隔离的文档管理与级联删除
- `POST /api/chat` / `POST /api/chat/stream` — 同步与 SSE 流式问答（返回 `trace_id`、改写 Query、引用列表、是否拒答）
- `POST /api/feedback` / `GET /api/metrics` / `GET /api/audit/logs` — 用户 👍/👎 反馈、P50/P95 延迟与拒答率指标、Bad Case 审计查询

### 4. 运行单元测试与 RAG 消融评测

```bash
python -m pytest -v
python eval/run_rag_eval.py
```

### 5. Docker Compose 一键部署（FastAPI + Qdrant Server）

```bash
docker compose up -d
```
