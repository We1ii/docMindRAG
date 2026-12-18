#!/usr/bin/env python3
"""一键导入 data/sample_docs/ 示例知识库（幂等，重复运行自动跳过未变更文件）"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.ingestion.pipeline import IngestionPipeline  # noqa: E402
from app.retrieval.vector_store import VectorStore  # noqa: E402
from app.store.doc_store import DocStore  # noqa: E402

SAMPLE_DIR = os.path.join(ROOT, "data", "sample_docs")

CATEGORY_MAP = {
    "01_差旅与报销管理制度.md": "行政制度",
    "02_研发运维SOP与故障应急手册.md": "运维SOP",
    "03_研发安全与代码发布规范.md": "研发规范",
    "04_业务招待与团建费用报销制度.md": "行政制度",
    "05_采购申请与固定资产管理办法.md": "行政制度",
    "06_考勤休假与加班调休制度.md": "人事制度",
    "07_数据库慢查询与Redis性能治理指南.md": "运维SOP",
    "08_微服务接口规范与全局错误码手册.md": "研发规范",
    "09_监控告警分级与值班OnCall规范.md": "运维SOP",
    "10_研发环境权限申请与数据合规脱敏规范.md": "研发规范",
}

ROLE_MAP = {
    "01_差旅与报销管理制度.md": ["*"],
    "02_研发运维SOP与故障应急手册.md": ["rd", "ops", "admin"],
    "03_研发安全与代码发布规范.md": ["rd", "ops", "admin"],
    "04_业务招待与团建费用报销制度.md": ["hr", "finance", "admin"],
    "05_采购申请与固定资产管理办法.md": ["hr", "finance", "admin"],
    "06_考勤休假与加班调休制度.md": ["*"],
    "07_数据库慢查询与Redis性能治理指南.md": ["rd", "ops", "admin"],
    "08_微服务接口规范与全局错误码手册.md": ["rd", "ops", "admin"],
    "09_监控告警分级与值班OnCall规范.md": ["rd", "ops", "admin"],
    "10_研发环境权限申请与数据合规脱敏规范.md": ["ops", "admin"],
}


def main():
    parser = argparse.ArgumentParser(description="导入示例企业知识库")
    parser.add_argument("--force", action="store_true", help="强制重新解析并重建向量索引")
    args = parser.parse_args()

    doc_store = DocStore()
    vec_store = VectorStore()
    pipeline = IngestionPipeline(doc_store, vec_store)

    files = sorted(f for f in os.listdir(SAMPLE_DIR) if f.endswith((".md", ".txt", ".pdf")))
    for fname in files:
        path = os.path.join(SAMPLE_DIR, fname)
        with open(path, "rb") as f:
            raw = f.read()
        cat = CATEGORY_MAP.get(fname, "通用")
        roles = ROLE_MAP.get(fname, ["*"])
        res = pipeline.ingest_bytes(fname, raw, category=cat, allowed_roles=roles, force=args.force)
        print(
            f"[{res.status}] {res.filename} ({cat} | roles={','.join(res.allowed_roles)}) -> "
            f"{res.parent_chunks} parents / {res.child_chunks} children | vector={res.vector_indexed}"
        )
    vec_store.close()


if __name__ == "__main__":
    main()
