"""
Parent-Child（父子文档）切块器：
  - Parent Chunk（大块 ~800 字）：保留完整段落/表格上下文，命中后回填给 LLM 生成回答
  - Child Chunk（小块 ~220 字，带重叠）：向量/BM25 检索精度更高，携带章节路径前缀
"""
import re
import uuid
from app.schemas import ChildChunk, ParentChunk, Section

_SENT_SPLIT_RE = re.compile(r"(?<=[。！？；\n])")


def _split_with_overlap(text: str, max_chars: int, overlap: int) -> list[str]:
    """优先按段落/句子边界切分，超长段再按字符滑窗，保证语义完整"""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    # 先按空行分块（保护 Markdown 表格与代码块尽量不被腰斩）
    blocks = [b.strip() for b in re.split(r"\n{2,}", text) if b.strip()]
    units: list[str] = []
    for blk in blocks:
        if len(blk) <= max_chars:
            units.append(blk)
        elif blk.startswith("```") or "|" in blk.split("\n", 1)[0]:
            # 表格/代码块按行切，避免破坏单元格
            lines = blk.split("\n")
            cur = ""
            for ln in lines:
                if cur and len(cur) + len(ln) + 1 > max_chars:
                    units.append(cur)
                    cur = ln
                else:
                    cur = f"{cur}\n{ln}" if cur else ln
            if cur:
                units.append(cur)
        else:
            # 普通长段按句号/换行切
            sents = [s for s in _SENT_SPLIT_RE.split(blk) if s]
            for s in sents:
                if len(s) <= max_chars:
                    units.append(s)
                else:
                    step = max(1, max_chars - overlap)
                    for i in range(0, len(s), step):
                        units.append(s[i:i + max_chars])

    chunks: list[str] = []
    cur = ""
    for u in units:
        sep = "\n" if cur and not cur.endswith("\n") else ""
        if cur and len(cur) + len(sep) + len(u) > max_chars:
            chunks.append(cur.strip())
            tail = cur[-overlap:] if overlap > 0 else ""
            cur = (tail + "\n" + u).strip() if tail else u
        else:
            cur = f"{cur}{sep}{u}" if cur else u
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def build_parent_child_chunks(
    doc_id: str,
    filename: str,
    sections: list[Section],
    category: str = "通用",
    allowed_roles: list[str] | None = None,
    parent_size: int = 800,
    parent_overlap: int = 80,
    child_size: int = 220,
    child_overlap: int = 40,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """将解析后的 Section 列表切分为 (parents, children)"""
    roles = list(allowed_roles) if allowed_roles else ["*"]
    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []
    p_idx = 0
    c_idx = 0

    for sec in sections:
        prefix = f"【{sec.title}】\n" if sec.title else ""
        p_texts = _split_with_overlap(sec.content, parent_size, parent_overlap)
        for pt in p_texts:
            p_idx += 1
            parent_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:p:{p_idx}"))
            full_parent = f"{prefix}{pt}" if prefix else pt
            parents.append(
                ParentChunk(
                    parent_id=parent_id,
                    doc_id=doc_id,
                    filename=filename,
                    section=sec.title,
                    page=sec.page,
                    category=category,
                    allowed_roles=roles,
                    content=full_parent,
                )
            )

            c_texts = _split_with_overlap(pt, child_size, child_overlap)
            for ct in c_texts:
                c_idx += 1
                chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:c:{c_idx}"))
                child_body = f"{prefix}{ct}" if prefix else ct
                children.append(
                    ChildChunk(
                        chunk_id=chunk_id,
                        parent_id=parent_id,
                        doc_id=doc_id,
                        filename=filename,
                        section=sec.title,
                        page=sec.page,
                        category=category,
                        allowed_roles=roles,
                        content=child_body,
                    )
                )

    return parents, children
