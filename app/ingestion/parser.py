"""多格式文档解析器：支持 Markdown（保留标题层级）、PDF（逐页提取）与纯文本"""
import io
import os
import re
from app.schemas import Section

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def parse_markdown(text: str) -> list[Section]:
    """按 Markdown 标题层级拆分为 Section，保留完整章节路径（如 '一级 > 二级'）"""
    lines = text.replace("\r\n", "\n").split("\n")
    heading_stack: list[tuple[int, str]] = []
    sections: list[Section] = []
    buf: list[str] = []
    in_code_block = False

    def flush():
        body = "\n".join(buf).strip()
        buf.clear()
        if body:
            title = " > ".join(h[1] for h in heading_stack)
            sections.append(Section(title=title, content=body))

    for line in lines:
        if line.strip().startswith("```"):
            in_code_block = not in_code_block
            buf.append(line)
            continue

        if not in_code_block:
            m = _HEADING_RE.match(line)
            if m:
                flush()
                level = len(m.group(1))
                title_text = m.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title_text))
                continue

        buf.append(line)

    flush()
    if not sections and text.strip():
        sections.append(Section(title="", content=text.strip()))
    return sections


def parse_pdf(data: bytes) -> list[Section]:
    """逐页提取 PDF 文本并保留页码元数据"""
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError("解析 PDF 需要安装 pypdf：pip install pypdf") from e

    reader = PdfReader(io.BytesIO(data))
    sections: list[Section] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(Section(title=f"第{idx}页", page=idx, content=text))
    return sections


def parse_text(text: str) -> list[Section]:
    cleaned = text.replace("\r\n", "\n").strip()
    return [Section(title="", content=cleaned)] if cleaned else []


def parse_bytes(filename: str, data: bytes) -> list[Section]:
    """根据扩展名分发解析器"""
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".pdf":
        return parse_pdf(data)
    text = data.decode("utf-8", errors="replace")
    if ext in (".md", ".markdown"):
        return parse_markdown(text)
    if ext in (".txt", ".log", ".csv", ".json"):
        return parse_text(text)
    raise ValueError(f"暂不支持的文件格式: {ext or '无扩展名'}（支持 .md / .pdf / .txt）")
