"""多格式文档解析器：支持 Markdown（保留标题层级）、PDF（逐页提取）、DOCX（保留标题与表格）与纯文本"""
import io
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from app.schemas import Section

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_DOCX_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
_DOCX_HEADING_STYLE_RE = re.compile(r"(?:heading|标题)\s*([1-6])", re.IGNORECASE)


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


def parse_docx(data: bytes) -> list[Section]:
    """零依赖解析 Word .docx（提取正文段落、保留标题层级路径、将表格转为 Markdown 表格）"""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise ValueError("无效的 .docx 文件（非合法 Zip 压缩包）") from e

    with zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("无效的 .docx 文件（缺少 word/document.xml）")
        xml_bytes = zf.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    body = root.find("w:body", _DOCX_NS)
    if body is None:
        return []

    w_ns = f"{{{_DOCX_NS['w']}}}"
    heading_stack: list[tuple[int, str]] = []
    sections: list[Section] = []
    buf: list[str] = []

    def flush():
        content = "\n\n".join(buf).strip()
        buf.clear()
        if content:
            title = " > ".join(h[1] for h in heading_stack)
            sections.append(Section(title=title, content=content))

    def _para_text(p_elem) -> str:
        return "".join(t.text or "" for t in p_elem.findall(".//w:t", _DOCX_NS)).strip()

    def _heading_level(p_elem) -> int | None:
        ppr = p_elem.find("w:pPr", _DOCX_NS)
        if ppr is None:
            return None
        pstyle = ppr.find("w:pStyle", _DOCX_NS)
        if pstyle is not None:
            val = pstyle.attrib.get(f"{w_ns}val", "")
            m = _DOCX_HEADING_STYLE_RE.search(val)
            if m:
                return int(m.group(1))
        outline = ppr.find("w:outlineLvl", _DOCX_NS)
        if outline is not None:
            val = outline.attrib.get(f"{w_ns}val", "")
            if val.isdigit():
                lvl = int(val) + 1
                if 1 <= lvl <= 6:
                    return lvl
        return None

    for child in body:
        if child.tag == f"{w_ns}p":
            txt = _para_text(child)
            if not txt:
                continue
            lvl = _heading_level(child)
            if lvl is not None:
                flush()
                while heading_stack and heading_stack[-1][0] >= lvl:
                    heading_stack.pop()
                heading_stack.append((lvl, txt))
            else:
                buf.append(txt)
        elif child.tag == f"{w_ns}tbl":
            rows_md: list[str] = []
            for r_idx, tr in enumerate(child.findall("w:tr", _DOCX_NS)):
                cells = []
                for tc in tr.findall("w:tc", _DOCX_NS):
                    cell_txt = " ".join(
                        _para_text(p) for p in tc.findall("w:p", _DOCX_NS) if _para_text(p)
                    )
                    cells.append(cell_txt.replace("|", "\\|"))
                if any(cells):
                    rows_md.append("| " + " | ".join(cells) + " |")
                    if r_idx == 0:
                        rows_md.append("| " + " | ".join(["---"] * len(cells)) + " |")
            if rows_md:
                buf.append("\n".join(rows_md))

    flush()
    return sections


def parse_text(text: str) -> list[Section]:
    cleaned = text.replace("\r\n", "\n").strip()
    return [Section(title="", content=cleaned)] if cleaned else []


def parse_bytes(filename: str, data: bytes) -> list[Section]:
    """根据扩展名分发解析器"""
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".pdf":
        return parse_pdf(data)
    if ext == ".docx":
        return parse_docx(data)
    text = data.decode("utf-8", errors="replace")
    if ext in (".md", ".markdown"):
        return parse_markdown(text)
    if ext in (".txt", ".log", ".csv", ".json"):
        return parse_text(text)
    raise ValueError(f"暂不支持的文件格式: {ext or '无扩展名'}（支持 .md / .pdf / .docx / .txt）")
