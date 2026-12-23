"""PDF / Markdown 解析，保留页码与表格结构。

PDF 解析依赖 pdfplumber；Markdown 解析零依赖，便于无 PDF 时快速跑通流程。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..models import TableBlock


def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def parse_pdf(path: str | Path) -> dict[str, Any]:
    """解析 PDF，返回 {'source':..., 'pages':[{page,text,tables}]}。"""
    import pdfplumber  # 延迟导入，保证核心包轻量

    path = Path(path)
    source = path.name
    pages: list[dict[str, Any]] = []
    with pdfplumber.open(str(path)) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            raw_tables = page.extract_tables() or []
            tables: list[TableBlock] = []
            for t_idx, raw in enumerate(raw_tables, start=1):
                if not raw or len(raw) < 2:
                    continue
                headers = [_clean_cell(c) for c in raw[0]]
                rows = [[_clean_cell(c) for c in row] for row in raw[1:]]
                tables.append(
                    TableBlock(
                        name=f"表{t_idx}",
                        source=source,
                        page=idx,
                        headers=headers,
                        rows=rows,
                    )
                )
            pages.append({"page": idx, "text": text, "tables": tables})
    return {"source": source, "pages": pages}


def parse_markdown(path: str | Path) -> dict[str, Any]:
    """解析 Markdown/纯文本中的表格与段落，按空行分页模拟页码。

    支持 GitHub 风格管道表格：
        | 项目 | 2025年 | 2024年 |
        | --- | --- | --- |
        | 营业收入 | 1,000 | 800 |
    """
    path = Path(path)
    source = path.name
    lines = path.read_text(encoding="utf-8").splitlines()
    pages: list[dict[str, Any]] = []
    cur_text: list[str] = []
    cur_table: list[list[str]] = []
    page_no = 1
    table_no = 0

    def flush_table() -> TableBlock | None:
        nonlocal table_no
        if len(cur_table) < 2:
            cur_table.clear()
            return None
        table_no += 1
        headers = [_clean_cell(c) for c in cur_table[0]]
        rows = [[_clean_cell(c) for c in r] for r in cur_table[1:] if not _is_sep(r)]
        cur_table.clear()
        return TableBlock(name=f"表{table_no}", source=source, page=page_no, headers=headers, rows=rows)

    def flush_page() -> None:
        nonlocal cur_text, page_no
        tables = []
        t = flush_table()
        if t:
            tables.append(t)
        pages.append({"page": page_no, "text": "\n".join(cur_text).strip(), "tables": tables})
        cur_text = []
        page_no += 1

    # 先 flush 当前表格，保证表格文本与标题同页
    def flush_all() -> None:
        flush_page()

    for line in lines:
        stripped = line.strip()
        # 按二级标题（##）分页，使"章节 ≈ 页"，标题与其后的表格/正文同页
        if stripped.startswith("## ") and (cur_text or cur_table):
            flush_all()
            cur_text.append(line)
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if _is_sep(cells):
                continue
            cur_table.append(cells)
        elif stripped:
            cur_text.append(line)
    flush_all()
    # 重新编号表格，保证全局连续
    counter = 0
    for pg in pages:
        for tb in pg["tables"]:
            counter += 1
            tb.name = f"表{counter}"
    return {"source": source, "pages": pages}


def _is_sep(cells: list[str]) -> bool:
    return all(re.fullmatch(r":?-{2,}:?", c.strip()) for c in cells if c.strip()) and any(cells)
