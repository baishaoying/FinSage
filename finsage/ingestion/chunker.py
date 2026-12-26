"""切片：把解析结果转为带引用元数据的 Chunk 列表。"""
from __future__ import annotations

import hashlib
from typing import Any

from ..models import Chunk, TableBlock
from .table_extractor import structure_table, table_to_text


def _chunk_id(*parts: str) -> str:
    raw = "|".join(parts)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]


def build_chunks(parsed: dict[str, Any], max_chars: int = 500) -> list[Chunk]:
    """从 parse_pdf / parse_markdown 的结果构建切片。

    - 表格整体作为一个 table 类型切片（保证行列不割裂）
    - 文本按段落聚合后按 max_chars 切分，保留页码
    """
    source = parsed["source"]
    chunks: list[Chunk] = []
    for page in parsed["pages"]:
        page_no = page["page"]
        page_text = (page.get("text") or "").strip()
        for tb in page["tables"]:
            # 用本页正文（常含“单位：元/千元”等说明）辅助识别表格单位
            table: TableBlock = structure_table(tb, title_hint=page_text)
            text = table_to_text(table)
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(source, str(page_no), table.name, "table"),
                    text=text,
                    source=source,
                    page=page_no,
                    table_name=table.name,
                    kind="table",
                    meta={"headers": table.headers, "unit": table.unit, "n_rows": len(table.rows),
                          "section": table.section},
                )
            )
        text = (page.get("text") or "").strip()
        if not text:
            continue
        buf: list[str] = []
        length = 0
        seg_idx = 0
        for para in text.split("\n"):
            para = para.strip()
            if not para:
                continue
            if length + len(para) > max_chars and buf:
                seg_idx += 1
                chunks.append(_text_chunk(source, page_no, "\n".join(buf), seg_idx))
                buf, length = [], 0
            buf.append(para)
            length += len(para) + 1
        if buf:
            seg_idx += 1
            chunks.append(_text_chunk(source, page_no, "\n".join(buf), seg_idx))
    return chunks


def _text_chunk(source: str, page: int, text: str, seg: int) -> Chunk:
    return Chunk(
        chunk_id=_chunk_id(source, str(page), "text", str(seg)),
        text=text,
        source=source,
        page=page,
        kind="text",
    )
