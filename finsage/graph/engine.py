"""FinSageEngine：导入与检索的核心引擎。

不依赖 LangGraph 也能直接调用；若安装了 langgraph，则提供 build_graphs() 生成
可可视化的两张 StateGraph。这样既保证"clone 下来就能跑"，又体现课程的双图编排。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..citation import locate_citations
from ..config import settings
from ..ingestion import build_chunks, parse_markdown, parse_pdf, structure_table
from ..ingestion.table_extractor import find_column_by_header, find_row_by_label
from ..llm import ask_llm
from ..models import Answer, Chunk
from ..numeric import compute_delta, compute_ratio, compute_yoy, parse_number
from ..retrieval import BM25Index, VectorIndex, rerank, rrf_fuse


class FinSageEngine:
    def __init__(self, chunks: list[Chunk] | None = None):
        self.chunks: list[Chunk] = chunks or []
        self.bm25 = BM25Index()
        self.vector = VectorIndex()
        if self.chunks:
            self._build_index()

    def _build_index(self) -> None:
        self.bm25.build(self.chunks)
        self.vector.build(self.chunks)

    # ---------- 导入流程 ----------
    def ingest_file(self, path: str | Path) -> list[Chunk]:
        path = Path(path)
        if path.suffix.lower() == ".pdf":
            parsed = parse_pdf(path)
        else:
            parsed = parse_markdown(path)
        new_chunks = build_chunks(parsed)
        self._merge_chunks(new_chunks)
        return new_chunks

    def _merge_chunks(self, new_chunks: list[Chunk]) -> None:
        existing = {c.chunk_id for c in self.chunks}
        for ch in new_chunks:
            if ch.chunk_id not in existing:
                self.chunks.append(ch)
                existing.add(ch.chunk_id)
        self._build_index()

    def save_index(self, path: str | Path | None = None) -> Path:
        path = Path(path or settings.index_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "chunks": [c.to_dict() for c in self.chunks]}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load_index(cls, path: str | Path | None = None) -> "FinSageEngine":
        path = Path(path or settings.index_path)
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in data.get("chunks", [])]
        return cls(chunks)

    # ---------- 检索流程 ----------
    def retrieve(self, question: str, top_k: int | None = None) -> list:
        top_k = top_k or settings.top_k
        bm25_hits = self.bm25.search(question, top_k=top_k * 2)
        vector_hits = self.vector.search(question, top_k=top_k * 2)
        fused = rrf_fuse({"bm25": bm25_hits, "vector": vector_hits})
        return rerank(question, fused, top_k=top_k)

    def answer(self, question: str) -> Answer:
        """端到端问答：召回 → 数值计算 → 生成 → 引用溯源。"""
        items = self.retrieve(question)
        if not items:
            return Answer(text="资料中未找到相关信息，请先导入财报文档。")

        calc_text, calc_exprs, calc_citations = self._try_calculation(question, items)
        context = "\n\n".join(f"[{i+1}] {it.chunk.text}" for i, it in enumerate(items))
        llm_text = ask_llm(question, (context + ("\n\n" + calc_text if calc_text else "")))

        if llm_text:
            text, mode = llm_text, "llm"
        elif calc_text:
            text, mode = self._extractive_with_calc(question, items, calc_text), "extractive"
        else:
            text, mode = self._extractive(question, items), "extractive"

        citations = calc_citations or locate_citations(text, items)
        return Answer(text=text, citations=citations, calculations=calc_exprs, mode=mode)

    # ---------- 数值精准计算 ----------
    def _try_calculation(self, question: str, items: list) -> tuple[str, list[str], list]:
        """识别同比/占比/差额类问题，用表格单元格精确计算，杜绝 LLM 心算。

        返回 (算式和结论, 计算表达式列表, 参与计算的原始单元格引用列表)。
        """
        from ..models import Citation

        table_items = [it for it in items if it.chunk.kind == "table"]
        if not table_items:
            return "", [], []

        op = "yoy" if any(k in question for k in ("同比", "增长率", "增长", "增长了多少")) else (
            "ratio" if "占" in question and ("比" in question or "比例" in question) else (
                "delta" if any(k in question for k in ("差额", "增加多少", "减少多少", "变化")) else None
            )
        )
        if op is None:
            return "", [], []

        exprs: list[str] = []
        for it in table_items[:3]:
            tb = structure_table(_chunk_to_table(it.chunk))
            # 按年份升序排列时间列，保证 [上期, 本期] 顺序正确
            time_cols = self._time_columns(tb.headers)
            if len(time_cols) < 2:
                continue
            prev_col, curr_col = time_cols[-2], time_cols[-1]
            used: list[tuple[int, str]] = []

            if op == "ratio":
                # 占比：跨行取「分子指标 / 分母指标」，在同一本期列
                pair = self._match_ratio_rows(tb, question)
                if pair is None:
                    continue
                num_row, den_row = pair
                val, expr = compute_ratio(
                    tb.get_cell(num_row, curr_col), tb.get_cell(den_row, curr_col)
                )
                label = "占比"
                used = [(num_row, curr_col), (den_row, curr_col)]
            else:
                row_idx = self._match_row(tb, question)
                if row_idx is None:
                    continue
                v_prev, v_curr = tb.get_cell(row_idx, prev_col), tb.get_cell(row_idx, curr_col)
                if op == "yoy":
                    val, expr = compute_yoy(v_curr, v_prev)
                    label = "同比增长率"
                else:
                    val, expr = compute_delta(v_curr, v_prev)
                    label = "差额"
                used = [(row_idx, prev_col), (row_idx, curr_col)]

            if val is not None:
                exprs.append(f"{label}：{expr}")
                cits = [
                    Citation(source=tb.source, page=tb.page, table_name=tb.name,
                             row=r + 1, col=c, snippet=tb.get_cell(r, c) or "")
                    for r, c in used
                ]
                return f"{label}为 {val:.4f}（{expr}）", exprs, cits
        return "", [], []

    @staticmethod
    def _time_columns(headers: list[str]) -> list[str]:
        """从表头中提取年份列并按年份升序排列。"""
        year_cols: list[tuple[int, str]] = []
        for h in headers:
            m = re.search(r"(20\d{2})", h)
            if m:
                year_cols.append((int(m.group(1)), h))
        year_cols.sort(key=lambda x: x[0])
        return [h for _, h in year_cols]

    @staticmethod
    def _match_row(tb, question: str) -> int | None:
        for kw in ("归母净利润", "营业收入", "营业成本", "研发费用", "销售费用", "总资产", "总负债", "货币资金", "净利润"):
            if kw in question:
                idx = find_row_by_label(tb, kw)
                if idx is not None:
                    return idx
        return None

    @staticmethod
    def _match_ratio_rows(tb, question: str) -> tuple[int, int] | None:
        """识别「A 占 B 的比例」中的分子行与分母行。"""
        m = re.search(r"(.+?)\s*占\s*(.+?)\s*的?(?:比例|比)", question)
        if not m:
            return None
        num_kw, den_kw = m.group(1), m.group(2)
        # 去掉问题里修饰性的年份/数字
        num_kw = re.sub(r"20\d{2}\s*年?", "", num_kw).strip()
        den_kw = re.sub(r"20\d{2}\s*年?", "", den_kw).strip()
        num_row = find_row_by_label(tb, num_kw) if num_kw else None
        den_row = find_row_by_label(tb, den_kw) if den_kw else None
        if num_row is None:
            num_row = FinSageEngine._match_row(tb, num_kw)
        if den_row is None:
            den_row = FinSageEngine._match_row(tb, den_kw)
        return (num_row, den_row) if num_row is not None and den_row is not None else None

    @staticmethod
    def _extractive(question: str, items: list) -> str:
        top = items[0].chunk
        first_line = top.text.splitlines()[0] if top.text else ""
        return f"根据《{top.source}》{('第' + str(top.page) + '页') if top.page else ''}的相关内容：\n{top.text[:400]}"

    @staticmethod
    def _extractive_with_calc(question: str, items: list, calc_text: str) -> str:
        top = items[0].chunk
        return f"{calc_text}\n\n依据：《{top.source}》{('第' + str(top.page) + '页') if top.page else ''} · {top.table_name or '正文'}。"

    # ---------- LangGraph 可视化双图（可选依赖）----------
    def build_graphs(self):
        """安装 langgraph 后返回 (import_graph, query_graph) 两张 StateGraph。"""
        from langgraph.graph import END, START, StateGraph
        from .state import ImportState, QueryState

        def node_parse(state: ImportState) -> ImportState:
            return {"chunks": self.ingest_file(state["file_path"]), "source": Path(state["file_path"]).name}

        def node_index(state: ImportState) -> ImportState:
            return {"n_chunks": len(self.chunks)}

        ig = StateGraph(ImportState)
        ig.add_node("parse", node_parse)
        ig.add_node("index", node_index)
        ig.add_edge(START, "parse")
        ig.add_edge("parse", "index")
        ig.add_edge("index", END)

        def node_recall(state: QueryState) -> QueryState:
            return {"retrieved": self.retrieve(state["question"])}

        def node_answer(state: QueryState) -> QueryState:
            return {"answer": self.answer(state["question"])}

        qg = StateGraph(QueryState)
        qg.add_node("recall", node_recall)
        qg.add_node("answer", node_answer)
        qg.add_edge(START, "recall")
        qg.add_edge("recall", "answer")
        qg.add_edge("answer", END)
        return ig.compile(), qg.compile()


def _chunk_to_table(chunk: Chunk):
    """从表格切片文本还原 TableBlock（用于计算）。"""
    from ..models import TableBlock
    lines = chunk.text.splitlines()
    headers = [h.strip() for h in lines[1].split("|")] if len(lines) > 1 else []
    rows = [[c.strip() for c in ln.split("|")] for ln in lines[2:]]
    return TableBlock(
        name=chunk.table_name or "表",
        source=chunk.source,
        page=chunk.page,
        headers=headers,
        rows=rows,
    )
