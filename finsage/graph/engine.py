"""FinSageEngine：导入与检索的核心引擎。

不依赖 LangGraph 也能直接调用；若安装了 langgraph，则提供 build_graphs() 生成
可可视化的两张 StateGraph。这样既保证"clone 下来就能跑"，又体现课程的双图编排。
"""
from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path

from ..citation import locate_citations
from ..config import LLMConfig, RetrievalConfig, settings
from ..ingestion import build_chunks, parse_markdown, parse_pdf, structure_table
from ..ingestion.table_extractor import find_row_by_label
from ..llm import ABSTAIN_PHRASE, LLMClient
from ..models import Answer, Chunk, Citation
from ..numeric import compute_delta, compute_ratio, compute_yoy, parse_number
from ..numeric.parser import extract_numbers
from ..retrieval import BM25Index, VectorIndex, rerank, rrf_fuse, tokenize

logger = logging.getLogger(__name__)

_ABSTAIN_TEXT = "资料中未找到相关信息，无法回答该问题。"
_CITATION_MARK = re.compile(r"[\[【]\s*(?:来源|资料)?\s*\d+\s*[\]】]")
_ABSTAIN_HINTS = (ABSTAIN_PHRASE, "未找到相关", "未披露", "未提及", "没有披露", "无法回答", "无法确定", "资料不足", "没有找到")
_YOY_WORDS = ("同比", "增长率", "增长", "增长了多少")
_DELTA_WORDS = ("差额", "增加", "减少", "变化")
_LOOKUP_HINTS = ("多少", "是多少", "为多少", "金额", "数值", "几")
_QUARTER_WORDS = ("第一季度", "第二季度", "第三季度", "第四季度", "一季度", "二季度", "三季度", "四季度", "q1", "q2", "q3", "q4")
# 疑问词/虚词字符：含这些字符的 bigram 视为问句噪声，不计入覆盖率
_QUESTION_CHARS = set("吗呢吧啊呀哪谁什怎几多时候请问您你")
# 常见财报口语 -> 报表行标签（按长度倒序替换，避免「归母净利润」误伤「扣非归母净利润」）
_ROW_SYNONYMS = {
    "扣非归母净利润": "归属于上市公司股东的扣除非经常性损益的净利润",
    "扣非净利润": "归属于上市公司股东的扣除非经常性损益的净利润",
    "归母净利润": "归属于上市公司股东的净利润",
    "归母净资产": "归属于上市公司股东的净资产",
    "经营现金流": "经营活动产生的现金流量净额",
    "净资产收益率": "加权平均净资产收益率",
    "每股收益": "基本每股收益",
    "营收": "营业收入",
}


def _norm(text: str) -> str:
    """去掉所有空白并转小写，便于中英文混排标签匹配。"""
    return re.sub(r"\s+", "", text or "").lower()


def _strip_paren(text: str) -> str:
    """去掉括号补充说明，如「基本每股收益（元／股）」-> 「基本每股收益」。"""
    return re.sub(r"[（(][^（()）]*[)）]", "", text)


def _lcs_len(a: str, b: str) -> int:
    """最长公共子串长度（标签很短，直接 DP）。"""
    if not a or not b:
        return 0
    best = 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, start=1):
            if ca == cb:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def _num_close(a: float, b: float, rel: float = 0.01) -> bool:
    """数值近似相等（相对误差），并允许万元/亿元/千元等量纲换算与百分比-小数互换。"""
    if abs(a - b) <= max(abs(b) * rel, 1e-6):
        return True
    for scale in (1e-2, 1e2, 1e-3, 1e3, 1e-4, 1e4, 1e-5, 1e5, 1e-8, 1e8):
        if abs(a - b * scale) <= max(abs(b * scale) * rel, 1e-6):
            return True
    return False


class FinSageEngine:
    def __init__(
        self,
        chunks: list[Chunk] | None = None,
        retrieval: RetrievalConfig | None = None,
        llm: LLMConfig | None = None,
        use_llm: bool | None = None,
    ):
        self.chunks: list[Chunk] = chunks or []
        self.retrieval = retrieval or RetrievalConfig()
        self.bm25 = BM25Index()
        self.vector = VectorIndex(backend=self.retrieval.embedding_backend)
        # LLM 生成：默认跟随环境变量（LLM_API_KEY / LLM_BASE_URL）；use_llm=False 强制关闭
        if use_llm is False:
            self.llm: LLMClient | None = None
        else:
            client = LLMClient(llm)
            self.llm = client if client.enabled else None
        if self.chunks:
            self._build_index()

    def _build_index(self) -> None:
        self.bm25.build(self.chunks)
        if self.retrieval.use_vector:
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
        cfg = self.retrieval
        k = top_k or cfg.top_k or settings.top_k
        ranked: dict[str, list] = {}
        if cfg.use_bm25:
            ranked["bm25"] = self.bm25.search(question, top_k=k * 2)
        if cfg.use_vector:
            ranked["vector"] = self.vector.search(question, top_k=k * 2)
        if not ranked:
            return []
        fused = rrf_fuse(ranked, k=cfg.rrf_k)
        return rerank(question, fused, top_k=k, backend=cfg.reranker)

    def coverage(self, question: str, items: list) -> float:
        """问题内容词（按 IDF 加权）在 top 召回切片中的覆盖率，用于拒答判定。"""
        q_terms = {t for t in tokenize(question) if not (set(t) & _QUESTION_CHARS)}
        if not q_terms:
            return 1.0
        ctx: set[str] = set()
        for it in items[:3]:
            ctx.update(tokenize(it.chunk.text))
        n = max(1, len(self.chunks))
        total = covered = 0.0
        for t in q_terms:
            df = self.bm25.df.get(t, 0)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            total += idf
            if t in ctx:
                covered += idf
        return covered / total if total else 1.0

    @staticmethod
    def _numeric_intent(question: str) -> bool:
        """问题是否在问数值（多少/占比/增长率/差额等）。"""
        if any(k in question for k in _LOOKUP_HINTS + _YOY_WORDS + _DELTA_WORDS):
            return True
        return "占" in question and ("比" in question or "比例" in question)

    @staticmethod
    def _looks_like_abstain(text: str) -> bool:
        """识别 LLM 的拒答回复（要求简短且含固定拒答话术）。"""
        t = (text or "").strip()
        if not t or len(t) > 120:
            return False
        return any(k in t for k in _ABSTAIN_HINTS)

    @staticmethod
    def _numbers_grounded(text: str, context: str, calc_text: str, question: str) -> bool:
        """LLM 答案里的每个数字都必须能在【资料】/【确定性计算结果】/问题中找到出处。

        按绝对值比对：算式里的项可能带负号（如 1,250,000,000 − 1,000,000,000）。
        """
        clean = _CITATION_MARK.sub("", text)
        nums = extract_numbers(clean)
        if not nums:
            return True
        allowed = extract_numbers(context) + extract_numbers(calc_text) + extract_numbers(question)
        if not allowed:
            return False
        return all(any(_num_close(abs(n), abs(a)) for a in allowed) for n in nums)

    def answer(self, question: str) -> Answer:
        """端到端问答：召回 → 拒答判定 → 数值计算 → LLM 生成 / 抽取式 → 引用溯源。"""
        items = self.retrieve(question)
        if not items:
            return Answer(text=_ABSTAIN_TEXT, mode="abstain")

        calc = self._try_calculation(question, items)
        if calc is None:
            threshold = (
                settings.abstain_min_coverage_numeric
                if self._numeric_intent(question)
                else settings.abstain_min_coverage
            )
            if self.coverage(question, items) < threshold:
                return Answer(text=_ABSTAIN_TEXT, mode="abstain")
            calc_text, calc_exprs, calc_cits, value, unit = "", [], [], None, ""
        else:
            calc_text, calc_exprs, calc_cits, value, unit = calc

        context = "\n\n".join(f"[{i+1}] {it.chunk.text}" for i, it in enumerate(items))

        # LLM 生成（配置了 LLM_API_KEY 才启用）：拒答识别 + 数字 grounding 校验，任一不通过则降级
        if self.llm is not None:
            llm_text = self.llm.ask(question, context, calc_text)
            if llm_text:
                if self._looks_like_abstain(llm_text):
                    return Answer(text=llm_text, mode="abstain")
                if self._numbers_grounded(llm_text, context, calc_text, question):
                    citations = calc_cits or locate_citations(llm_text, items)
                    return Answer(
                        text=llm_text,
                        citations=citations,
                        calculations=calc_exprs,
                        mode="llm",
                        answer_value=value,
                        answer_unit=unit,
                    )
                logger.warning("LLM 答案含无法溯源的数字，降级为抽取式：%s", llm_text[:80])

        if calc_text:
            text, mode = self._extractive_with_calc(items, calc_text, calc_cits), "extractive"
        else:
            text, mode = self._extractive(question, items), "extractive"

        citations = calc_cits or locate_citations(text, items)
        return Answer(
            text=text,
            citations=citations,
            calculations=calc_exprs,
            mode=mode,
            answer_value=value,
            answer_unit=unit,
        )

    # ---------- 数值精准计算 ----------
    def _try_calculation(self, question: str, items: list):
        """识别查表 / 同比 / 占比 / 差额类问题，用表格单元格精确作答。

        返回 (结论文本, 表达式列表, 引用列表, answer_value, answer_unit)；无法计算时返回 None。
        """
        table_items = [it for it in items if it.chunk.kind == "table"]
        if not table_items:
            return None

        if any(k in question for k in _YOY_WORDS):
            op = "yoy"
        elif "占" in question and ("比" in question or "比例" in question):
            op = "ratio"
        elif any(k in question for k in _DELTA_WORDS):
            op = "delta"
        elif any(k in question for k in _LOOKUP_HINTS):
            op = "lookup"
        else:
            return None

        tables = []
        for it in table_items[:4]:
            tb = structure_table(_chunk_to_table(it.chunk))
            tb.unit = it.chunk.meta.get("unit") or tb.unit
            tables.append(tb)
        # 先按「行标签完整包含」在所有表里找，全部落空再启用最长公共子串模糊匹配，
        # 避免「归属于上市公司股东的净利润」被同前缀的「…净资产」抢走。
        for allow_lcs in (False, True):
            res = self._calc_from_tables(tables, question, op, allow_lcs)
            if res is not None:
                return res
        return None

    def _calc_from_tables(self, tables: list, question: str, op: str, allow_lcs: bool):
        for tb in tables:
            if op == "lookup":
                res = self._lookup_cell(tb, question, allow_lcs=allow_lcs)
                if res is not None:
                    return res
                continue

            # 按年份升序排列时间列，保证 [上期, 本期] 顺序正确
            time_cols = self._time_columns(tb.headers)
            if len(time_cols) < 2:
                continue
            prev_col, curr_col = time_cols[-2], time_cols[-1]

            if op == "ratio":
                # 占比：跨行取「分子指标 / 分母指标」，在同一本期列
                pair = self._match_ratio_rows(tb, question, allow_lcs=allow_lcs)
                if pair is None:
                    continue
                num_row, den_row = pair
                val, expr = compute_ratio(tb.get_cell(num_row, curr_col), tb.get_cell(den_row, curr_col))
                label = "占比"
                used = [(num_row, curr_col), (den_row, curr_col)]
            else:
                row_idx = self._match_row(tb, question, allow_lcs=allow_lcs)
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

            if val is None:
                continue
            exprs = [f"{label}：{expr}"]
            cits = [
                Citation(source=tb.source, page=tb.page, table_name=tb.name,
                         row=r + 1, col=c, snippet=tb.get_cell(r, c) or "")
                for r, c in used
            ]
            if op == "delta":
                unit = tb.unit
                text = f"{label}为 {val:,.2f}{(' ' + unit) if unit else ''}（{expr}）"
            else:
                unit = "%"
                text = f"{label}为 {val * 100:.2f}%（{expr}）"
            return text, exprs, cits, val, unit
        return None

    def _lookup_cell(self, tb, question: str, require_period: bool = False, allow_lcs: bool = True):
        """单单元格查表：问题命中某行标签 + 某列（年份/季度），直接返回该单元格数值。"""
        q = _norm(question)
        wants_quarter = any(k in q for k in _QUARTER_WORDS)
        row_idx = self._match_row(tb, question, allow_lcs=allow_lcs)
        if row_idx is None:
            return None
        col = self._match_column(tb, question)
        if wants_quarter and (col is None or not any(k in _norm(col) for k in ("季", "q"))):
            return None
        if col is None:
            if require_period:
                return None
            time_cols = self._time_columns(tb.headers)
            if not time_cols:
                return None
            col = time_cols[-1]
        cell = tb.get_cell(row_idx, col)
        val = parse_number(cell)
        if val is None:
            return None
        label = re.sub(r"\s+", "", tb.rows[row_idx][0]) if tb.rows[row_idx] else ""
        raw = cell or ""
        if "%" in raw or "%" in label:
            unit_out, shown = "%", f"{val:,.2f}%"
        elif "元" in label:
            unit_out, shown = "", f"{val:,.2f}"
        else:
            unit_out = tb.unit
            shown = f"{val:,.2f}{(' ' + unit_out) if unit_out else ''}"
        text = f"{col}{label}为 {shown}（来源：{tb.name}）"
        cit = Citation(source=tb.source, page=tb.page, table_name=tb.name, row=row_idx + 1, col=col, snippet=raw)
        return text, [f"查表：{label} @ {col}"], [cit], val, unit_out

    # ---------- 结构化工具（供 Agent 调用）----------
    def _table_blocks(self):
        """按文档顺序遍历所有表格切片，还原为结构化 TableBlock。"""
        for ch in self.chunks:
            if ch.kind != "table":
                continue
            tb = structure_table(_chunk_to_table(ch))
            tb.unit = ch.meta.get("unit") or tb.unit
            yield tb

    def lookup_metric(self, metric: str, period: str | None = None) -> dict | None:
        """查表工具：返回指定指标在指定期间（年度/季度）的精确单元格值 + 单元格级引用。"""
        metric = (metric or "").strip()
        if not metric:
            return None
        q = f"{metric} {period or ''}".strip()
        for allow_lcs in (False, True):
            for tb in self._table_blocks():
                res = self._lookup_cell(tb, q, require_period=bool(period), allow_lcs=allow_lcs)
                if res is None:
                    continue
                text, exprs, cits, val, unit = res
                return {
                    "kind": "value",
                    "text": text,
                    "expressions": exprs,
                    "citations": cits,
                    "value": val,
                    "unit": unit,
                }
        return None

    def compute_metric(
        self,
        op: str,
        metric: str,
        period: str | None = None,
        denominator: str | None = None,
    ) -> dict | None:
        """计算工具：op ∈ {yoy, ratio, delta}，返回精确值、算式与参与计算的原始单元格引用。"""
        op = (op or "").strip().lower()
        metric = (metric or "").strip()
        if op not in ("yoy", "ratio", "delta") or not metric:
            return None
        if op == "ratio" and (not denominator or _norm(metric) == _norm(denominator)):
            # 分子分母同义时占比恒为 100%，通常是规划器把带限定词的指标（如「海外营业收入」）
            # 退化成标准行标签，直接判定未命中。
            return None
        tables = list(self._table_blocks())
        # 先精确行标签包含，全部落空再模糊匹配
        for allow_lcs in (False, True):
            res = self._compute_from_tables(tables, op, metric, period, denominator, allow_lcs)
            if res is not None:
                return res
        return None

    def _compute_from_tables(self, tables, op: str, metric: str, period: str | None,
                             denominator: str | None, allow_lcs: bool):
        for tb in tables:
            time_cols = self._time_columns(tb.headers)
            if len(time_cols) < 2:
                continue
            if period:
                col = self._match_column(tb, period) or self._year_col(time_cols, period)
                if col not in time_cols or time_cols.index(col) == 0:
                    continue
                curr_col, prev_col = col, time_cols[time_cols.index(col) - 1]
            else:
                prev_col, curr_col = time_cols[-2], time_cols[-1]

            if op == "ratio":
                num_row = self._match_row(tb, metric, allow_lcs=allow_lcs)
                den_row = self._match_row(tb, denominator or "", allow_lcs=allow_lcs)
                if num_row is None or den_row is None or num_row == den_row:
                    continue
                val, expr = compute_ratio(tb.get_cell(num_row, curr_col), tb.get_cell(den_row, curr_col))
                label, used = "占比", [(num_row, curr_col), (den_row, curr_col)]
            else:
                row_idx = self._match_row(tb, metric, allow_lcs=allow_lcs)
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
            if val is None:
                continue
            exprs = [f"{label}：{expr}"]
            cits = [
                Citation(source=tb.source, page=tb.page, table_name=tb.name,
                         row=r + 1, col=c, snippet=tb.get_cell(r, c) or "")
                for r, c in used
            ]
            if op == "delta":
                unit = tb.unit
                text = f"{label}为 {val:,.2f}{(' ' + unit) if unit else ''}（{expr}）"
            else:
                unit = "%"
                text = f"{label}为 {val * 100:.2f}%（{expr}）"
            return {
                "kind": "value",
                "text": text,
                "expressions": exprs,
                "citations": cits,
                "value": val,
                "unit": unit,
            }
        return None

    @staticmethod
    def _year_col(time_cols: list[str], period: str) -> str | None:
        """期间写法与列名不一致时按年份对齐，如「2025年末」↔「2025年」。"""
        m = re.search(r"(20\d{2})", period or "")
        if not m:
            return None
        year = m.group(1)
        for c in time_cols:
            if year in c:
                return c
        return None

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
    def _match_column(tb, question: str) -> str | None:
        """按表头匹配列：表头核心词（去括号）出现在问题里取最长；否则按年份对齐。"""
        q = _norm(question)
        best: tuple[int, str] | None = None
        for h in tb.headers:
            core = _strip_paren(_norm(h))
            if not core:
                continue
            if core in q and (best is None or len(core) > best[0]):
                best = (len(core), h)
        if best is not None:
            return best[1]
        m = re.search(r"(20\d{2})", q)
        if m:
            year = m.group(1)
            for h in tb.headers:
                if year in h:
                    return h
        return None

    @staticmethod
    def _match_row(tb, question: str, allow_lcs: bool = True) -> int | None:
        """匹配行标签：口语同义词归一 → 完整标签包含 → 最长公共子串（≥4 字）。"""
        q = _norm(question)
        q_syn = q
        for alias in sorted(_ROW_SYNONYMS, key=len, reverse=True):
            canonical = _ROW_SYNONYMS[alias]
            if alias in q_syn and canonical not in q_syn:
                q_syn = q_syn.replace(alias, canonical)
        variants = (q, q_syn)
        best: tuple[int, int] | None = None
        for idx, row in enumerate(tb.rows):
            if not row:
                continue
            label = _strip_paren(_norm(row[0]))
            if label and any(label in v for v in variants) and (best is None or len(label) > best[0]):
                best = (len(label), idx)
        if best is not None or not allow_lcs:
            return best[1] if best is not None else None
        best_lcs = (0, None)
        for idx, row in enumerate(tb.rows):
            if not row:
                continue
            label = _strip_paren(_norm(row[0]))
            n = max(_lcs_len(label, v) for v in variants)
            if n >= 4 and n > best_lcs[0]:
                best_lcs = (n, idx)
        return best_lcs[1]

    @staticmethod
    def _match_ratio_rows(tb, question: str, allow_lcs: bool = True) -> tuple[int, int] | None:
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
            num_row = FinSageEngine._match_row(tb, num_kw, allow_lcs=allow_lcs)
        if den_row is None:
            den_row = FinSageEngine._match_row(tb, den_kw, allow_lcs=allow_lcs)
        return (num_row, den_row) if num_row is not None and den_row is not None else None

    @staticmethod
    def _best_snippet(question: str, chunk: Chunk, max_chars: int = 300) -> str:
        """从切片里挑与问题词元重叠最高的句子/表格行，而不是整段截断。"""
        q_terms = set(tokenize(question))
        if chunk.kind == "table":
            lines = [ln for ln in chunk.text.splitlines() if ln.strip()]
            if len(lines) <= 2:
                return "\n".join(lines)[:max_chars]
            title, header, body = lines[0], lines[1], lines[2:]
            scored = []
            for i, ln in enumerate(body):
                scored.append((len(q_terms & set(tokenize(ln))), -i, ln))
            scored.sort(reverse=True)
            picked = [title, header] + [ln for _, _, ln in scored[:2]]
            return "\n".join(picked)[:max_chars]
        text = chunk.text.replace("\n", "")
        # 去掉 PDF 每页重复的页眉（如「XX公司2025年年度报告摘要」）
        text = re.sub(r"^[^。；！？]{0,40}年度报告摘要", "", text)
        sentences = [s.strip() for s in re.split(r"(?<=[。；！？])", text) if s.strip()]
        if not sentences:
            return text[:max_chars]
        scored = []
        for i, s in enumerate(sentences):
            scored.append((len(q_terms & set(tokenize(s))), -i, s))
        scored.sort(reverse=True)
        picked: list[str] = []
        total = 0
        for _, _, s in scored[:2]:
            if picked and total + len(s) > max_chars:
                break
            picked.append(s)
            total += len(s)
        picked.sort(key=sentences.index)
        return "".join(picked)[:max_chars]

    @staticmethod
    def _extractive(question: str, items: list) -> str:
        top = items[0].chunk
        snippet = FinSageEngine._best_snippet(question, top)
        loc = f"《{top.source}》" + (f"第{top.page}页" if top.page else "")
        return f"根据{loc}的相关内容：\n{snippet}"

    @staticmethod
    def _extractive_with_calc(items: list, calc_text: str, calc_cits: list) -> str:
        ref = calc_cits[0] if calc_cits else None
        if ref is not None:
            loc = f"《{ref.source}》" + (f"第{ref.page}页" if ref.page else "") + (f" · {ref.table_name}" if ref.table_name else "")
        else:
            top = items[0].chunk
            loc = f"《{top.source}》" + (f"第{top.page}页" if top.page else "")
        return f"{calc_text}\n\n依据：{loc}。"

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
