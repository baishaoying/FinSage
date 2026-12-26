"""Agentic RAG：LLM 规划（Function Calling）→ 并行工具执行 → 多轮再规划 → 生成 → 校验 的状态机。

状态图（LangGraph StateGraph；未安装 langgraph 时自动退化为顺序执行）：

    START ─► plan ─(有工具调用)─► act ─┐
              ▲                       │
              └───────────────────────┘   （工具结果回填给模型，进入下一轮；最多 max_rounds 轮）
              │
              └─(无工具调用 / 达到轮次上限)─► respond ─► END

工具（均为确定性实现，见 FinSageEngine）：
- lookup_table(metric, period, company)      查表：某指标某期间的精确单元格值 + 单元格级引用
- compute_metric(op, metric, ..., company)   计算：同比(yoy) / 占比(ratio) / 差额(delta)
- compare_metric(metric, period, op, ...)    多公司对比：统一口径（元/千元/万元换算）后给出谁更高
- search_documents(query, company)           全文检索：供事实类问题生成答案（LLM 生成 + grounding 校验）
- abstain                                    资料不足时拒答

多文档：语料含多份年报时，company 参数把检索/取数限制在该公司文档内（engine.resolve_source）；
模型漏传 company 时按问题里的公司名兜底（engine.infer_source）。

多轮与并行：
- 模型可以在同一轮一次返回多个 tool_calls（例如同时查营业收入与归母净利润），
  Agent 用线程池并行执行（AGENT_PARALLEL_TOOLS=0 可关闭），结果按调用顺序回填为 role=tool 消息；
- 模型看到工具结果后可以继续调用工具（例如先查表、再算同比），直到给出自然语言结论或达到轮次上限
  （AGENT_MAX_ROUNDS，默认 3）；达到上限后再问一次模型（不带 tools）做总结，模型不总结则用确定性结果汇总；
- 任何工具未命中、LLM 失败或 grounding 不通过都会回退到引擎现有管线（确定性计算 + 覆盖率拒答 + 抽取式）。

上下文与缓存（控制多轮 token 增长）：
- 工具结果缓存（AGENT_CACHE_SIZE，默认 128 条 LRU）：工具均为确定性实现，同一索引上相同调用直接复用结果；
  同一道题里完全重复的调用只回填一行提示（结果见上文），不再重复塞入大段检索片段；
- 历史压缩（AGENT_HISTORY_BUDGET，默认 1500 字符）：历史工具结果总长度超预算时，把更早轮次的工具结果
  压成一行摘要，最近一轮保持完整；最终答案使用的证据（evidence）始终保留完整结果。
"""
from __future__ import annotations

import copy
import json
import logging
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict

from .citation import locate_citations
from .config import settings
from .graph.engine import FinSageEngine
from .llm import LLMClient
from .models import Answer

logger = logging.getLogger(__name__)

_ABSTAIN_TEXT = "资料中未找到相关信息，无法回答该问题。"
_CONTEXT_TOP_N = 3          # 回填给模型的检索片段数
_CONTEXT_SNIPPET = 600      # 每个片段截断字符数
_MAX_CONTEXT_ITEMS = 8      # 多轮累积后最多保留的片段数
_SUMMARY_CHARS = 240        # 压缩旧轮次工具结果时保留的首行字符数

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_table",
            "description": "查询财报表格中某个指标在指定期间的数值（如 营业收入、归属于上市公司股东的净利润、总资产、基本每股收益），返回精确数值与单元格引用",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "description": "报表指标名，如 营业收入、归母净利润、总资产"},
                    "period": {"type": "string", "description": "期间，如 2025年、2024年、第三季度；不确定时留空取最新期"},
                    "company": {"type": "string", "description": "公司名，如 贵州茅台、美的集团；语料包含多份年报时必填"},
                },
                "required": ["metric"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_metric",
            "description": "对财报指标做确定性计算：yoy=同比增长率，ratio=占比(需 denominator)，delta=与上期的差额，trend=多年份趋势(逐年值与同比)，cagr=复合增长率（后两者用 period 传年份范围，如 2023-2025 或 近三年）",
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["yoy", "ratio", "delta", "trend", "cagr"], "description": "计算类型"},
                    "metric": {"type": "string", "description": "指标名，如 营业收入、归母净利润"},
                    "period": {"type": "string", "description": "期间，如 2025年；留空取最新期。op=trend/cagr 时传年份范围，如 2023-2025 或 近三年（留空默认近三年）"},
                    "denominator": {"type": "string", "description": "ratio 时的分母指标，如 营业收入"},
                    "company": {"type": "string", "description": "公司名，如 贵州茅台、美的集团；语料包含多份年报时必填"},
                },
                "required": ["op", "metric"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_metric",
            "description": "多公司对比：从各公司年报中取同一指标（数值 value / 同比增长率 yoy / 占比 ratio），统一口径后给出哪家更高",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "description": "指标名，如 营业收入、归母净利润、总资产"},
                    "period": {"type": "string", "description": "期间，如 2025年；留空取最新期"},
                    "op": {"type": "string", "enum": ["value", "yoy", "ratio"], "description": "value=数值对比，yoy=同比增长率对比，ratio=占比对比"},
                    "denominator": {"type": "string", "description": "op=ratio 时的分母指标，如 营业收入"},
                    "companies": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "参与对比的公司名，如 [\"贵州茅台\", \"美的集团\"]；留空则对比语料中所有公司",
                    },
                },
                "required": ["metric"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "在年报全文中检索相关段落，用于回答文字类/事实类问题（主营业务、销售模式、联系方式、审计机构等）",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或改写后的问题"},
                    "company": {"type": "string", "description": "公司名，如 贵州茅台、美的集团；语料包含多份年报时必填"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "abstain",
            "description": "当资料中没有相关信息、无法回答时使用，不要猜测",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string", "description": "拒答原因"}},
                "required": ["reason"],
            },
        },
    },
]

PLANNER_PROMPT = """你是中文财报问答系统的规划器。你可以调用工具获取财报数据，一次可以调用多个工具，也可以根据工具结果继续调用，直到能回答用户问题。

工具选择规则：
- 问某个指标的具体数值（多少 / 是多少）→ lookup_table
- 问同比增长率 / 增速 / 增长率 → compute_metric(op=yoy)
- 问 A 占 B 的比例 / 占比 → compute_metric(op=ratio, denominator=B)
- 问增加/减少/变化了多少（金额差额）→ compute_metric(op=delta)
- 问近三年 / 多年趋势 / 逐年变化 / 各年分别是多少 → compute_metric(op=trend, period=年份范围或留空取近三年)
- 问复合增长率 / 年复合增速（CAGR）→ compute_metric(op=cagr, period=年份范围或留空取近三年)
- 问题要求对比多家公司（哪家更高 / 谁更高 / 分别多少 / 比较 / 高于）→ compare_metric：数值对比 op=value，增长率对比 op=yoy，占比对比 op=ratio；companies 传问题里出现的公司名列表
- 语料包含多家公司年报时，lookup_table / compute_metric / search_documents 必须传 company（用问题里出现的公司名，如 贵州茅台、美的集团），不要把一家公司的数据当成另一家的
- 同一公司有多年度年报时，company 只传公司简称（不带年份），具体年份通过 period 指定（如 2023年 / 2023年末）；compare_metric 也按 period 的年份取数；趋势/CAGR 的 period 传年份范围（如 2021-2025 / 近三年）
- 问题涉及多个指标、多个年份或多个期间时，在同一轮并行发起多个工具调用（如同时查营业收入与归母净利润）
- 如果问题里的指标带限定词（如 海外、境内、某子公司、某产品），而该限定指标不是报表里的标准行，不要用标准指标顶替（例如把「海外营业收入占比」写成 营业收入/营业收入），应改用 search_documents 或 abstain
- 问文字类 / 事实类问题（是什么、是谁、哪些、何时、多少个）→ search_documents
- 资料里明显没有披露的信息（如未披露的指标、未发生的会议）→ abstain

拿到工具结果后：
- 数值 / 计算 / 对比结果已是确定性结果，直接采用，不要自行重算或改写数字；
- 工具提示未命中时，可换指标全称、指定期间，或改用其他工具；仍无法回答则只回复"资料中未找到相关信息，无法回答该问题。"
- 回答文字类问题时用 [来源N] 标注资料编号。"""


class AgentState(TypedDict, total=False):
    question: str
    messages: list[dict[str, Any]]      # 规划器的多轮对话历史（assistant tool_calls + tool 结果）
    calls: list[dict[str, Any]]         # 本轮规划出的工具调用
    results: list[dict[str, Any]]       # 本轮工具执行结果
    evidence: list[dict[str, Any]]      # 跨轮累积的工具结果
    last_tool_count: int                # 最近一轮工具调用的个数（上下文压缩时保留这一轮完整结果）
    round: int                          # 已执行的工具轮次
    final_text: str                     # 模型给出的自然语言结论（直接作答或总结）
    answer: Answer


def _langgraph_available() -> bool:
    try:
        import langgraph.graph  # noqa: F401
        return True
    except Exception:  # pragma: no cover - 取决于本地依赖
        return False


class FinSageAgent:
    """LLM 工具调用 Agent：多轮 plan → act（可并行）→ respond 的 LangGraph 状态机。"""

    def __init__(
        self,
        engine: FinSageEngine,
        llm: LLMClient | None = None,
        use_graph: bool | None = None,
        max_rounds: int | None = None,
        parallel: bool | None = None,
        history_budget: int | None = None,
        cache_size: int | None = None,
    ):
        self.engine = engine
        self.llm = llm if llm is not None else engine.llm
        if self.llm is None or not self.llm.enabled:
            raise ValueError("FinSageAgent 需要 LLM：请配置 LLM_API_KEY / LLM_BASE_URL 或传入已启用的 LLMClient")
        self.use_graph = _langgraph_available() if use_graph is None else bool(use_graph)
        self.max_rounds = max(0, int(settings.agent_max_rounds if max_rounds is None else max_rounds))
        self.parallel = settings.agent_parallel_tools if parallel is None else bool(parallel)
        # 多轮上下文压缩预算（历史工具结果总字符数超过它时压缩更早轮次；0 = 关闭）
        self.history_budget = max(0, int(settings.agent_history_budget if history_budget is None else history_budget))
        # 工具结果缓存条数（LRU；0 = 关闭）与 TTL 秒数（0 = 永不过期）
        self.cache_size = max(0, int(settings.agent_cache_size if cache_size is None else cache_size))
        self.cache_ttl = max(0.0, float(settings.agent_cache_ttl or 0))
        self._cache: "OrderedDict[str, tuple[float, dict[str, Any]]]" = OrderedDict()
        self._cache_lock = threading.Lock()
        self._compiled = None
        # 运行统计 / 本轮已调用集合按线程隔离：同一 Agent 实例被并发请求复用时互不串数据
        self._tls = threading.local()
        self.last_run_stats = self._new_stats()

    @property
    def last_run_stats(self) -> dict[str, Any]:
        """当前线程最近一次运行的统计（线程隔离；跨线程读取互不影响）。"""
        stats = getattr(self._tls, "stats", None)
        if stats is None:
            stats = self._new_stats()
            self._tls.stats = stats
        return stats

    @last_run_stats.setter
    def last_run_stats(self, value: dict[str, Any]) -> None:
        self._tls.stats = value

    @property
    def _run_seen(self) -> set[str]:
        seen = getattr(self._tls, "seen", None)
        if seen is None:
            seen = set()
            self._tls.seen = seen
        return seen

    @_run_seen.setter
    def _run_seen(self, value: set[str]) -> None:
        self._tls.seen = value

    @staticmethod
    def _new_stats() -> dict[str, Any]:
        """单题运行统计：工具轮数、调用次数与分布、并行轮数、缓存/压缩情况（供评测/可观测性使用）。"""
        return {
            "rounds": 0,
            "tool_calls": 0,
            "parallel_rounds": 0,
            "tools": {},
            "cache_hits": 0,
            "repeat_calls": 0,
            "compressed_chars": 0,
            "trace": [],
        }

    def clear_cache(self) -> None:
        """清空工具结果缓存（索引内容更新后调用）。"""
        with self._cache_lock:
            self._cache.clear()
            self._run_seen = set()

    # ---------- 状态机节点 ----------
    @staticmethod
    def _clean_content(content: str) -> str:
        """过滤模型把工具调用标记（如 DeepSeek 的 DSML 标记）误当正文输出的情况。"""
        text = (content or "").strip()
        if not text:
            return ""
        markers = ("<｜｜DSML｜｜", "<|tool", "invoke name=", "<function=", "</｜｜DSML")
        if any(m in text for m in markers):
            logger.warning("模型输出疑似工具调用标记而非正文，已丢弃：%s", text[:80])
            return ""
        return text

    def _plan(self, state: AgentState) -> dict[str, Any]:
        question = state["question"]
        rnd = int(state.get("round") or 0)
        # 发给模型前压缩更早轮次的工具结果（最近一轮保持完整），控制多轮对话的 token 增长
        history = self._compress_history(list(state.get("messages") or []), int(state.get("last_tool_count") or 0))
        messages = [
            {"role": "system", "content": PLANNER_PROMPT},
            {"role": "user", "content": question},
        ] + history

        if rnd >= self.max_rounds:
            # 轮次用尽：显式禁止再调用工具（tool_choice="none"），让模型基于已有工具结果做总结
            msg = self.llm.chat_message(messages, tools=TOOLS, tool_choice="none")
            return {"calls": [], "final_text": self._clean_content((msg or {}).get("content", ""))}

        msg = self.llm.chat_message(messages, tools=TOOLS, tool_choice="auto")
        if msg is None:
            return {"calls": [], "final_text": ""}
        calls = msg.get("tool_calls") or []
        if calls:
            return {"calls": calls, "final_text": ""}
        content = self._clean_content(msg.get("content") or "")
        return {"calls": [], "final_text": content}

    def _act(self, state: AgentState) -> dict[str, Any]:
        rnd = int(state.get("round") or 0)
        calls = [
            dict(c, id=c.get("id") or f"call_{rnd}_{i}", name=c.get("name", ""), arguments=c.get("arguments") or {})
            for i, c in enumerate(state.get("calls") or [])
        ]
        results = self._execute_calls(calls, state["question"])
        st = self.last_run_stats
        st["rounds"] += 1
        st["tool_calls"] += len(calls)
        if len(calls) > 1:
            st["parallel_rounds"] += 1
        for c in calls:
            st["tools"][c["name"]] = st["tools"].get(c["name"], 0) + 1
        # 工具调用轨迹（供 API/前端展示 Agent 的每一步：轮次、工具、参数、结果摘要）
        trace = st.setdefault("trace", [])
        for c, r in zip(calls, results):
            kind = r.get("kind")
            if kind in ("value", "compare"):
                summary = str(r.get("text") or "")[:240]
            elif kind == "context":
                summary = f"召回 {len(r.get('items') or [])} 个切片"
            elif kind == "abstain":
                summary = f"拒答：{r.get('reason') or ''}"
            else:
                summary = "未命中"
            trace.append({
                "round": rnd + 1,
                "tool": c["name"],
                "arguments": c.get("arguments") or {},
                "kind": kind,
                "summary": summary,
                "cached": bool(r.get("_cached")),
                "duplicate": bool(r.get("_duplicate")),
            })
        # 回填 assistant(tool_calls) + 每个调用对应的 tool 消息，供下一轮规划使用
        history = list(state.get("messages") or [])
        history.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {
                        "name": c["name"],
                        "arguments": json.dumps(c.get("arguments") or {}, ensure_ascii=False),
                    },
                }
                for c in calls
            ],
        })
        for c, r in zip(calls, results):
            history.append({"role": "tool", "tool_call_id": c["id"], "content": self._format_result(c, r)})
        # 本次运行内完全重复的调用（缓存命中的重复调用）不重复计入证据：首次结果已保留
        evidence = list(state.get("evidence") or []) + [r for r in results if not r.get("_duplicate")]
        return {
            "results": results,
            "evidence": evidence,
            "messages": history,
            "last_tool_count": len(calls),
            "round": int(state.get("round") or 0) + 1,
        }

    def _respond(self, state: AgentState) -> dict[str, Any]:
        question = state["question"]
        evidence = list(state.get("evidence") or [])
        final_text = (state.get("final_text") or "").strip()

        values = self._dedupe_values([r for r in evidence if r.get("kind") == "value"])
        compares = [r for r in evidence if r.get("kind") == "compare"]
        contexts = [r for r in evidence if r.get("kind") == "context"]
        abstains = [r for r in evidence if r.get("kind") == "abstain"]
        items = self._merge_items(contexts)
        query = " ".join(str(r.get("query") or "") for r in contexts if r.get("query"))

        # 1) 模型给出了自然语言结论（直接作答，或看到工具结果后的总结）
        #    已有确定性对比结果时不让模型改写结论：对比题的「谁更高」由统一口径计算给出
        if final_text and not compares:
            if not evidence:
                return {"answer": self._answer_direct(question, final_text)}
            # 模型明确表示资料中没有相关信息 → 直接拒答（即使工具查到了别的指标，也不能拿来顶替）
            if self.engine._looks_like_abstain(final_text, relaxed=not (values or compares)):
                return {"answer": Answer(text=final_text, mode="abstain")}
            context_text = "\n\n".join(it.chunk.text for it in items)
            # 允许的数字出处 = 检索片段 + 工具结果（含引用定位里的页码/行号，模型总结时常会带上）
            calc_text = "\n".join(self._format_result({"name": r.get("tool", "")}, r) for r in values)
            if self.engine._numbers_grounded(final_text, context_text, calc_text, question):
                citations = self._value_citations(values) or locate_citations(final_text, items)
                return {"answer": self._make_answer(final_text, question, values, citations)}
            logger.warning("Agent 生成答案含无法溯源的数字（%s），改用确定性汇总：%s", question, final_text[:80])

        # 2) 工具已给出确定值 / 对比结论：数值、结论与引用直接来自确定性工具，不由 LLM 改写
        if values or compares:
            # 问题点名的指标（毛利率 / 研发费用 / 资产负债率等）不在确定性结果里 → 不能拿别的指标
            # （如查到的营业收入、营业成本）顶替作答，直接拒答
            group = self.engine._guarded_metric(question)
            if group and values and not compares:
                blob = "\n".join(
                    " ".join(str(r.get(k) or "") for k in ("metric", "denominator", "text")) for r in values
                )
                if not any(term in blob for term in group):
                    return {"answer": Answer(text=_ABSTAIN_TEXT, mode="abstain")}
            text = "\n".join(str(r.get("text") or "") for r in [*values, *compares])
            citations = self._value_citations(values) + self._compare_citations(compares)
            if items:
                ctx_ans = self._answer_from_context(question, items, query)
                if not ctx_ans.abstained:
                    text = f"{text}\n\n{ctx_ans.text}"
                    citations = citations + list(ctx_ans.citations)
            ans = self._make_answer(text, question, values, citations)
            ans.calculations = [e for r in values for e in (r.get("expressions") or [])]
            return {"answer": ans}

        # 3) 只有检索片段：覆盖率判定 + LLM 生成 + grounding
        if items:
            return {"answer": self._answer_from_context(question, items, query)}

        # 4) 显式拒答
        if abstains:
            return {"answer": Answer(text=_ABSTAIN_TEXT, mode="abstain")}

        # 5) 工具全部未命中 / LLM 失败：回退到引擎现有管线
        return {"answer": self.engine.answer(question)}

    # ---------- 工具执行 ----------
    def _execute_calls(self, calls: list[dict[str, Any]], question: str) -> list[dict[str, Any]]:
        """执行一轮里的全部工具调用；多个调用时并行执行，结果顺序与调用顺序一致。"""
        if not calls:
            return []
        if len(calls) == 1 or not self.parallel:
            return [self._execute_call(c, question) for c in calls]
        with ThreadPoolExecutor(max_workers=min(4, len(calls))) as pool:
            return list(pool.map(lambda c: self._execute_call(c, question), calls))

    def _execute_call(self, call: dict[str, Any], question: str) -> dict[str, Any]:
        name = call.get("name", "")
        args = call.get("arguments") or {}
        if not isinstance(args, dict):
            args = {}
        # 多文档语料：优先用模型传入的 company；模型漏传时按问题文本里的公司名兜底
        # 同公司有多个年度文档时，用 period 里的年份选对应年度摘要（如 period="2023年" → 2023 年摘要）
        company = str(args.get("company") or "").strip()
        source: str | None = None
        if company:
            source = self.engine.resolve_source(company, period=args.get("period"))
            if source is None:
                logger.info("未找到公司 %r 对应的文档，判定未命中", company)
                return {"kind": "none", "tool": name}
        elif len(self.engine.sources) > 1:
            source = self.engine.infer_source(question)
        # 工具结果缓存：确定性工具在同一索引上结果可复用；同一题内重复调用只回填一行提示
        key_args = dict(args)
        if name == "search_documents" and not str(key_args.get("query") or "").strip():
            key_args["query"] = question
        if name == "compare_metric":
            comps = key_args.get("companies") or None
            if isinstance(comps, str):
                comps = [comps]
            if not comps and len(self.engine.sources) > 1:
                inferred = self.engine.companies_in_question(question)
                if len(inferred) >= 2:
                    comps = inferred
            key_args["companies"] = comps
        key = self._cache_key(name, key_args, source)
        cached = self._cache_get(key)
        if cached is not None:
            with self._cache_lock:
                self.last_run_stats["cache_hits"] += 1
                if key in self._run_seen:
                    self.last_run_stats["repeat_calls"] += 1
                    cached["_duplicate"] = True
            cached["_cached"] = True
            return cached
        try:
            if name == "lookup_table":
                res = self.engine.lookup_metric(
                    str(args.get("metric") or ""), args.get("period"), source=source,
                )
            elif name == "compute_metric":
                op = str(args.get("op") or "")
                res = self.engine.compute_metric(
                    op,
                    str(args.get("metric") or ""),
                    args.get("period"),
                    args.get("denominator"),
                    source=source,
                )
                if res is not None:
                    res["op"] = op.strip().lower()
            elif name == "compare_metric":
                companies = key_args.get("companies") or None
                res = self.engine.compare_metric(
                    str(args.get("metric") or ""),
                    args.get("period"),
                    op=str(args.get("op") or "value"),
                    denominator=args.get("denominator"),
                    companies=companies,
                )
            elif name == "search_documents":
                query = str(args.get("query") or "").strip() or question
                items = self.engine.retrieve(query, source=source)
                res = {"kind": "context", "items": items, "query": query}
            elif name == "abstain":
                res = {"kind": "abstain", "reason": str(args.get("reason") or "")}
            else:
                logger.warning("未知工具：%s", name)
                res = None
        except Exception as exc:  # 单个工具异常不影响整轮
            logger.warning("工具 %s 执行失败：%s", name, exc)
            res = None
        if res is None:
            return {"kind": "none", "tool": name}
        res.setdefault("tool", name)
        if name in ("lookup_table", "compute_metric"):
            # 记录指标名/分母，供最终回答时核对「问的指标」与「查到的指标」是否一致
            res.setdefault("metric", str(args.get("metric") or ""))
            if args.get("denominator"):
                res.setdefault("denominator", str(args.get("denominator")))
        with self._cache_lock:
            self._run_seen.add(key)
        self._cache_put(key, res)
        return res

    # ---------- 缓存与上下文压缩 ----------
    @staticmethod
    def _cache_key(name: str, args: dict[str, Any], source: str | None) -> str:
        norm = {k: v for k, v in args.items() if k != "company"}
        if isinstance(norm.get("companies"), list):
            norm["companies"] = sorted(str(x) for x in norm["companies"])
        return json.dumps({"tool": name, "args": norm, "source": source}, ensure_ascii=False, sort_keys=True)

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        if self.cache_size <= 0:
            return None
        with self._cache_lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            ts, res = entry
            if self.cache_ttl > 0 and time.time() - ts > self.cache_ttl:
                self._cache.pop(key, None)
                return None
            self._cache.move_to_end(key)
            return copy.deepcopy(res)

    def _cache_put(self, key: str, res: dict[str, Any]) -> None:
        if self.cache_size <= 0 or res.get("kind") not in ("value", "compare", "context", "abstain"):
            return
        with self._cache_lock:
            self._cache[key] = (time.time(), copy.deepcopy(res))
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)

    @staticmethod
    def _summarize_tool_content(content: str) -> str:
        """把较长的旧工具结果压成一行摘要（保留首行关键信息）。"""
        lines = content.splitlines()
        first = lines[0] if lines else ""
        if len(lines) == 1 and len(first) <= _SUMMARY_CHARS:
            return content  # 已经足够短（如数值结果），无需压缩
        return f"{first[:_SUMMARY_CHARS]}…（历史工具结果已压缩，完整结果已保留用于最终答案）"

    def _compress_history(self, history: list[dict[str, Any]], keep_last: int) -> list[dict[str, Any]]:
        """历史工具结果总字符数超过预算时，压缩更早轮次的工具结果（最近 keep_last 条保持完整）。

        只影响本次发给模型的 messages，不修改 state 里的原始历史（最终答案的证据始终完整）。
        """
        if self.history_budget <= 0:
            return history
        tool_msgs = [m for m in history if m.get("role") == "tool"]
        total = sum(len(str(m.get("content") or "")) for m in tool_msgs)
        if total <= self.history_budget:
            return history
        keep_from = max(0, len(tool_msgs) - max(0, keep_last))
        saved = 0
        out: list[dict[str, Any]] = []
        tool_idx = 0
        for m in history:
            if m.get("role") == "tool":
                if tool_idx < keep_from:
                    content = str(m.get("content") or "")
                    short = self._summarize_tool_content(content)
                    if len(short) < len(content):
                        saved += len(content) - len(short)
                        m = {**m, "content": short}
                tool_idx += 1
            out.append(m)
        if saved:
            self.last_run_stats["compressed_chars"] += saved
            logger.debug("多轮上下文压缩：历史工具结果节省 %d 字符", saved)
        return out

    @staticmethod
    def _format_result(call: dict[str, Any], res: dict[str, Any]) -> str:
        """把工具结果序列化为 role=tool 消息内容（给模型看，控制在合理长度内）。"""
        if res.get("_duplicate"):
            return "该调用与本次运行中先前的调用完全相同，结果见上文（无需重复展示）。"
        kind = res.get("kind")
        if kind == "value":
            cits = res.get("citations") or []
            loc = ""
            if cits:
                # 趋势题会引用多个年份单元格，最多列 4 个定位
                loc = "；".join(
                    f"《{c.source}》第{c.page}页 {c.table_name} 第{c.row}行 {c.col}列" for c in cits[:4]
                )
                loc = f"（来源：{loc}）"
            return f"{res.get('text', '')}{loc}"
        if kind == "compare":
            return str(res.get("text") or "")
        if kind == "context":
            items = res.get("items") or []
            if not items:
                return "未检索到相关段落。"
            parts = []
            for i, it in enumerate(items[:_CONTEXT_TOP_N]):
                ch = it.chunk
                loc = f"《{ch.source}》第{ch.page}页" if ch.page else f"《{ch.source}》"
                parts.append(f"[{i + 1}] {loc} {ch.text[:_CONTEXT_SNIPPET]}")
            return "\n".join(parts)
        if kind == "abstain":
            return "已判定资料中没有相关信息，应拒答。"
        if call.get("name") == "search_documents":
            return "未检索到相关段落。"
        return "未在表格中匹配到该指标或期间（可尝试指标全称、指定年份/季度，或改用 search_documents / abstain）。"

    # ---------- 生成与校验 ----------
    def _answer_from_context(self, question: str, items: list, query: str = "") -> Answer:
        if not items:
            return Answer(text=_ABSTAIN_TEXT, mode="abstain")
        # 数值类问题：问的指标在召回片段里根本没出现 → 直接拒答（不靠覆盖率硬答）
        if self.engine._numeric_intent(question) and self.engine._metric_missing(question, items):
            return Answer(text=_ABSTAIN_TEXT, mode="abstain")
        threshold = (
            settings.abstain_min_coverage_numeric
            if self.engine._numeric_intent(question)
            else settings.abstain_min_coverage
        )
        # 覆盖率取「原问题」与「规划器改写后的检索词」两者的较高值：
        # 改写词（如「审计机构 会计师事务所 聘请」）本就来自同一语义，不应因措辞不同被误拒答。
        cov = self.engine.coverage(question, items)
        if query and query != question:
            cov = max(cov, self.engine.coverage(query, items))
        if cov < threshold:
            return Answer(text=_ABSTAIN_TEXT, mode="abstain")
        context = "\n\n".join(f"[{i+1}] {it.chunk.text}" for i, it in enumerate(items))
        text = self.llm.ask(question, context)
        if text:
            if self.engine._looks_like_abstain(text, relaxed=True):
                return Answer(text=text, mode="abstain")
            if self.engine._numbers_grounded(text, context, "", question):
                return Answer(text=text, citations=locate_citations(text, items), mode="agent")
            logger.warning("Agent 生成答案含无法溯源的数字，降级为抽取式：%s", text[:80])
        snippet = self.engine._extractive(question, items)
        return Answer(text=snippet, citations=locate_citations(snippet, items), mode="extractive")

    def _answer_direct(self, question: str, content: str) -> Answer:
        items = self.engine.retrieve(question, source=self.engine.infer_source(question))
        if not content:
            return self.engine.answer(question)
        if self.engine._looks_like_abstain(content, relaxed=True):
            return Answer(text=content, mode="abstain")
        context = "\n\n".join(f"[{i+1}] {it.chunk.text}" for i, it in enumerate(items))
        if self.engine._numbers_grounded(content, context, "", question):
            return Answer(text=content, citations=locate_citations(content, items), mode="agent")
        return self.engine.answer(question)

    # ---------- 结果汇总 ----------
    @staticmethod
    def _dedupe_values(values: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for v in values:
            key = str(v.get("text") or "")
            if key in seen:
                continue
            seen.add(key)
            out.append(v)
        return out

    @staticmethod
    def _merge_items(contexts: list[dict[str, Any]]) -> list:
        seen: set[str] = set()
        out: list = []
        for r in contexts:
            for it in r.get("items") or []:
                cid = str(getattr(it.chunk, "chunk_id", id(it.chunk)))
                if cid in seen:
                    continue
                seen.add(cid)
                out.append(it)
                if len(out) >= _MAX_CONTEXT_ITEMS:
                    return out
        return out

    @staticmethod
    def _value_citations(values: list[dict[str, Any]]) -> list:
        return [c for v in values for c in (v.get("citations") or [])]

    @staticmethod
    def _compare_citations(compares: list[dict[str, Any]]) -> list:
        return [c for v in compares for c in (v.get("citations") or [])]

    @staticmethod
    def _expected_op(question: str) -> str | None:
        """问题的计算意图（与引擎 _try_calculation 的判定顺序一致），用于从多个工具结果里挑主答案。"""
        if any(k in question for k in ("复合增长率", "年复合", "cagr", "CAGR")):
            return "cagr"
        if any(k in question for k in ("趋势", "近三年", "近3年", "近两年", "近2年", "历年", "逐年", "各年")):
            return "trend"
        if any(k in question for k in ("同比", "增长率", "增长", "增长了多少")):
            return "yoy"
        if "占" in question and ("比" in question or "比例" in question):
            return "ratio"
        if any(k in question for k in ("差额", "增加", "减少", "变化")):
            return "delta"
        return None

    def _primary_value(self, question: str, values: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not values:
            return None
        if len(values) == 1:
            return values[0]
        op = self._expected_op(question)
        if op:
            for v in values:
                if v.get("op") == op:
                    return v
            for v in values:
                if v.get("tool") == "compute_metric":
                    return v
        return values[0]

    def _make_answer(self, text: str, question: str, values: list[dict[str, Any]], citations: list) -> Answer:
        primary = self._primary_value(question, values)
        return Answer(
            text=text,
            citations=list(citations),
            mode="agent",
            answer_value=primary.get("value") if primary else None,
            answer_unit=(primary.get("unit", "") if primary else ""),
        )

    # ---------- 状态图 ----------
    @staticmethod
    def _route(state: AgentState) -> str:
        return "act" if state.get("calls") else "respond"

    def build_graph(self):
        """构建 LangGraph StateGraph：plan ⇄ act（多轮），无工具调用时 → respond → END。"""
        from langgraph.graph import END, START, StateGraph

        g = StateGraph(AgentState)
        g.add_node("plan", self._plan)
        g.add_node("act", self._act)
        g.add_node("respond", self._respond)
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", self._route, {"act": "act", "respond": "respond"})
        g.add_edge("act", "plan")
        g.add_edge("respond", END)
        return g.compile()

    def run(self, question: str, conversation: Any = None) -> Answer:
        """执行状态机并返回最终答案；本次运行的统计写入 last_run_stats。

        传入 conversation（finsage.session.Conversation）时，先补全省略/指代型追问，
        回答后把本轮记入会话；补全后的问题写入 conversation.last_resolved。
        """
        if conversation is not None:
            resolved = conversation.resolve(question, self.engine)
            conversation.last_resolved = resolved
            ans = self.run(resolved)
            conversation.record(question, resolved, ans, self.engine)
            return ans
        self.last_run_stats = self._new_stats()
        with self._cache_lock:
            self._run_seen = set()
        if self.use_graph:
            try:
                if self._compiled is None:
                    self._compiled = self.build_graph()
                out = self._compiled.invoke({"question": question})
                return out["answer"]
            except ImportError:  # pragma: no cover - langgraph 缺失时退化
                self.use_graph = False
                self._compiled = None
        return self._run_sequential(question)

    def _run_sequential(self, question: str) -> Answer:
        state: AgentState = {
            "question": question,
            "messages": [],
            "calls": [],
            "evidence": [],
            "round": 0,
            "final_text": "",
        }
        while True:
            state.update(self._plan(state))  # type: ignore[arg-type]
            if not state.get("calls"):
                break
            state.update(self._act(state))  # type: ignore[arg-type]
        state.update(self._respond(state))  # type: ignore[arg-type]
        return state["answer"]
