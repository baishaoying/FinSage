"""Agentic RAG：LLM 规划（function calling）→ 工具执行 → 生成 → 校验 的状态机。

状态图（LangGraph StateGraph；未安装 langgraph 时自动退化为顺序执行）：

    START ─► plan ─(条件边)─► act_lookup / act_compute / act_search / act_abstain ─► respond ─► END

工具（均为确定性实现，见 FinSageEngine）：
- lookup_table(metric, period)      查表：某指标某期间的精确单元格值 + 单元格级引用
- compute_metric(op, metric, ...)   计算：同比(yoy) / 占比(ratio) / 差额(delta)
- search_documents(query)           全文检索：供事实类问题生成答案（LLM 生成 + grounding 校验）
- abstain                           资料不足时拒答

任何工具未命中、LLM 失败或 grounding 不通过都会回退到引擎现有管线（确定性计算 + 覆盖率拒答 + 抽取式）。
"""
from __future__ import annotations

import logging
from typing import Any, TypedDict

from .citation import locate_citations
from .config import settings
from .graph.engine import FinSageEngine
from .llm import ABSTAIN_PHRASE, LLMClient
from .models import Answer

logger = logging.getLogger(__name__)

_ABSTAIN_TEXT = "资料中未找到相关信息，无法回答该问题。"
_ABSTAIN_HINTS = (ABSTAIN_PHRASE, "未找到相关", "未披露", "未提及", "没有披露", "无法回答", "无法确定", "资料不足", "没有找到")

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
                },
                "required": ["metric"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_metric",
            "description": "对财报指标做确定性计算：yoy=同比增长率，ratio=占比(需 denominator)，delta=与上期的差额",
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["yoy", "ratio", "delta"], "description": "计算类型"},
                    "metric": {"type": "string", "description": "指标名，如 营业收入、归母净利润"},
                    "period": {"type": "string", "description": "期间，如 2025年；留空取最新期"},
                    "denominator": {"type": "string", "description": "ratio 时的分母指标，如 营业收入"},
                },
                "required": ["op", "metric"],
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
                "properties": {"query": {"type": "string", "description": "检索关键词或改写后的问题"}},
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

PLANNER_PROMPT = """你是中文财报问答系统的规划器。根据用户问题，从给定工具中选择最合适的一个调用：
- 问某个指标的具体数值（多少 / 是多少）→ lookup_table
- 问同比增长率 / 增速 / 增长率 → compute_metric(op=yoy)
- 问 A 占 B 的比例 / 占比 → compute_metric(op=ratio, denominator=B)
- 问增加/减少/变化了多少（金额差额）→ compute_metric(op=delta)
- 如果问题里的指标带限定词（如 海外、境内、某子公司、某产品），而该限定指标不是报表里的标准行，不要用标准指标顶替（例如把「海外营业收入占比」写成 营业收入/营业收入），应改用 search_documents 或 abstain
- 问文字类 / 事实类问题（是什么、是谁、哪些、何时、多少个）→ search_documents
- 资料里明显没有披露的信息（如未披露的指标、未发生的会议）→ abstain
只输出工具调用，不要直接回答问题。"""


class AgentState(TypedDict, total=False):
    question: str
    plan: dict[str, Any]
    tool_result: dict[str, Any]
    answer: Answer


def _langgraph_available() -> bool:
    try:
        import langgraph.graph  # noqa: F401
        return True
    except Exception:  # pragma: no cover - 取决于本地依赖
        return False


class FinSageAgent:
    """LLM 工具调用 Agent：plan → act → respond 的 LangGraph 状态机。"""

    def __init__(self, engine: FinSageEngine, llm: LLMClient | None = None, use_graph: bool | None = None):
        self.engine = engine
        self.llm = llm if llm is not None else engine.llm
        if self.llm is None or not self.llm.enabled:
            raise ValueError("FinSageAgent 需要 LLM：请配置 LLM_API_KEY / LLM_BASE_URL 或传入已启用的 LLMClient")
        self.use_graph = _langgraph_available() if use_graph is None else bool(use_graph)
        self._compiled = None

    # ---------- 状态机节点 ----------
    def _plan(self, state: AgentState) -> dict[str, Any]:
        question = state["question"]
        messages = [
            {"role": "system", "content": PLANNER_PROMPT},
            {"role": "user", "content": question},
        ]
        msg = self.llm.chat_message(messages, tools=TOOLS, tool_choice="auto")
        if msg is None:
            return {"plan": {"tool": "fallback"}, "tool_result": {"kind": "none"}}
        calls = msg.get("tool_calls") or []
        if calls:
            call = calls[0]
            return {"plan": {"tool": call["name"], "args": call.get("arguments") or {}}}
        content = (msg.get("content") or "").strip()
        if content and any(k in content for k in _ABSTAIN_HINTS):
            return {"plan": {"tool": "abstain", "args": {"reason": content[:60]}}}
        return {"plan": {"tool": "direct", "args": {"content": content}}, "tool_result": {"kind": "direct", "content": content}}

    def _act_lookup(self, state: AgentState) -> dict[str, Any]:
        args = (state.get("plan") or {}).get("args") or {}
        res = self.engine.lookup_metric(str(args.get("metric") or ""), args.get("period"))
        return {"tool_result": res or {"kind": "none"}}

    def _act_compute(self, state: AgentState) -> dict[str, Any]:
        args = (state.get("plan") or {}).get("args") or {}
        res = self.engine.compute_metric(
            str(args.get("op") or ""),
            str(args.get("metric") or ""),
            args.get("period"),
            args.get("denominator"),
        )
        return {"tool_result": res or {"kind": "none"}}

    def _act_search(self, state: AgentState) -> dict[str, Any]:
        args = (state.get("plan") or {}).get("args") or {}
        query = str(args.get("query") or "").strip() or state["question"]
        items = self.engine.retrieve(query)
        return {"tool_result": {"kind": "context", "items": items, "query": query}}

    def _act_abstain(self, state: AgentState) -> dict[str, Any]:
        return {"tool_result": {"kind": "abstain"}}

    def _respond(self, state: AgentState) -> dict[str, Any]:
        question = state["question"]
        tr = state.get("tool_result") or {}
        kind = tr.get("kind", "none")
        if kind == "abstain":
            return {"answer": Answer(text=_ABSTAIN_TEXT, mode="abstain")}
        if kind == "value":
            return {"answer": Answer(
                text=tr["text"],
                citations=list(tr.get("citations") or []),
                calculations=list(tr.get("expressions") or []),
                mode="agent",
                answer_value=tr.get("value"),
                answer_unit=tr.get("unit", ""),
            )}
        if kind == "context":
            return {"answer": self._answer_from_context(question, tr.get("items") or [], tr.get("query") or "")}
        if kind == "direct":
            return {"answer": self._answer_direct(question, tr.get("content") or "")}
        # 工具未命中 / LLM 失败：回退到引擎现有管线
        return {"answer": self.engine.answer(question)}

    # ---------- 生成与校验 ----------
    def _answer_from_context(self, question: str, items: list, query: str = "") -> Answer:
        if not items:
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
            if self.engine._looks_like_abstain(text):
                return Answer(text=text, mode="abstain")
            if self.engine._numbers_grounded(text, context, "", question):
                return Answer(text=text, citations=locate_citations(text, items), mode="agent")
            logger.warning("Agent 生成答案含无法溯源的数字，降级为抽取式：%s", text[:80])
        snippet = self.engine._extractive(question, items)
        return Answer(text=snippet, citations=locate_citations(snippet, items), mode="extractive")

    def _answer_direct(self, question: str, content: str) -> Answer:
        items = self.engine.retrieve(question)
        if not content:
            return self.engine.answer(question)
        if self.engine._looks_like_abstain(content):
            return Answer(text=content, mode="abstain")
        context = "\n\n".join(f"[{i+1}] {it.chunk.text}" for i, it in enumerate(items))
        if self.engine._numbers_grounded(content, context, "", question):
            return Answer(text=content, citations=locate_citations(content, items), mode="agent")
        return self.engine.answer(question)

    # ---------- 状态图 ----------
    @staticmethod
    def _route(state: AgentState) -> str:
        tool = (state.get("plan") or {}).get("tool", "fallback")
        return {
            "lookup_table": "act_lookup",
            "compute_metric": "act_compute",
            "search_documents": "act_search",
            "abstain": "act_abstain",
        }.get(tool, "respond")

    def build_graph(self):
        """构建 LangGraph StateGraph：plan → 条件边 → act_* → respond → END。"""
        from langgraph.graph import END, START, StateGraph

        g = StateGraph(AgentState)
        g.add_node("plan", self._plan)
        g.add_node("act_lookup", self._act_lookup)
        g.add_node("act_compute", self._act_compute)
        g.add_node("act_search", self._act_search)
        g.add_node("act_abstain", self._act_abstain)
        g.add_node("respond", self._respond)
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", self._route, {
            "act_lookup": "act_lookup",
            "act_compute": "act_compute",
            "act_search": "act_search",
            "act_abstain": "act_abstain",
            "respond": "respond",
        })
        for name in ("act_lookup", "act_compute", "act_search", "act_abstain"):
            g.add_edge(name, "respond")
        g.add_edge("respond", END)
        return g.compile()

    def run(self, question: str) -> Answer:
        """执行状态机并返回最终答案。"""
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
        state: AgentState = {"question": question}
        state.update(self._plan(state))  # type: ignore[arg-type]
        tool = (state.get("plan") or {}).get("tool")
        if tool == "lookup_table":
            state.update(self._act_lookup(state))  # type: ignore[arg-type]
        elif tool == "compute_metric":
            state.update(self._act_compute(state))  # type: ignore[arg-type]
        elif tool == "search_documents":
            state.update(self._act_search(state))  # type: ignore[arg-type]
        elif tool == "abstain":
            state.update(self._act_abstain(state))  # type: ignore[arg-type]
        state.update(self._respond(state))  # type: ignore[arg-type]
        return state["answer"]
