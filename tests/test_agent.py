"""Agentic RAG 测试：mock OpenAI 兼容服务端返回工具调用，验证单轮/多轮/并行工具、回退与用量统计。"""
from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finsage.agent import FinSageAgent  # noqa: E402
from finsage.config import LLMConfig  # noqa: E402
from finsage.graph import FinSageEngine  # noqa: E402


def _ok(content: str) -> tuple[int, dict]:
    return 200, {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": "mock-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _tool_calls(calls: list[tuple[str, dict]]) -> tuple[int, dict]:
    return 200, {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": "mock-model",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                    }
                    for i, (name, args) in enumerate(calls)
                ],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _tool_call(name: str, args: dict) -> tuple[int, dict]:
    return _tool_calls([(name, args)])


def _has_tool_result(body: dict) -> bool:
    return any(m.get("role") == "tool" for m in body.get("messages", []))


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        self.server.requests.append(body)  # type: ignore[attr-defined]
        status, payload = self.server.responder(body)  # type: ignore[attr-defined]
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def _responder(tool: str | None, args: dict | None = None, content: str = ""):
    """模拟真实模型：首轮（尚无工具结果）返回工具调用；看到工具结果后返回 content（默认空 → 确定性汇总）。"""
    def respond(body):
        if "tools" not in body:
            return _ok(content)
        if _has_tool_result(body):
            return _ok(content)
        if tool is None:
            return _ok(content or "资料中未找到相关信息")
        return _tool_call(tool, args or {})
    return respond


class TestAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.server.requests = []
        cls.server.responder = lambda body: _ok("")
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base_url = f"http://127.0.0.1:{cls.port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.server.requests.clear()

    def _agent(self, responder, use_graph: bool = True, **kwargs) -> FinSageAgent:
        self.server.responder = responder
        engine = FinSageEngine(llm=LLMConfig(api_key="test-key", base_url=self.base_url, model="mock-model"))
        engine.ingest_file("sample_data/demo_report.md")
        return FinSageAgent(engine, use_graph=use_graph, **kwargs)

    # ---------- 单轮工具 ----------
    def test_lookup_tool(self):
        agent = self._agent(_responder("lookup_table", {"metric": "营业收入", "period": "2025年"}))
        ans = agent.run("2025年营业收入是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertAlmostEqual(ans.answer_value, 1_250_000_000.0)
        self.assertEqual(ans.answer_unit, "元")
        self.assertEqual((ans.citations[0].row, ans.citations[0].col), (1, "2025年"))
        self.assertEqual(agent.llm.usage["calls"], 2)  # 规划 + 看到结果后的收尾
        self.assertGreater(agent.llm.usage["total_tokens"], 0)

    def test_compute_tool(self):
        agent = self._agent(_responder("compute_metric", {"op": "yoy", "metric": "营业收入", "period": "2025年"}))
        ans = agent.run("2025年营业收入同比增长率是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertAlmostEqual(ans.answer_value, 0.25, places=4)
        self.assertEqual(ans.answer_unit, "%")
        self.assertEqual(len(ans.citations), 2)
        self.assertIn("25.00%", ans.text)

    def test_ratio_tool(self):
        agent = self._agent(_responder("compute_metric", {
            "op": "ratio", "metric": "研发费用", "period": "2025年", "denominator": "营业收入",
        }))
        ans = agent.run("2025年研发费用占营业收入的比例是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertAlmostEqual(ans.answer_value, 0.15, places=4)

    def test_search_tool_then_generate(self):
        agent = self._agent(_responder("search_documents", {"query": "实际控制人"},
                                       content="公司实际控制人为示例集团 [来源1]。"))
        ans = agent.run("公司的实际控制人是谁？")
        self.assertEqual(ans.mode, "agent")
        self.assertIn("示例集团", ans.text)
        self.assertTrue(ans.citations)
        self.assertEqual(agent.llm.usage["calls"], 2)  # plan + 看检索结果后生成

    def test_abstain_tool(self):
        agent = self._agent(_responder("abstain", {"reason": "摘要未披露员工人数"}))
        ans = agent.run("公司2025年的员工总数是多少人？")
        self.assertEqual(ans.mode, "abstain")
        self.assertTrue(ans.abstained)

    def test_tool_miss_falls_back_to_engine(self):
        agent = self._agent(_responder("lookup_table", {"metric": "员工总数", "period": "2025年"}))
        ans = agent.run("公司2025年的员工总数是多少人？")
        # lookup 未命中 → 回退引擎管线 → 覆盖率不足拒答
        self.assertEqual(ans.mode, "abstain")

    def test_planner_direct_content(self):
        agent = self._agent(_responder(None, content="公司主营业务为智能终端设备的研发、生产与销售。[来源1]"))
        ans = agent.run("公司的主营业务是什么？")
        self.assertEqual(ans.mode, "agent")
        self.assertIn("智能终端设备的研发、生产与销售", ans.text)
        self.assertTrue(ans.citations)

    # ---------- 并行工具调用 ----------
    def test_parallel_tool_calls(self):
        calls = [
            ("lookup_table", {"metric": "营业收入", "period": "2025年"}),
            ("lookup_table", {"metric": "归母净利润", "period": "2025年"}),
        ]

        def respond(body):
            if "tools" not in body or _has_tool_result(body):
                return _ok("")
            return _tool_calls(calls)

        agent = self._agent(respond)
        ans = agent.run("2025年营业收入和归母净利润分别是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertIn("1,250,000,000", ans.text)
        self.assertIn("180,000,000", ans.text)
        self.assertGreaterEqual(len(ans.citations), 2)
        self.assertEqual(agent.llm.usage["calls"], 2)
        # 同轮两个工具调用只产生 1 条 assistant(tool_calls) + 2 条 tool 消息，且顺序与调用一致
        second = self.server.requests[1]
        roles = [m["role"] for m in second["messages"]]
        self.assertEqual(roles.count("assistant"), 1)
        self.assertEqual(roles.count("tool"), 2)
        tool_msgs = [m for m in second["messages"] if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["call_0", "call_1"])
        self.assertIn("营业收入", tool_msgs[0]["content"])
        self.assertIn("净利润", tool_msgs[1]["content"])

    def test_model_abstain_text_overrides_tool_value(self):
        # 模型查到营业收入后仍判断「海外收入未披露」→ 必须拒答，不能拿营业收入顶替
        def respond(body):
            if "tools" not in body:
                return _ok("")
            if _has_tool_result(body):
                return _ok("资料中未找到相关信息，无法回答该问题。\n\n（说明：年报中未披露海外收入数据，仅有营业收入总额 1,250,000,000 元。）")
            return _tool_call("lookup_table", {"metric": "营业收入", "period": "2025年"})

        agent = self._agent(respond)
        ans = agent.run("2025年公司海外收入占比是多少？")
        self.assertEqual(ans.mode, "abstain")
        self.assertTrue(ans.abstained)
        self.assertIsNone(ans.answer_value)

    def test_parallel_disabled_keeps_same_answer(self):
        calls = [
            ("lookup_table", {"metric": "营业收入", "period": "2025年"}),
            ("compute_metric", {"op": "yoy", "metric": "营业收入", "period": "2025年"}),
        ]

        def respond(body):
            if "tools" not in body or _has_tool_result(body):
                return _ok("")
            return _tool_calls(calls)

        p = self._agent(respond, parallel=True).run("2025年营业收入同比增长率是多少？")
        self.server.requests.clear()
        s = self._agent(respond, parallel=False).run("2025年营业收入同比增长率是多少？")
        self.assertEqual(p.mode, s.mode)
        self.assertAlmostEqual(p.answer_value, s.answer_value)
        self.assertAlmostEqual(p.answer_value, 0.25, places=4)  # 多结果时按问题意图选 yoy 作为主答案

    # ---------- 多轮规划 ----------
    def test_multi_round_tools(self):
        def respond(body):
            if "tools" not in body:
                return _ok("")
            n_tool = sum(1 for m in body.get("messages", []) if m.get("role") == "tool")
            if n_tool == 0:
                return _tool_call("lookup_table", {"metric": "营业收入", "period": "2025年"})
            if n_tool == 1:
                return _tool_call("compute_metric", {"op": "yoy", "metric": "营业收入", "period": "2025年"})
            return _ok("2025年营业收入为 1,250,000,000 元，同比增长率为 25.00% [来源1]。")

        agent = self._agent(respond)
        ans = agent.run("2025年营业收入是多少，同比增长率是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertAlmostEqual(ans.answer_value, 0.25, places=4)  # 主答案按计算意图取 yoy
        self.assertIn("25.00%", ans.text)
        self.assertEqual(agent.llm.usage["calls"], 3)  # 第 1 轮规划 + 第 2 轮规划 + 总结
        # 第 2 次请求应带上第 1 轮的工具结果，且 assistant(tool_calls) 在 tool 消息之前
        second = self.server.requests[1]
        roles = [m["role"] for m in second["messages"]]
        self.assertIn("assistant", roles)
        self.assertEqual(second["messages"][-1]["role"], "tool")
        self.assertEqual(second["messages"][-1]["tool_call_id"], "call_0")

    def test_max_rounds_caps_tool_loop(self):
        def respond(body):
            if "tools" not in body:
                return _ok("")
            return _tool_call("lookup_table", {"metric": "营业收入", "period": "2025年"})

        agent = self._agent(respond, max_rounds=2)
        ans = agent.run("2025年营业收入是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertAlmostEqual(ans.answer_value, 1_250_000_000.0)
        self.assertEqual(agent.llm.usage["calls"], 3)  # 2 轮工具 + 1 次无工具总结（不传 tools）
        self.assertNotIn("tools", self.server.requests[-1])

    # ---------- 图 / 顺序一致性 ----------
    def test_graph_and_sequential_paths_agree(self):
        responder = _responder("lookup_table", {"metric": "营业收入", "period": "2025年"})
        g = self._agent(responder, use_graph=True).run("2025年营业收入是多少？")
        self.server.requests.clear()
        s = self._agent(responder, use_graph=False).run("2025年营业收入是多少？")
        self.assertEqual(g.mode, s.mode)
        self.assertAlmostEqual(g.answer_value, s.answer_value)

    def test_multi_round_graph_and_sequential_agree(self):
        def respond(body):
            if "tools" not in body:
                return _ok("")
            n_tool = sum(1 for m in body.get("messages", []) if m.get("role") == "tool")
            if n_tool == 0:
                return _tool_call("lookup_table", {"metric": "营业收入", "period": "2025年"})
            return _tool_call("compute_metric", {"op": "yoy", "metric": "营业收入", "period": "2025年"})

        g = self._agent(respond, use_graph=True).run("2025年营业收入同比增长率是多少？")
        self.server.requests.clear()
        s = self._agent(respond, use_graph=False).run("2025年营业收入同比增长率是多少？")
        self.assertEqual(g.mode, s.mode)
        self.assertAlmostEqual(g.answer_value, s.answer_value)
        self.assertAlmostEqual(g.answer_value, 0.25, places=4)

    def test_requires_llm(self):
        engine = FinSageEngine(llm=LLMConfig(api_key="", base_url=self.base_url, model="mock"), use_llm=False)
        with self.assertRaises(ValueError):
            FinSageAgent(engine)

    def test_planner_request_carries_tool_schemas(self):
        agent = self._agent(_responder("lookup_table", {"metric": "营业收入", "period": "2025年"}))
        agent.run("2025年营业收入是多少？")
        body = self.server.requests[0]
        names = sorted(t["function"]["name"] for t in body["tools"])
        self.assertEqual(names, ["abstain", "compute_metric", "lookup_table", "search_documents"])
        self.assertEqual(body["tool_choice"], "auto")

    # ---------- 失败模式回归 ----------
    def test_search_coverage_uses_planner_query(self):
        # 原问题措辞（审计机构）在语料里没有，但规划器改写后的检索词命中 → 不应误拒答
        agent = self._agent(_responder(
            "search_documents", {"query": "主营业务 智能终端设备"},
            content="公司主营业务为智能终端设备的研发、生产与销售 [来源1]。",
        ))
        ans = agent.run("公司聘请的审计机构是哪家？")
        self.assertEqual(ans.mode, "agent")
        self.assertIn("智能终端设备", ans.text)
        self.assertTrue(ans.citations)

    def test_ratio_same_row_rejected(self):
        engine = FinSageEngine(llm=LLMConfig(api_key="", base_url=self.base_url, model="mock"), use_llm=False)
        engine.ingest_file("sample_data/demo_report.md")
        self.assertIsNone(engine.compute_metric("ratio", "营业收入", "2025年", "营业收入"))
        self.assertIsNone(engine.compute_metric("ratio", "营收", "2025年", "营业收入"))  # 同义词归一到同一行
        # 规划器把「海外营业收入占比」退化成 营业收入/营业收入 → 工具未命中 → 回退引擎 → 覆盖率不足拒答
        agent = self._agent(_responder("compute_metric", {
            "op": "ratio", "metric": "营业收入", "period": "2025年", "denominator": "营业收入",
        }))
        ans = agent.run("2025年公司海外市场的营业收入占比是多少？")
        self.assertEqual(ans.mode, "abstain")
        self.assertNotIn("100.00%", ans.text)

    def test_exact_label_preferred_over_lcs_across_tables(self):
        # 两张表分别列「…净资产」「…净利润」：模糊匹配不能让同前缀的净资产抢走净利润
        import tempfile
        md = (
            "# 测试公司 2025 年年度报告摘要\n\n"
            "## 一、资产负债情况\n\n"
            "| 项目 | 2025年末 | 2024年末 |\n| --- | --- | --- |\n"
            "| 归属于上市公司股东的净资产 | 200 | 160 |\n\n"
            "## 二、主要财务数据\n\n"
            "| 项目 | 2025年 | 2024年 |\n| --- | --- | --- |\n"
            "| 归属于上市公司股东的净利润 | 40 | 30 |\n"
        )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "report.md"
            p.write_text(md, encoding="utf-8")
            engine = FinSageEngine(use_llm=False)
            engine.ingest_file(str(p))
        hit = engine.lookup_metric("归属于上市公司股东的净利润", "2025年")
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit["value"], 40.0)
        yoy = engine.compute_metric("yoy", "归属于上市公司股东的净利润", "2025年")
        self.assertIsNotNone(yoy)
        self.assertAlmostEqual(yoy["value"], 0.3333, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
