"""Agentic RAG 测试：mock OpenAI 兼容服务端返回工具调用，验证各工具路径、回退与用量统计。"""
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


def _tool_call(name: str, args: dict) -> tuple[int, dict]:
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
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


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
    """带 tools 的请求返回工具调用；不带 tools 的生成请求返回 content。"""
    def respond(body):
        if "tools" in body:
            if tool is None:
                return _ok(content or "资料中未找到相关信息")
            return _tool_call(tool, args or {})
        return _ok(content)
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

    def _agent(self, responder, use_graph: bool = True) -> FinSageAgent:
        self.server.responder = responder
        engine = FinSageEngine(llm=LLMConfig(api_key="test-key", base_url=self.base_url, model="mock-model"))
        engine.ingest_file("sample_data/demo_report.md")
        return FinSageAgent(engine, use_graph=use_graph)

    def test_lookup_tool(self):
        agent = self._agent(_responder("lookup_table", {"metric": "营业收入", "period": "2025年"}))
        ans = agent.run("2025年营业收入是多少？")
        self.assertEqual(ans.mode, "agent")
        self.assertAlmostEqual(ans.answer_value, 1_250_000_000.0)
        self.assertEqual(ans.answer_unit, "元")
        self.assertEqual((ans.citations[0].row, ans.citations[0].col), (1, "2025年"))
        self.assertEqual(agent.llm.usage["calls"], 1)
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
        self.assertEqual(agent.llm.usage["calls"], 2)  # plan + generate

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

    def test_graph_and_sequential_paths_agree(self):
        responder = _responder("lookup_table", {"metric": "营业收入", "period": "2025年"})
        g = self._agent(responder, use_graph=True).run("2025年营业收入是多少？")
        s = self._agent(responder, use_graph=False).run("2025年营业收入是多少？")
        self.assertEqual(g.mode, s.mode)
        self.assertAlmostEqual(g.answer_value, s.answer_value)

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
