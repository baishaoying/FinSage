"""LLM 接入测试：用本地 mock 的 OpenAI 兼容服务端验证变量、生成、拒答、grounding 与降级。"""
from __future__ import annotations

import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finsage.config import LLMConfig, Settings  # noqa: E402
from finsage.graph import FinSageEngine  # noqa: E402
from finsage.llm import LLMClient  # noqa: E402


class _MockHandler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        body = json.loads(raw.decode("utf-8"))
        self.server.requests.append({  # type: ignore[attr-defined]
            "path": self.path,
            "auth": self.headers.get("Authorization"),
            "body": body,
        })
        status, payload = self.server.responder(body)  # type: ignore[attr-defined]
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # 静默
        pass


def _ok(content: str) -> tuple[int, dict]:
    return 200, {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": "mock-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


class TestLLMConfigVariables(unittest.TestCase):
    def test_env_variables_and_legacy_fallback(self):
        with patch.dict(os.environ, {"LLM_API_KEY": "k1", "LLM_BASE_URL": "http://example/v1", "LLM_MODEL": "m1"}, clear=False):
            for legacy in ("OPENAI_API_KEY", "OPENAI_API_BASE"):
                os.environ.pop(legacy, None)
            s = Settings()
            self.assertEqual(s.llm_api_key, "k1")
            self.assertEqual(s.llm_base_url, "http://example/v1")
            self.assertEqual(s.llm_model, "m1")
            self.assertTrue(s.llm_enabled)
            # 兼容旧字段名
            self.assertEqual(s.openai_api_key, "k1")
            self.assertEqual(s.openai_api_base, "http://example/v1")

        with patch.dict(os.environ, {"OPENAI_API_KEY": "k2", "OPENAI_API_BASE": "http://legacy/v1"}, clear=False):
            os.environ.pop("LLM_API_KEY", None)
            os.environ.pop("LLM_BASE_URL", None)
            s = Settings()
            self.assertEqual(s.llm_api_key, "k2")
            self.assertEqual(s.llm_base_url, "http://legacy/v1")

    def test_explicit_config_overrides_settings(self):
        cfg = LLMConfig(api_key="ak", base_url="http://127.0.0.1:1/v1", model="mm", temperature=0.2, timeout=5)
        r = cfg.resolved()
        self.assertEqual((r.api_key, r.base_url, r.model, r.temperature, r.timeout), ("ak", "http://127.0.0.1:1/v1", "mm", 0.2, 5))
        self.assertTrue(cfg.enabled)
        self.assertFalse(LLMConfig(api_key="", base_url="http://x", model="m").enabled)

    def test_client_disabled_without_key(self):
        client = LLMClient(LLMConfig(api_key="", base_url="http://127.0.0.1:1/v1", model="m"))
        self.assertFalse(client.enabled)
        self.assertIsNone(client.ask("q", "ctx"))


class TestLLMEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        cls.server.requests = []
        cls.server.responder = lambda body: _ok("")
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.server.requests.clear()

    def _engine(self, content: str, status: int = 200, error: bool = False) -> FinSageEngine:
        if error:
            self.server.responder = lambda body: (status, {"error": {"message": "mock failure", "type": "server_error"}})
        else:
            self.server.responder = lambda body: _ok(content)
        engine = FinSageEngine(llm=LLMConfig(api_key="test-key", base_url=self.base_url, model="mock-model"))
        engine.ingest_file("sample_data/demo_report.md")
        return engine

    def test_llm_calc_answer_keeps_deterministic_value_and_citation(self):
        engine = self._engine("2025年营业收入同比增长率为 25.00% [来源1]。")
        ans = engine.answer("2025年营业收入同比增长率是多少？")
        self.assertEqual(ans.mode, "llm")
        self.assertIn("25.00%", ans.text)
        self.assertAlmostEqual(ans.answer_value, 0.25, places=4)
        self.assertEqual(ans.answer_unit, "%")
        self.assertEqual(len(ans.citations), 2)
        self.assertEqual((ans.citations[0].row, ans.citations[0].col), (1, "2024年"))
        # 请求确实发到了 mock 服务端，且带了变量里的 key / model / 确定性计算结果
        req = self.server.requests[-1]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["auth"], "Bearer test-key")
        self.assertEqual(req["body"]["model"], "mock-model")
        user_msg = req["body"]["messages"][1]["content"]
        self.assertIn("【确定性计算结果】", user_msg)
        self.assertIn("25.00%", user_msg)

    def test_llm_factual_answer(self):
        engine = self._engine("公司实际控制人为示例集团 [来源1]。")
        ans = engine.answer("公司的实际控制人是谁？")
        self.assertEqual(ans.mode, "llm")
        self.assertIn("示例集团", ans.text)
        self.assertTrue(ans.citations)

    def test_llm_abstain_detected(self):
        engine = self._engine("资料中未找到相关信息")
        ans = engine.answer("公司2025年的员工总数是多少人？")
        self.assertEqual(ans.mode, "abstain")
        self.assertTrue(ans.abstained)

    def test_llm_ungrounded_number_falls_back(self):
        engine = self._engine("2025年营业收入为 888,888,888 元 [来源1]。")
        ans = engine.answer("2025年营业收入是多少？")
        self.assertEqual(ans.mode, "extractive")
        self.assertIn("1,250,000,000", ans.text)
        self.assertAlmostEqual(ans.answer_value, 1_250_000_000.0)

    def test_llm_server_error_falls_back(self):
        engine = self._engine("", status=500, error=True)
        ans = engine.answer("2025年营业收入同比增长率是多少？")
        self.assertEqual(ans.mode, "extractive")
        self.assertAlmostEqual(ans.answer_value, 0.25, places=4)
        self.assertIn("25.00%", ans.text)

    def test_llm_can_be_disabled_explicitly(self):
        self.server.responder = lambda body: _ok("不应被调用")
        engine = FinSageEngine(llm=LLMConfig(api_key="test-key", base_url=self.base_url, model="mock-model"), use_llm=False)
        engine.ingest_file("sample_data/demo_report.md")
        ans = engine.answer("2025年营业收入同比增长率是多少？")
        self.assertEqual(ans.mode, "extractive")
        self.assertEqual(self.server.requests, [])

    def test_grounding_allows_unit_conversion(self):
        ok = FinSageEngine._numbers_grounded("营业收入约 125 亿元 [来源1]", "营业收入 12,500,000,000 元", "", "2025年营业收入是多少？")
        self.assertTrue(ok)
        bad = FinSageEngine._numbers_grounded("营业收入约 999 亿元 [来源1]", "营业收入 12,500,000,000 元", "", "2025年营业收入是多少？")
        self.assertFalse(bad)

    def test_grounding_accepts_parenthesized_subtraction(self):
        # 真实模型常见写法：(1,250,000,000 − 1,000,000,000) / |1,000,000,000| = 25.00%
        text = "同比增长率为 25.00%，算式：(1,250,000,000 − 1,000,000,000) / |1,000,000,000| = 25.00%。[来源1]"
        context = "营业收入 1,250,000,000 元；上年 1,000,000,000 元"
        self.assertTrue(FinSageEngine._numbers_grounded(text, context, "同比增长率为 25.00%", "2025年营业收入同比增长率是多少？"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
