"""流式输出测试：mock OpenAI 兼容服务端（SSE 分块）、LLMClient.chat_stream、engine.answer_stream、FastAPI SSE。"""
from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finsage.config import LLMConfig  # noqa: E402
from finsage.graph import FinSageEngine  # noqa: E402
from finsage.llm import LLMClient  # noqa: E402


def _chunk(content: str | None = None, finish: str | None = None, usage: dict | None = None) -> dict:
    obj: dict = {"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": 0, "model": "mock-model"}
    if usage is not None:
        obj["choices"] = []
        obj["usage"] = usage
    else:
        delta = {"role": "assistant"} if content is not None and finish is None else {}
        if content is not None:
            delta["content"] = content
        obj["choices"] = [{"index": 0, "delta": delta, "finish_reason": finish}]
    return obj


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        self.server.requests.append(body)  # type: ignore[attr-defined]
        if body.get("stream"):
            chunks = self.server.stream_chunks  # type: ignore[attr-defined]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for ch in chunks:
                self.wfile.write(f"data: {json.dumps(ch, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        status, payload = self.server.responder(body)  # type: ignore[attr-defined]
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class TestStreaming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.server.requests = []
        cls.server.responder = lambda body: (200, {})
        cls.server.stream_chunks = []
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base_url = f"http://127.0.0.1:{cls.port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.server.requests.clear()

    def _stream_client(self, chunks: list[dict]) -> LLMClient:
        self.server.stream_chunks = chunks
        return LLMClient(LLMConfig(api_key="test-key", base_url=self.base_url, model="mock-model"))

    def _llm_engine(self, chunks: list[dict]) -> FinSageEngine:
        self.server.stream_chunks = chunks
        engine = FinSageEngine(llm=LLMConfig(api_key="test-key", base_url=self.base_url, model="mock-model"))
        engine.ingest_file("sample_data/demo_report.md")
        return engine

    # ---------- LLMClient ----------
    def test_chat_stream_concatenates_and_counts_usage(self):
        client = self._stream_client([
            _chunk("2025年"), _chunk("营业收入为"), _chunk(" 1,250,000,000 元"),
            _chunk(finish="stop"), _chunk(usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}),
        ])
        out = "".join(client.chat_stream([{"role": "user", "content": "q"}]))
        self.assertEqual(out, "2025年营业收入为 1,250,000,000 元")
        self.assertEqual(client.usage["calls"], 1)
        self.assertEqual(client.usage["total_tokens"], 15)
        self.assertEqual(client.usage["failures"], 0)
        self.assertTrue(self.server.requests[0]["stream"])

    def test_ask_stream_disabled_returns_empty(self):
        client = LLMClient(LLMConfig(api_key="", base_url=self.base_url, model="mock-model"))
        self.assertEqual(list(client.ask_stream("q", "ctx")), [])

    # ---------- engine.answer_stream ----------
    def test_answer_stream_llm_tokens(self):
        engine = self._llm_engine([_chunk("2025年营业收入为 1,250,000,000 元"), _chunk(finish="stop")])
        events = list(engine.answer_stream("2025年营业收入是多少？"))
        types = [e["type"] for e in events]
        self.assertIn("status", types)
        self.assertIn("token", types)
        text = "".join(e["text"] for e in events if e["type"] == "token")
        done = events[-1]
        self.assertEqual(done["type"], "done")
        self.assertEqual(done["mode"], "llm")
        self.assertEqual(done["text"], text)
        self.assertAlmostEqual(done["answer_value"], 1_250_000_000.0)
        self.assertEqual(done["answer_unit"], "元")
        self.assertTrue(done["citations"])
        self.assertEqual([e["type"] for e in events if e["type"] == "citations"][0], "citations")

    def test_answer_stream_grounding_failure_emits_replace(self):
        engine = self._llm_engine([_chunk("2025年营业收入为 9,876,543,210 元"), _chunk(finish="stop")])
        events = list(engine.answer_stream("2025年营业收入是多少？"))
        replace = [e for e in events if e["type"] == "replace"]
        self.assertEqual(len(replace), 1)
        self.assertEqual(replace[0]["mode"], "extractive")
        done = events[-1]
        self.assertEqual(done["mode"], "extractive")
        self.assertIn("1,250,000,000", done["text"])
        self.assertAlmostEqual(done["answer_value"], 1_250_000_000.0)
        # replace 之后不再重复发 token 事件
        last_token_idx = max(i for i, e in enumerate(events) if e["type"] == "token")
        replace_idx = events.index(replace[0])
        self.assertLess(last_token_idx, replace_idx)

    def test_answer_stream_llm_abstain(self):
        engine = self._llm_engine([_chunk("资料中未找到相关信息，无法回答该问题。"), _chunk(finish="stop")])
        events = list(engine.answer_stream("2025年研发人员数量是多少？"))
        done = events[-1]
        self.assertEqual(done["mode"], "abstain")
        self.assertEqual(done["text"], "资料中未找到相关信息，无法回答该问题。")

    def test_answer_stream_without_llm(self):
        engine = FinSageEngine(use_llm=False)
        engine.ingest_file("sample_data/demo_report.md")
        events = list(engine.answer_stream("2025年营业收入是多少？"))
        tokens = [e for e in events if e["type"] == "token"]
        self.assertGreater(len(tokens), 1)  # 确定性答案也分块输出
        text = "".join(e["text"] for e in tokens)
        done = events[-1]
        self.assertEqual(done["mode"], "extractive")
        self.assertEqual(done["text"], text)
        self.assertIn("1,250,000,000", text)
        self.assertAlmostEqual(done["answer_value"], 1_250_000_000.0)
        self.assertTrue(done["citations"])
        # 与 answer() 结论一致
        self.assertEqual(text, engine.answer("2025年营业收入是多少？").text)

    def test_answer_stream_compare_and_abstain(self):
        engine = FinSageEngine(use_llm=False)
        engine.ingest_file("sample_data/demo_report.md")
        events = list(engine.answer_stream("2025年资产负债率是多少？"))
        self.assertEqual(events[-1]["mode"], "abstain")
        self.assertIn("未找到", events[-1]["text"])


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from fastapi.testclient import TestClient  # noqa: F401
        except Exception:  # pragma: no cover - 未安装 fastapi/httpx 时跳过
            raise unittest.SkipTest("fastapi/httpx 未安装")
        import finsage.api as api

        cls.api = api
        cls.engine = FinSageEngine(use_llm=False)
        cls.engine.ingest_file("sample_data/demo_report.md")
        api._engine = cls.engine
        api._sessions.clear()
        from fastapi.testclient import TestClient

        cls.client = TestClient(api.create_app())

    def test_health_and_query(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["ok"])
        r = self.client.post("/query", json={"question": "2025年营业收入是多少？"})
        body = r.json()
        self.assertAlmostEqual(body["answer_value"], 1_250_000_000.0)
        self.assertEqual(body["mode"], "extractive")

    def test_session_multi_turn(self):
        r1 = self.client.post("/query", json={"question": "2025年营业收入是多少？", "session_id": "t1"})
        b1 = r1.json()
        self.assertAlmostEqual(b1["answer_value"], 1_250_000_000.0)
        self.assertEqual(b1["resolved_question"], "2025年营业收入是多少？")
        r2 = self.client.post("/query", json={"question": "那2024年呢？", "session_id": "t1"})
        b2 = r2.json()
        self.assertEqual(b2["resolved_question"], "2024年营业收入是多少？")
        self.assertAlmostEqual(b2["answer_value"], 1_000_000_000.0)
        r3 = self.client.post("/query", json={"question": "同比增长率呢？", "session_id": "t1"})
        b3 = r3.json()
        self.assertEqual(b3["resolved_question"], "2024年营业收入同比增长率是多少？")
        # 重置会话后追问无法补全 → 拒答
        r4 = self.client.post("/query", json={"question": "同比增长率呢？", "session_id": "t1", "reset": True})
        self.assertEqual(r4.json()["mode"], "abstain")
        # 删除会话
        r5 = self.client.delete("/sessions/t1")
        self.assertEqual(r5.status_code, 200)
        self.assertEqual(self.client.delete("/sessions/t1").status_code, 404)

    def test_sse_stream(self):
        r = self.client.post("/query", json={"question": "2025年营业收入是多少？", "stream": True})
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/event-stream", r.headers.get("content-type", ""))
        events = []
        for line in r.text.splitlines():
            if not line.startswith("data: "):
                continue
            payload = line[len("data: "):]
            if payload == "[DONE]":
                events.append("DONE")
                continue
            events.append(json.loads(payload))
        self.assertEqual(events[-1], "DONE")
        evs = [e for e in events if isinstance(e, dict)]
        done = evs[-1]
        self.assertEqual(done["type"], "done")
        text = "".join(e["text"] for e in evs if e["type"] == "token")
        self.assertEqual(text, done["text"])
        self.assertIn("1,250,000,000", text)
        self.assertTrue(done["citations"])
        # 流式 + 会话：先问一轮，再追问同样可用
        r1 = self.client.post("/query", json={
            "question": "2025年营业收入是多少？", "stream": True, "session_id": "stream-s1",
        })
        self.assertEqual(r1.status_code, 200)
        r2 = self.client.post("/query", json={
            "question": "那2024年呢？", "stream": True, "session_id": "stream-s1",
        })
        self.assertIn("2024年营业收入为 1,000,000,000", r2.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
