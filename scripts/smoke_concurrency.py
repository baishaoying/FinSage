"""并发冒烟：多线程并发调用 /query（普通 / 流式 / 会话多轮），校验无 5xx 且指标计数正确。

CI 与本地回归用：python scripts/smoke_concurrency.py
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import finsage.api as api  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from finsage.graph import FinSageEngine  # noqa: E402


def main() -> None:
    engine = FinSageEngine(use_llm=False)
    engine.ingest_file(str(ROOT / "sample_data" / "demo_report.md"))
    api.reset_engine_state()
    api._engine = engine
    api._sessions.clear()
    api._session_locks.clear()
    api._query_sem = None
    api._query_sem_size = 0
    question = "2025年营业收入是多少？"

    def one(i: int) -> tuple[int, bool, str]:
        client = TestClient(api.create_app(), raise_server_exceptions=False)
        if i % 6 == 0:
            r = client.post("/query", json={"question": question, "stream": True})
            return r.status_code, ("[DONE]" in r.text and '"type": "done"' in r.text), "stream"
        if i % 3 == 0:
            r = client.post("/query", json={"question": question, "session_id": f"smoke-{i % 4}"})
            body = r.json()
            return r.status_code, body.get("mode") == "extractive", "session"
        r = client.post("/query", json={"question": question})
        body = r.json()
        ok = abs(float(body.get("answer_value") or 0) - 1_250_000_000.0) < 1
        return r.status_code, ok, "plain"

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(one, range(24)))
    bad = [r for r in results if r[0] != 200 or not r[1]]
    if bad:
        print("concurrency smoke FAILED:", bad[:5])
        sys.exit(1)
    client = TestClient(api.create_app(), raise_server_exceptions=False)
    snap = client.get("/metrics").json()
    total = snap["counters"].get("queries_total", 0)
    if total < 24:
        print("concurrency smoke FAILED: queries_total =", total)
        sys.exit(1)
    if client.get("/health/ready").status_code != 200:
        print("concurrency smoke FAILED: /health/ready not 200")
        sys.exit(1)
    kinds = {k: sum(1 for r in results if r[2] == k) for k in ("plain", "stream", "session")}
    print(f"concurrency smoke ok: {len(results)} requests {kinds}, all 200, queries_total={total}, wall={time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
