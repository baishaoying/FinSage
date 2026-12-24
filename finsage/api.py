"""FastAPI 服务：可视化前端 + 流式问答（SSE）+ 多轮会话 + 可观测性（JSON 日志 / 指标 / 健康检查）。

启动：
    uvicorn finsage.api:app --host 127.0.0.1 --port 8000
    # 可选环境变量：
    #   INDEX_PATH=index/store_5y.json     索引路径（默认 ./index/store.json）
    #   FINSAGE_API_KEY=xxx                开启 API Key 鉴权（请求头 X-API-Key 或 Authorization: Bearer）
    #   FINSAGE_SESSION_DB=./data/sessions.db  会话持久化到 SQLite（默认纯内存 LRU）
    #   FINSAGE_LOG_JSON=0                 关闭 JSON 行日志，改回纯文本

接口：
- GET  /                  可视化前端（原生 HTML/JS 单页：对话、引用卡片、Agent 轨迹、评测看板）
- GET  /health            健康检查：版本、切片数、文档/公司数、LLM 状态、会话数、运行时长
- GET  /metrics           进程内指标（JSON）：请求数、延迟分位、召回分数、模式分布、Agent 工具调用
- GET  /api/evals         评测看板数据：eval/ 下各评测报告汇总 + 校验报告 + 数据集统计
- POST /query             问答：{"question", "stream", "session_id", "reset", "agent"}
                          stream=true 返回 SSE（status / tool / token / replace / citations / done，以 [DONE] 结束）
- POST /ingest           上传 PDF/Markdown 并建索引
- GET  /sessions/{id}     查看某个会话的历史轮次
- DELETE /sessions/{id}   清空某个会话的多轮记忆
"""
from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from . import __version__
from .config import settings
from .graph import FinSageEngine
from .models import Answer, Citation
from .observability import (
    JsonFormatter,
    log_event,
    metrics,
    new_request_id,
    request_id_var,
    setup_logging,
    start_trace,
    trace_var,
)
from .session import Conversation
from .session_store import SqliteSessionStore

try:  # FastAPI 为可选依赖：未安装时仍可导入本模块，只是无法创建应用
    from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel

    class QueryReq(BaseModel):
        question: str
        stream: bool = False
        session_id: str | None = None
        reset: bool = False
        agent: bool = False
        source: str | None = None
except ImportError:  # pragma: no cover - 未安装 fastapi/pydantic
    QueryReq = None  # type: ignore[assignment]

logger = __import__("logging").getLogger("finsage.api")

_engine: FinSageEngine | None = None
_engine_lock = threading.Lock()
_engine_loaded_at: float | None = None
_sessions: "OrderedDict[str, Conversation]" = OrderedDict()
_sessions_lock = threading.Lock()
_MAX_SESSIONS = 100
_session_store: SqliteSessionStore | None = None
_session_store_failed = False
_store_lock = threading.Lock()
_agent_cache: dict[str, Any] = {}
_WEB_DIR = Path(__file__).resolve().parent / "web"
_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _get_store() -> SqliteSessionStore | None:
    """按配置懒加载 SQLite 会话存储（未设置 FINSAGE_SESSION_DB 时返回 None）。

    加锁避免并发首请求重复建库；磁盘只读/目录不可写等异常时重试 3 次后降级为纯内存会话，
    服务本身不因此不可用。
    """
    global _session_store, _session_store_failed
    if not settings.session_db or _session_store_failed:
        return None
    if _session_store is None:
        with _store_lock:
            if _session_store is None and not _session_store_failed:
                last_err: Exception | None = None
                for attempt in range(3):
                    try:
                        _session_store = SqliteSessionStore(settings.session_db)
                        break
                    except Exception as exc:  # noqa: BLE001 - 持久化失败不能拖垮服务
                        last_err = exc
                        time.sleep(0.15 * (attempt + 1))
                if _session_store is None:
                    _session_store_failed = True
                    log_event(logger, 30, "会话持久化初始化失败，已降级为内存会话",
                              path=settings.session_db, error=str(last_err))
                    return None
                log_event(logger, 20, "会话持久化已启用", backend="sqlite", path=settings.session_db)
    return _session_store


def get_engine() -> FinSageEngine:
    global _engine, _engine_loaded_at
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                t0 = time.perf_counter()
                if settings.index_path.exists():
                    _engine = FinSageEngine.load_index()
                else:
                    _engine = FinSageEngine()
                _engine_loaded_at = time.time()
                log_event(
                    logger, 20, "引擎已加载",
                    chunks=len(_engine.chunks), documents=len(_engine.sources),
                    index_path=str(settings.index_path), index_exists=settings.index_path.exists(),
                    load_ms=round((time.perf_counter() - t0) * 1000, 1),
                    llm_enabled=bool(_engine.llm is not None and _engine.llm.enabled),
                )
    return _engine


def get_agent(engine: FinSageEngine):
    """按需构造 Agent（复用同一实例以保留工具缓存）；未配置 LLM 时抛 ValueError。"""
    from .agent import FinSageAgent

    key = str(id(engine))
    agent = _agent_cache.get(key)
    if agent is None:
        agent = FinSageAgent(engine)
        _agent_cache[key] = agent
    return agent


def _get_session(session_id: str) -> Conversation:
    """按 session_id 取会话（内存 LRU 最多 100 个；启用 SQLite 时未命中会从库里恢复）。"""
    with _sessions_lock:
        conv = _sessions.get(session_id)
        if conv is None:
            store = _get_store()
            conv = store.load(session_id) if store is not None else None
            if conv is None:
                conv = Conversation()
            _sessions[session_id] = conv
        _sessions.move_to_end(session_id)
        while len(_sessions) > _MAX_SESSIONS:
            _sessions.popitem(last=False)
        return conv


def _save_session(session_id: str, conv: Conversation) -> None:
    store = _get_store()
    if store is not None:
        try:
            store.save(session_id, conv)
        except Exception as exc:  # 持久化失败不影响问答
            log_event(logger, 40, "会话持久化失败", error=str(exc), session_id=session_id)


def _drop_session(session_id: str) -> bool:
    with _sessions_lock:
        existed = _sessions.pop(session_id, None) is not None
    store = _get_store()
    if store is not None:
        existed = store.delete(session_id) or existed
    return existed


def _sse(event: dict[str, Any] | str) -> str:
    if isinstance(event, str):
        return f"data: {event}\n\n"
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _company_count(engine: FinSageEngine) -> int:
    from .graph.engine import _company_short_name

    return len({_company_short_name(s) for s in engine.sources})


# ---------- 评测看板数据 ----------
_EVAL_CACHE: dict[str, tuple[float, int, Any]] = {}


def _read_json_cached(path: Path) -> Any:
    st = path.stat()
    hit = _EVAL_CACHE.get(str(path))
    if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
        return hit[2]
    data = json.loads(path.read_text(encoding="utf-8"))
    _EVAL_CACHE[str(path)] = (st.st_mtime, st.st_size, data)
    return data


def _summarize_report(name: str, data: dict[str, Any]) -> dict[str, Any]:
    if "runs" in data and isinstance(data["runs"], list):
        runs = data["runs"]
        first = runs[0] if runs else {}
        return {
            "file": name,
            "kind": "repeat",
            "dataset": first.get("dataset", ""),
            "pipeline": first.get("pipeline", ""),
            "runs": len(runs),
            "overall_accuracy": data.get("mean_accuracy"),
            "std_accuracy": data.get("std_accuracy"),
            "accuracy_by_category": first.get("accuracy_by_category", {}),
            "citation_accuracy": first.get("citation_accuracy"),
            "citation_cell_accuracy": first.get("citation_cell_accuracy"),
            "latency_ms": first.get("latency_ms", {}),
            "total": first.get("total"),
            "llm_usage": first.get("llm_usage", {}),
            "agent_stats": first.get("agent_stats", {}),
            "wrong_samples": [],
        }
    results = data.get("results") or []
    wrong = [
        {
            "id": r.get("id"), "category": r.get("category"), "question": r.get("question"),
            "gold": r.get("gold"), "pred": r.get("pred"), "mode": r.get("mode"),
        }
        for r in results if not r.get("correct")
    ][:12]
    return {
        "file": name,
        "kind": "eval",
        "dataset": data.get("dataset", ""),
        "document": data.get("document", ""),
        "pipeline": data.get("pipeline", ""),
        "total": data.get("total"),
        "overall_accuracy": data.get("overall_accuracy"),
        "answer_accuracy": data.get("answer_accuracy"),
        "accuracy_by_category": data.get("accuracy_by_category", {}),
        "citation_accuracy": data.get("citation_accuracy"),
        "citation_cell_accuracy": data.get("citation_cell_accuracy"),
        "modes": data.get("modes", {}),
        "latency_ms": data.get("latency_ms", {}),
        "llm_usage": data.get("llm_usage", {}),
        "agent_stats": data.get("agent_stats", {}),
        "wrong_samples": wrong,
    }


def _collect_evals() -> dict[str, Any]:
    eval_dir = _PROJECT_ROOT / "eval"
    reports: list[dict[str, Any]] = []
    datasets: list[dict[str, Any]] = []
    verification: dict[str, Any] | None = None
    if eval_dir.is_dir():
        for p in sorted(eval_dir.glob("report*.json")):
            try:
                reports.append(_summarize_report(p.name, _read_json_cached(p)))
            except Exception as exc:  # 单个报告损坏不影响看板
                log_event(logger, 30, "读取评测报告失败", file=p.name, error=str(exc))
        vp = eval_dir / "verification_report.json"
        if vp.exists():
            try:
                v = _read_json_cached(vp)
                verification = {
                    "dataset": v.get("dataset", ""), "total": v.get("total"),
                    "ok": v.get("ok"), "consistency": v.get("consistency"),
                    "status_counts": v.get("status_counts", {}),
                    "by_category": v.get("by_category", {}),
                    "samples": (v.get("mismatches") or [])[:15],
                }
            except Exception:
                verification = None
        for p in sorted(eval_dir.glob("dataset*.json")):
            try:
                d = _read_json_cached(p)
                items = d.get("items") or []
                cats: dict[str, int] = {}
                for it in items:
                    c = it.get("category", "unknown")
                    cats[c] = cats.get(c, 0) + 1
                datasets.append({
                    "file": p.name, "name": d.get("name", p.stem), "total": len(items),
                    "by_category": cats, "size_kb": round(p.stat().st_size / 1024, 1),
                })
            except Exception:
                continue
    return {"reports": reports, "verification": verification, "datasets": datasets}


def create_app():
    setup_logging()
    app = FastAPI(title="FinSage · 中文财报问答", version=__version__)

    # ---------- 鉴权（可选） ----------
    def require_key(request: Request) -> None:
        if not settings.api_key:
            return
        key = request.headers.get("x-api-key", "").strip()
        auth = request.headers.get("authorization", "")
        if not key and auth.lower().startswith("bearer "):
            key = auth[7:].strip()
        if key != settings.api_key:
            metrics.inc("auth_failures_total")
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    # ---------- 请求 ID / 访问日志 / 指标中间件 ----------
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or new_request_id()
        token = request_id_var.set(rid)
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception:
            metrics.inc("http_errors_total")
            log_event(logger, 40, "请求处理异常", method=request.method, path=request.url.path, request_id=rid)
            raise
        finally:
            dur_ms = round((time.perf_counter() - t0) * 1000, 2)
            metrics.inc("http_requests_total")
            metrics.inc(f"http_status_{status}_total")
            metrics.observe("http_latency_ms", dur_ms)
            log_event(
                logger, 20 if status < 500 else 40, "http_request",
                method=request.method, path=request.url.path, status=status,
                duration_ms=dur_ms, request_id=rid,
            )
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Response-Time-Ms"] = str(dur_ms)
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception(request: Request, exc: Exception):
        metrics.inc("unhandled_exceptions_total")
        log_event(logger, 40, "未捕获异常", path=request.url.path, error=repr(exc),
                  request_id=request_id_var.get())
        return JSONResponse(
            status_code=500,
            content={"error": "internal_error", "detail": str(exc)[:300], "request_id": request_id_var.get()},
        )

    # ---------- 前端静态资源 ----------
    if (_WEB_DIR / "static").is_dir():
        app.mount("/static", StaticFiles(directory=str(_WEB_DIR / "static")), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        page = _WEB_DIR / "index.html"
        if page.exists():
            return FileResponse(page, media_type="text/html; charset=utf-8")
        return HTMLResponse("<h1>FinSage</h1><p>前端文件缺失（finsage/web/index.html）</p>", status_code=200)

    # ---------- 健康检查 / 指标 ----------
    @app.get("/health")
    def health():
        engine = get_engine()
        chunks = len(engine.chunks)
        with _sessions_lock:
            n_sessions = len(_sessions)
        store = _get_store()
        return {
            "ok": True,
            "status": "ok" if chunks > 0 else "empty_index",
            "version": __version__,
            "chunks": chunks,
            "documents": len(engine.sources),
            "companies": _company_count(engine) if chunks else 0,
            "sessions": n_sessions,
            "session_store": "sqlite" if store is not None else "memory",
            "llm_enabled": bool(engine.llm is not None and engine.llm.enabled),
            "agent_available": bool(engine.llm is not None and engine.llm.enabled),
            "auth_required": bool(settings.api_key),
            "index_path": str(settings.index_path),
            "index_exists": settings.index_path.exists(),
            "engine_loaded_at": _engine_loaded_at,
            "uptime_s": metrics.snapshot()["uptime_s"],
        }

    @app.get("/metrics", dependencies=[Depends(require_key)])
    def get_metrics():
        snap = metrics.snapshot()
        snap["index"] = {"chunks": len(get_engine().chunks), "documents": len(get_engine().sources)}
        return snap

    @app.get("/api/evals", dependencies=[Depends(require_key)])
    def api_evals():
        return _collect_evals()

    # ---------- 问答 ----------
    def _record_metrics(ans: Answer, latency_ms: float, tr: dict[str, Any], runner_stats: dict[str, Any] | None):
        metrics.inc("queries_total")
        metrics.inc(f"answers_mode_{ans.mode}_total")
        if ans.abstained:
            metrics.inc("abstain_total")
        metrics.observe("query_latency_ms", latency_ms)
        if tr.get("retrieve_ms") is not None:
            metrics.observe("retrieve_latency_ms", float(tr["retrieve_ms"]))
        if tr.get("recalled") is not None:
            metrics.observe("recalled_items", float(tr["recalled"]))
        scores = tr.get("top_scores") or []
        if scores:
            metrics.observe("top_score", float(scores[0]))
        if tr.get("coverage") is not None:
            metrics.observe("coverage", float(tr["coverage"]))
        if runner_stats:
            metrics.inc("agent_tool_calls_total", float(runner_stats.get("tool_calls", 0)))
            metrics.inc("agent_rounds_total", float(runner_stats.get("rounds", 0)))
            for tool, n in (runner_stats.get("tools") or {}).items():
                metrics.inc(f"agent_tool_{tool}_total", float(n))
            if runner_stats.get("cache_hits"):
                metrics.inc("agent_cache_hits_total", float(runner_stats["cache_hits"]))

    @app.post("/query", dependencies=[Depends(require_key)])
    def query(req: QueryReq):
        engine = get_engine()
        conv: Conversation | None = None
        question = req.question
        if req.session_id:
            conv = _get_session(req.session_id)
            if req.reset:
                conv.reset()
            question = conv.resolve(req.question, engine)
            conv.last_resolved = question

        runner = None
        if req.agent:
            try:
                runner = get_agent(engine)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))

        if req.stream:
            def gen():
                tr = start_trace()
                t0 = time.perf_counter()
                done: dict[str, Any] | None = None
                ans_obj: Answer | None = None
                stats: dict[str, Any] | None = None
                try:
                    if runner is not None:
                        yield _sse({"type": "status", "stage": "agent", "source": engine.infer_source(question) or ""})
                        ans_obj = runner.run(question)
                        stats = dict(runner.last_run_stats)
                        for step in stats.get("trace") or []:
                            yield _sse({"type": "tool", **step})
                        text = ans_obj.text or ""
                        for i in range(0, len(text), 24):
                            yield _sse({"type": "token", "text": text[i:i + 24]})
                        cits = [c.to_dict() for c in ans_obj.citations]
                        yield _sse({"type": "citations", "citations": cits, "calculations": list(ans_obj.calculations)})
                        done = {
                            "type": "done", "text": text, "mode": ans_obj.mode,
                            "answer_value": ans_obj.answer_value, "answer_unit": ans_obj.answer_unit,
                            "citations": cits, "calculations": list(ans_obj.calculations),
                            "agent_stats": stats,
                        }
                        yield _sse(done)
                    else:
                        for ev in engine.answer_stream(question, source=req.source):
                            if ev.get("type") == "done":
                                done = ev
                            yield _sse(ev)
                except Exception as exc:  # 流式过程中的异常转成 error 事件，保证连接正常结束
                    log_event(logger, 40, "流式问答失败", error=repr(exc), question=question[:80])
                    yield _sse({"type": "error", "message": str(exc)[:200]})
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                if done is not None:
                    ans_obj = ans_obj or Answer(
                        text=done.get("text", ""),
                        citations=[Citation(**c) for c in done.get("citations") or []],
                        calculations=list(done.get("calculations") or []),
                        mode=done.get("mode", "extractive"),
                        answer_value=done.get("answer_value"),
                        answer_unit=done.get("answer_unit", ""),
                    )
                    if conv is not None:
                        conv.record(req.question, question, ans_obj, engine)
                        _save_session(req.session_id, conv)
                    _record_metrics(ans_obj, latency_ms, tr, stats)
                    log_event(
                        logger, 20, "query",
                        question=question[:120], mode=ans_obj.mode, stream=True, agent=runner is not None,
                        citations=len(ans_obj.citations), latency_ms=latency_ms,
                        retrieve_ms=tr.get("retrieve_ms"), top_score=(tr.get("top_scores") or [None])[0],
                        resolved_question=question if conv is not None else None,
                    )
                yield _sse("[DONE]")

            return StreamingResponse(gen(), media_type="text/event-stream")

        tr = start_trace()
        t0 = time.perf_counter()
        stats = None
        if runner is not None:
            if conv is not None:
                ans = runner.run(question)
                stats = dict(runner.last_run_stats)
                conv.record(req.question, question, ans, engine)
                _save_session(req.session_id, conv)
            else:
                ans = runner.run(question)
                stats = dict(runner.last_run_stats)
        elif conv is not None:
            ans = conv.ask(engine, req.question)
            _save_session(req.session_id, conv)
        else:
            ans = engine.answer(question, source=req.source)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        _record_metrics(ans, latency_ms, tr, stats)
        log_event(
            logger, 20, "query",
            question=question[:120], mode=ans.mode, stream=False, agent=runner is not None,
            citations=len(ans.citations), latency_ms=latency_ms,
            retrieve_ms=tr.get("retrieve_ms"), top_score=(tr.get("top_scores") or [None])[0],
        )
        out = ans.to_dict()
        out["latency_ms"] = latency_ms
        out["trace"] = tr
        if conv is not None:
            out["resolved_question"] = conv.last_resolved
            out["session_id"] = req.session_id
        if stats is not None:
            out["agent_stats"] = stats
        return out

    # ---------- 会话 ----------
    @app.get("/sessions/{session_id}", dependencies=[Depends(require_key)])
    def get_session(session_id: str):
        conv = _get_session(session_id)
        return {"session_id": session_id, "last_resolved": conv.last_resolved, "turns": conv.history()}

    @app.delete("/sessions/{session_id}", dependencies=[Depends(require_key)])
    def delete_session(session_id: str):
        existed = _drop_session(session_id)
        if not existed:
            raise HTTPException(status_code=404, detail="session not found")
        return {"deleted": session_id}

    # ---------- 导入 ----------
    @app.post("/ingest", dependencies=[Depends(require_key)])
    async def ingest(file: UploadFile = File(...)):
        name = Path(file.filename or "upload").name
        dest = settings.corpus_dir
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / name
        path.write_bytes(await file.read())
        chunks = get_engine().ingest_file(path)
        get_engine().save_index()
        log_event(logger, 20, "ingest", source=name, chunks=len(chunks))
        return {"source": name, "chunks": len(chunks)}

    return app


app = None
try:
    app = create_app()
except ImportError:
    # 未安装 fastapi 时仍可导入包，调用 API 会给出明确提示
    pass
