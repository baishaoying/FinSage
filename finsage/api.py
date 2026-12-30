"""FastAPI 服务：可视化前端 + 流式问答（SSE）+ 多轮会话 + 可观测性（JSON 日志 / 指标 / 健康检查）。

启动：
    uvicorn finsage.api:app --host 127.0.0.1 --port 8000
    # 可选环境变量：
    #   INDEX_PATH=index/store_5y.json     索引路径（默认 ./index/store.json）
    #   FINSAGE_API_KEY=xxx                开启 API Key 鉴权（请求头 X-API-Key 或 Authorization: Bearer）
    #   FINSAGE_SESSION_DB=./data/sessions.db  会话持久化到 SQLite（默认纯内存 LRU）
    #   FINSAGE_LOG_JSON=0                 关闭 JSON 行日志，改回纯文本
    #   QUERY_MAX_CHARS / QUERY_MAX_CONCURRENCY / QUERY_TIMEOUT_S   请求边界与并发保护
    #   INGEST_MAX_BYTES / INGEST_ALLOWED_EXT                       上传大小与后缀限制

接口：
- GET  /                  可视化前端（原生 HTML/JS 单页：对话、引用卡片、Agent 轨迹、评测看板）
- GET  /health            健康检查：版本、切片数、文档/公司数、LLM 状态、会话数、运行时长（ok 反映真实可用性）
- GET  /health/live       存活探针（进程活着即 200）
- GET  /health/ready      就绪探针（索引已加载且非空才 200，否则 503）
- GET  /metrics           进程内指标（JSON）：请求数、延迟分位、召回分数、模式分布、LLM/SSE/导入失败计数
- GET  /api/evals         评测看板数据：eval/ 下各评测报告汇总 + 校验报告 + 数据集统计
- POST /query             问答：{"question", "stream", "session_id", "reset", "agent"}
                          stream=true 返回 SSE（status / tool / token / replace / citations / done，以 [DONE] 结束）
- POST /ingest           上传 PDF/Markdown 并建索引（流式落盘、大小/后缀限制、原子替换索引）
- GET  /sessions/{id}     查看某个会话的历史轮次
- DELETE /sessions/{id}   清空某个会话的多轮记忆
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import queue
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from . import __version__
from .config import public_llm_settings, settings, update_llm_settings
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
    from starlette.background import BackgroundTask

    class QueryReq(BaseModel):
        question: str
        stream: bool = False
        session_id: str | None = None
        reset: bool = False
        agent: bool = False
        source: str | None = None

    class LLMSettingsReq(BaseModel):
        enabled: bool = True
        api_key: str | None = None      # None / 空串 = 保留已保存的 Key
        base_url: str | None = None
        model: str | None = None
        clear_api_key: bool = False     # True = 清除已保存的 Key
except ImportError:  # pragma: no cover - 未安装 fastapi/pydantic
    QueryReq = None  # type: ignore[assignment]
    LLMSettingsReq = None  # type: ignore[assignment]

logger = __import__("logging").getLogger("finsage.api")


def _module_available(name: str) -> bool:
    """依赖是否已安装（包损坏等异常按未安装处理）。"""
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:  # noqa: BLE001 - 仅用于前端提示
        return False


class EngineUnavailable(RuntimeError):
    """索引加载失败：服务暂不可用（应返回 503，而不是反复重读损坏索引）。"""


_engine: FinSageEngine | None = None
_engine_lock = threading.Lock()
_engine_loaded_at: float | None = None
_engine_error: str | None = None
_engine_error_at: float = 0.0
_ENGINE_RETRY_COOLDOWN_S = 5.0
_sessions: "OrderedDict[str, Conversation]" = OrderedDict()
_sessions_lock = threading.Lock()
_session_locks: dict[str, threading.Lock] = {}
_MAX_SESSIONS = 100
_session_store: SqliteSessionStore | None = None
_session_store_failed = False
_store_lock = threading.Lock()
_agent_cache: dict[str, Any] = {}
_agent_lock = threading.Lock()
_ingest_lock = threading.Lock()
_sem_lock = threading.Lock()
_query_sem: threading.BoundedSemaphore | None = None
_query_sem_size = 0
_WEB_DIR = Path(__file__).resolve().parent / "web"
_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _get_store() -> SqliteSessionStore | None:
    """按配置懒加载 SQLite 会话存储（未设置 FINSAGE_SESSION_DB 时返回 None）。

    加锁避免并发首请求重复建库；磁盘只读/目录不可写等异常时重试 3 次后降级为纯内存会话，
    服务本身不因此不可用。启用时顺带清理超过保留天数的旧会话。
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
                try:
                    ttl = float(settings.session_ttl_days or 0) * 86400.0
                    if ttl > 0:
                        purged = _session_store.purge_older_than(ttl)
                        if purged:
                            log_event(logger, 20, "已清理过期会话", purged=purged, ttl_days=settings.session_ttl_days)
                except Exception as exc:  # 清理失败不影响服务
                    log_event(logger, 30, "清理过期会话失败", error=str(exc))
                log_event(logger, 20, "会话持久化已启用", backend="sqlite", path=settings.session_db)
    return _session_store


def get_engine() -> FinSageEngine:
    """加载引擎（懒加载 + 双检锁）；索引损坏/解析失败时缓存错误并抛 EngineUnavailable。"""
    global _engine, _engine_loaded_at, _engine_error, _engine_error_at
    if _engine is not None:
        return _engine
    with _engine_lock:
        if _engine is not None:
            return _engine
        now = time.time()
        if _engine_error and now - _engine_error_at < _ENGINE_RETRY_COOLDOWN_S:
            raise EngineUnavailable(_engine_error)
        t0 = time.perf_counter()
        try:
            if settings.index_path.exists():
                _engine = FinSageEngine.load_index()
            else:
                _engine = FinSageEngine()
        except Exception as exc:
            _engine_error = f"{type(exc).__name__}: {exc}"
            _engine_error_at = time.time()
            log_event(logger, 50, "索引加载失败", path=str(settings.index_path), error=repr(exc), exc_info=True)
            raise EngineUnavailable(_engine_error) from exc
        _engine_error = None
        _engine_error_at = 0.0
        _engine_loaded_at = time.time()
        log_event(
            logger, 20, "引擎已加载",
            chunks=len(_engine.chunks), documents=len(_engine.sources),
            index_path=str(settings.index_path), index_exists=settings.index_path.exists(),
            load_ms=round((time.perf_counter() - t0) * 1000, 1),
            llm_enabled=bool(_engine.llm is not None and _engine.llm.enabled),
        )
    return _engine


def reset_engine_state() -> None:
    """重置引擎单例与加载错误状态（测试 / 运维脚本用）。"""
    global _engine, _engine_error, _engine_error_at, _engine_loaded_at
    with _engine_lock:
        _engine = None
        _engine_error = None
        _engine_error_at = 0.0
        _engine_loaded_at = None


def get_agent(engine: FinSageEngine):
    """按需构造 Agent（复用同一实例以保留工具缓存）；未配置 LLM 时抛 ValueError。"""
    from .agent import FinSageAgent

    key = str(id(engine))
    with _agent_lock:
        agent = _agent_cache.get(key)
        if agent is None:
            agent = FinSageAgent(engine)
            _agent_cache[key] = agent
        return agent


def _session_lock(session_id: str) -> threading.Lock:
    """按会话粒度的互斥锁：同一会话并发请求串行读写历史，不同会话互不阻塞。"""
    with _sessions_lock:
        lock = _session_locks.get(session_id)
        if lock is None:
            lock = threading.Lock()
            _session_locks[session_id] = lock
        return lock


def _get_session(session_id: str) -> Conversation:
    """按 session_id 取会话（内存 LRU 最多 100 个；启用 SQLite 时未命中会从库里恢复）。

    磁盘读取在 _sessions_lock 之外进行，避免慢 IO 阻塞其他会话请求。
    """
    with _sessions_lock:
        conv = _sessions.get(session_id)
        if conv is not None:
            _sessions.move_to_end(session_id)
            return conv
    store = _get_store()
    loaded = None
    if store is not None:
        try:
            loaded = store.load(session_id)
        except Exception as exc:  # 读库失败按无历史处理，不拖垮问答
            log_event(logger, 40, "会话读取失败", error=str(exc), session_id=session_id)
    conv = loaded if loaded is not None else Conversation()
    with _sessions_lock:
        existing = _sessions.get(session_id)
        if existing is not None:
            _sessions.move_to_end(session_id)
            return existing
        _sessions[session_id] = conv
        _sessions.move_to_end(session_id)
        while len(_sessions) > _MAX_SESSIONS:
            old_id, _ = _sessions.popitem(last=False)
            _session_locks.pop(old_id, None)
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
        _session_locks.pop(session_id, None)
    store = _get_store()
    if store is not None:
        try:
            existed = store.delete(session_id) or existed
        except Exception as exc:
            log_event(logger, 40, "会话删除失败", error=str(exc), session_id=session_id)
    return existed


def _get_query_sem() -> threading.BoundedSemaphore | None:
    """并发查询信号量（QUERY_MAX_CONCURRENCY；<=0 表示不限制）。"""
    global _query_sem, _query_sem_size
    limit = int(settings.query_max_concurrency or 0)
    if limit <= 0:
        return None
    with _sem_lock:
        if _query_sem is None or _query_sem_size != limit:
            _query_sem = threading.BoundedSemaphore(limit)
            _query_sem_size = limit
        return _query_sem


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


# ---------- 流式输出辅助 ----------
_STREAM_END = object()


def _pump_stream(gen, q: "queue.Queue[Any]", stop: threading.Event) -> None:
    """在独立线程里消费同步生成器并投递到队列（生成器只由本线程操作，避免跨线程 close 竞争）。"""
    try:
        for item in gen:
            q.put(item)
            if stop.is_set():
                break
    except Exception as exc:  # 生成器内部异常也交给消费端处理
        q.put(exc)
    finally:
        try:
            gen.close()
        except Exception:
            pass
        q.put(_STREAM_END)


async def _sse_with_heartbeat(gen, interval: float):
    """把同步 SSE 生成器包成异步生成器：长时间无事件时发 `: ping` 注释帧保活；断开时通知停止。"""
    q: "queue.Queue[Any]" = queue.Queue(maxsize=512)
    stop = threading.Event()
    worker = threading.Thread(target=_pump_stream, args=(gen, q, stop), daemon=True)
    worker.start()
    try:
        while True:
            try:
                if interval > 0:
                    item = await asyncio.to_thread(q.get, True, interval)
                else:
                    item = await asyncio.to_thread(q.get)
            except queue.Empty:
                yield ": ping\n\n"
                continue
            if item is _STREAM_END:
                break
            if isinstance(item, Exception):
                metrics.inc("sse_errors_total")
                log_event(logger, 40, "SSE 推送异常", error=repr(item), exc_info=item)
                yield _sse({"type": "error", "message": "服务内部错误，请稍后重试"})
                yield _sse("[DONE]")
                break
            yield item
    except (asyncio.CancelledError, GeneratorExit):
        stop.set()
        metrics.inc("sse_disconnects_total")
        log_event(logger, 20, "SSE 客户端断开")
        raise
    finally:
        stop.set()


def _warmup_models() -> None:
    """启动预热可选的本地语义模型（BGE 向量 / 精排），避免首个请求承担加载耗时。"""
    try:
        if settings.embedding_backend == "bge":
            from .retrieval.vector import _load_bge

            _load_bge(settings.bge_embedding_model)
            log_event(logger, 20, "BGE 向量模型预热完成", model=settings.bge_embedding_model)
    except Exception as exc:  # 预热失败不影响启动，调用时仍会报错降级
        log_event(logger, 30, "BGE 向量模型预热失败", error=repr(exc))
    try:
        if settings.reranker == "bge":
            from .retrieval.rerank import _load_bge_reranker

            _load_bge_reranker(settings.bge_reranker_model)
            log_event(logger, 20, "BGE 精排模型预热完成", model=settings.bge_reranker_model)
    except Exception as exc:
        log_event(logger, 30, "BGE 精排模型预热失败", error=repr(exc))


def create_app():
    setup_logging()

    @asynccontextmanager
    async def lifespan(_app):
        # 启动预热引擎（加载索引 / 构建 BM25），失败不阻塞启动，由 /health/ready 暴露
        try:
            await asyncio.to_thread(get_engine)
        except Exception as exc:
            log_event(logger, 40, "启动预热引擎失败", error=repr(exc))
        await asyncio.to_thread(_warmup_models)
        yield

    app = FastAPI(title="FinSage · 中文财报问答", version=__version__, lifespan=lifespan)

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
        request.state.request_id = rid
        token = request_id_var.set(rid)
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception:
            metrics.inc("http_errors_total")
            log_event(logger, 40, "请求处理异常", method=request.method, path=request.url.path,
                      request_id=rid, exc_info=True)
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
        # 客户端只拿到 request_id，异常细节与堆栈只进日志，避免泄露内部实现
        rid = getattr(request.state, "request_id", None) or request_id_var.get()
        metrics.inc("unhandled_exceptions_total")
        log_event(logger, 40, "未捕获异常", path=request.url.path, error=repr(exc), request_id=rid, exc_info=True)
        return JSONResponse(status_code=500, content={"error": "internal_error", "request_id": rid})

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
    def _health_payload() -> tuple[dict[str, Any], bool]:
        with _sessions_lock:
            n_sessions = len(_sessions)
        store = _get_store()
        base: dict[str, Any] = {
            "version": __version__,
            "sessions": n_sessions,
            "session_store": "sqlite" if store is not None else "memory",
            "auth_required": bool(settings.api_key),
            "index_path": str(settings.index_path),
            "index_exists": settings.index_path.exists(),
            "engine_loaded_at": _engine_loaded_at,
            "uptime_s": metrics.snapshot()["uptime_s"],
        }
        try:
            engine = get_engine()
        except EngineUnavailable:
            payload = {
                **base,
                "ok": False,
                "status": "index_load_failed",
                "error": _engine_error or "index load failed",
                "chunks": 0,
                "documents": 0,
                "companies": 0,
                "llm_enabled": False,
                "agent_available": False,
            }
            return payload, False
        chunks = len(engine.chunks)
        ready = chunks > 0
        payload = {
            **base,
            "ok": ready,
            "status": "ok" if ready else "empty_index",
            "chunks": chunks,
            "documents": len(engine.sources),
            "companies": _company_count(engine) if chunks else 0,
            "llm_enabled": bool(engine.llm is not None and engine.llm.enabled),
            "agent_available": bool(engine.llm is not None and engine.llm.enabled),
        }
        return payload, ready

    @app.get("/health")
    def health():
        payload, _ready = _health_payload()
        return payload

    @app.get("/health/live")
    def health_live():
        return {"ok": True, "status": "alive"}

    @app.get("/health/ready")
    def health_ready():
        payload, ready = _health_payload()
        if ready:
            return payload
        return JSONResponse(status_code=503, content=payload)

    @app.get("/metrics", dependencies=[Depends(require_key)])
    def get_metrics():
        snap = metrics.snapshot()
        try:
            engine = get_engine()
            snap["index"] = {"chunks": len(engine.chunks), "documents": len(engine.sources)}
            if engine.llm is not None:
                snap["llm"] = dict(getattr(engine.llm, "usage", {}) or {})
        except EngineUnavailable:
            snap["index"] = {"chunks": 0, "documents": 0, "error": _engine_error}
        return snap

    @app.get("/api/evals", dependencies=[Depends(require_key)])
    def api_evals():
        return _collect_evals()

    # ---------- 网页端 LLM 设置（运行时开关 + API Key / Base URL / 模型） ----------
    def _llm_public_payload() -> dict[str, Any]:
        data = public_llm_settings()
        engine = None
        try:
            engine = get_engine()
        except EngineUnavailable:
            pass
        data.update({
            "active": bool(engine is not None and engine.llm is not None and engine.llm.enabled),
            "engine_loaded": engine is not None,
            "llm_package": _module_available("openai"),
            "agent_package": _module_available("langgraph"),
        })
        return data

    @app.get("/api/settings/llm", dependencies=[Depends(require_key)])
    def get_llm_settings():
        return _llm_public_payload()

    @app.post("/api/settings/llm", dependencies=[Depends(require_key)])
    def set_llm_settings(req: LLMSettingsReq):
        try:
            update_llm_settings(
                enabled=req.enabled,
                api_key=req.api_key,
                base_url=req.base_url,
                model=req.model,
                clear_api_key=req.clear_api_key,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        try:
            engine = get_engine()
            engine.refresh_llm()
        except EngineUnavailable:
            pass
        with _agent_lock:
            _agent_cache.clear()
        log_event(
            logger, 20, "LLM 设置已更新",
            enabled=settings.llm_enabled, model=settings.llm_model, base_url=settings.llm_base_url,
            api_key_configured=bool(settings.llm_api_key),
        )
        return _llm_public_payload()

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

    def _query_sync(engine: FinSageEngine, req: QueryReq, question: str, conv: Conversation | None, runner) -> dict[str, Any]:
        """非流式问答的同步主体（在线程池中执行，超时可被 wait_for 放弃等待）。"""
        tr = start_trace()
        t0 = time.perf_counter()
        stats = None
        lock = _session_lock(req.session_id) if conv is not None and req.session_id else None
        if lock is not None:
            lock.acquire()
        try:
            if runner is not None:
                ans = runner.run(question)
                stats = dict(runner.last_run_stats)
                if conv is not None:
                    conv.record(req.question, question, ans, engine)
                    _save_session(req.session_id, conv)
            elif conv is not None:
                ans = conv.ask(engine, req.question)
                _save_session(req.session_id, conv)
            else:
                ans = engine.answer(question, source=req.source)
        finally:
            if lock is not None:
                lock.release()
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        _record_metrics(ans, latency_ms, tr, stats)
        log_event(
            logger, 20, "query",
            question=question[:120], mode=ans.mode, stream=False, agent=runner is not None,
            citations=len(ans.citations), latency_ms=latency_ms,
            retrieve_ms=tr.get("retrieve_ms"), top_score=(tr.get("top_scores") or [None])[0],
        )
        if settings.slow_query_ms > 0 and latency_ms >= settings.slow_query_ms:
            metrics.inc("slow_queries_total")
            log_event(logger, 30, "慢查询", question=question[:120], latency_ms=latency_ms, agent=runner is not None)
        out = ans.to_dict()
        out["latency_ms"] = latency_ms
        out["trace"] = tr
        if conv is not None:
            out["resolved_question"] = conv.last_resolved
            out["session_id"] = req.session_id
        if stats is not None:
            out["agent_stats"] = stats
        return out

    def _stream_sse(engine: FinSageEngine, req: QueryReq, question: str, conv: Conversation | None, runner):
        """流式问答的同步生成器：产出 SSE 字符串；异常转 error 事件；断开/未完成计入指标。"""
        tr = start_trace()
        t0 = time.perf_counter()
        done: dict[str, Any] | None = None
        ans_obj: Answer | None = None
        stats: dict[str, Any] | None = None
        try:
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
                metrics.inc("sse_errors_total")
                log_event(logger, 40, "流式问答失败", error=repr(exc), question=question[:80], exc_info=True)
                yield _sse({"type": "error", "message": "服务内部错误，请稍后重试"})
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
                    lock = _session_lock(req.session_id) if req.session_id else None
                    if lock is not None:
                        lock.acquire()
                    try:
                        conv.record(req.question, question, ans_obj, engine)
                        _save_session(req.session_id, conv)
                    finally:
                        if lock is not None:
                            lock.release()
                _record_metrics(ans_obj, latency_ms, tr, stats)
                log_event(
                    logger, 20, "query",
                    question=question[:120], mode=ans_obj.mode, stream=True, agent=runner is not None,
                    citations=len(ans_obj.citations), latency_ms=latency_ms,
                    retrieve_ms=tr.get("retrieve_ms"), top_score=(tr.get("top_scores") or [None])[0],
                    resolved_question=question if conv is not None else None,
                )
                if settings.slow_query_ms > 0 and latency_ms >= settings.slow_query_ms:
                    metrics.inc("slow_queries_total")
                    log_event(logger, 30, "慢查询", question=question[:120], latency_ms=latency_ms, stream=True)
            yield _sse("[DONE]")
        finally:
            if done is None:
                metrics.inc("sse_incomplete_total")
                log_event(
                    logger, 30, "SSE 流未正常完成（客户端断开或生成失败）",
                    question=question[:80], latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                )

    @app.post("/query", dependencies=[Depends(require_key)])
    async def query(req: QueryReq):
        raw_q = (req.question or "").strip()
        if not raw_q:
            raise HTTPException(status_code=400, detail="question 不能为空")
        max_chars = max(1, int(settings.query_max_chars or 0))
        if len(raw_q) > max_chars:
            raise HTTPException(status_code=400, detail=f"question 过长（最多 {max_chars} 字）")
        try:
            engine = get_engine()
        except EngineUnavailable:
            raise HTTPException(status_code=503, detail="索引不可用，请稍后重试")
        if not engine.chunks:
            raise HTTPException(status_code=503, detail="索引为空，请先导入文档")
        question = raw_q
        conv: Conversation | None = None
        if req.session_id:
            conv = await asyncio.to_thread(_get_session, req.session_id)

            def _resolve() -> str:
                lock = _session_lock(req.session_id)
                with lock:
                    if req.reset:
                        conv.reset()
                    q = conv.resolve(raw_q, engine)
                    conv.last_resolved = q
                    return q

            question = await asyncio.to_thread(_resolve)

        runner = None
        if req.agent:
            try:
                runner = get_agent(engine)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))

        sem = _get_query_sem()
        if sem is not None and not sem.acquire(blocking=False):
            metrics.inc("query_rejected_total")
            raise HTTPException(status_code=429, detail="服务繁忙，请稍后重试", headers={"Retry-After": "1"})
        released = threading.Event()

        def _release() -> None:
            if sem is not None and not released.is_set():
                released.set()
                try:
                    sem.release()
                except ValueError:
                    pass

        try:
            if req.stream:
                gen = _stream_sse(engine, req, question, conv, runner)

                async def body():
                    try:
                        async for chunk in _sse_with_heartbeat(gen, settings.sse_heartbeat_s):
                            yield chunk
                    finally:
                        _release()

                headers = {
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                }
                return StreamingResponse(
                    body(), media_type="text/event-stream", headers=headers, background=BackgroundTask(_release),
                )
            timeout = float(settings.query_timeout_s or 0)
            try:
                if timeout > 0:
                    out = await asyncio.wait_for(
                        asyncio.to_thread(_query_sync, engine, req, question, conv, runner), timeout=timeout,
                    )
                else:
                    out = await asyncio.to_thread(_query_sync, engine, req, question, conv, runner)
            except asyncio.TimeoutError:
                metrics.inc("query_timeouts_total")
                log_event(logger, 30, "查询超时", question=question[:120], timeout_s=timeout)
                raise HTTPException(status_code=504, detail="查询超时，请稍后重试或缩小问题范围")
            return out
        finally:
            if not req.stream:
                _release()

    # ---------- 会话 ----------
    @app.get("/sessions/{session_id}", dependencies=[Depends(require_key)])
    def get_session(session_id: str):
        conv = _get_session(session_id)
        with _session_lock(session_id):
            return {"session_id": session_id, "last_resolved": conv.last_resolved, "turns": conv.history()}

    @app.delete("/sessions/{session_id}", dependencies=[Depends(require_key)])
    def delete_session(session_id: str):
        existed = _drop_session(session_id)
        if not existed:
            raise HTTPException(status_code=404, detail="session not found")
        return {"deleted": session_id}

    # ---------- 导入 ----------
    def _allowed_ingest_exts() -> set[str]:
        return {e.strip().lower() for e in (settings.ingest_allowed_ext or "").split(",") if e.strip()}

    @app.post("/ingest", dependencies=[Depends(require_key)])
    async def ingest(file: UploadFile = File(...)):
        name = Path(file.filename or "upload").name.strip()
        if not name or name in (".", ".."):
            metrics.inc("ingest_rejected_total")
            raise HTTPException(status_code=400, detail="文件名无效")
        ext = Path(name).suffix.lower()
        allowed = _allowed_ingest_exts()
        if allowed and ext not in allowed:
            metrics.inc("ingest_rejected_total")
            raise HTTPException(
                status_code=400,
                detail=f"不支持的文件类型 {ext or '(无后缀)'}，仅支持 {', '.join(sorted(allowed))}",
            )
        try:
            engine = get_engine()
        except EngineUnavailable:
            raise HTTPException(status_code=503, detail="索引不可用，请稍后重试")
        dest = settings.corpus_dir
        dest.mkdir(parents=True, exist_ok=True)
        tmp = dest / f".{name}.{uuid.uuid4().hex[:8]}.uploading"
        limit = max(0, int(settings.ingest_max_bytes or 0))
        size = 0
        try:
            # 流式落盘并限制大小，避免大文件一次性读入内存
            with open(tmp, "wb") as fh:
                while True:
                    chunk = await file.read(1 << 20)
                    if not chunk:
                        break
                    size += len(chunk)
                    if limit and size > limit:
                        metrics.inc("ingest_rejected_total")
                        raise HTTPException(status_code=413, detail=f"文件过大（上限 {limit // (1024 * 1024)} MB）")
                    fh.write(chunk)
            if size == 0:
                metrics.inc("ingest_rejected_total")
                raise HTTPException(status_code=400, detail="上传文件为空")
            final = dest / name

            def _do_ingest():
                # 同步解析 / 建索引 / 原子保存放到线程池，避免阻塞事件循环；加锁防并发写索引
                with _ingest_lock:
                    backup = None
                    if final.exists():
                        backup = final.with_name(f".{final.name}.{uuid.uuid4().hex[:8]}.bak")
                        os.replace(final, backup)
                    os.replace(tmp, final)
                    try:
                        chunks = engine.ingest_file(final)
                    except Exception:
                        try:
                            final.unlink(missing_ok=True)
                        except OSError:
                            pass
                        if backup is not None:
                            try:
                                os.replace(backup, final)
                            except OSError:
                                pass
                        raise
                    if backup is not None:
                        try:
                            backup.unlink(missing_ok=True)
                        except OSError:
                            pass
                    try:
                        engine.save_index()
                    except Exception as exc:
                        metrics.inc("ingest_failures_total")
                        log_event(logger, 40, "索引保存失败", error=repr(exc), exc_info=True)
                        raise HTTPException(status_code=500, detail="索引保存失败，请稍后重试") from exc
                    return chunks

            try:
                chunks = await asyncio.to_thread(_do_ingest)
            except HTTPException:
                raise
            except Exception as exc:
                metrics.inc("ingest_failures_total")
                log_event(logger, 40, "文件导入失败", source=name, error=repr(exc), exc_info=True)
                raise HTTPException(status_code=400, detail="文件解析失败，请确认是有效的 PDF/Markdown 年报文件")
            log_event(logger, 20, "ingest", source=name, chunks=len(chunks), bytes=size)
            return {"source": name, "chunks": len(chunks)}
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    return app


app = None
try:
    app = create_app()
except ImportError:
    # 未安装 fastapi 时仍可导入包，调用 API 会给出明确提示
    pass
