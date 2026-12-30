"""配置管理：从 .env 读取，带合理默认值，无 Key 也能运行核心功能。"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _load_dotenv() -> None:
    """轻量加载 .env，避免强依赖 python-dotenv。"""
    env_path = Path.cwd() / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv()


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


DEFAULT_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_LLM_MODEL = "qwen-plus"
DEFAULT_LLM_SETTINGS_PATH = "./data/llm_settings.json"


@dataclass
class Settings:
    # LLM（OpenAI 兼容端点）：优先读 LLM_API_KEY / LLM_BASE_URL，兼容旧的 OPENAI_API_KEY / OPENAI_API_BASE
    llm_api_key: str = field(default_factory=lambda: (os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip())
    llm_base_url: str = field(default_factory=lambda: (os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE") or DEFAULT_LLM_BASE_URL).strip())
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL))
    # 网页端开关：None=跟随 Key 是否存在；True/False=显式启用/停用（持久化在 data/llm_settings.json）
    llm_enabled_override: bool | None = None
    llm_temperature: float = field(default_factory=lambda: _float("LLM_TEMPERATURE", 0.0))
    llm_timeout: float = field(default_factory=lambda: _float("LLM_TIMEOUT", 60.0))
    # LLM 稳定性：可重试错误（429/5xx/超时/连接）最多重试次数与退避基数（秒）；连续失败达到阈值后熔断冷却
    llm_max_retries: int = field(default_factory=lambda: _int("LLM_MAX_RETRIES", 2))
    llm_retry_backoff: float = field(default_factory=lambda: _float("LLM_RETRY_BACKOFF", 0.5))
    llm_circuit_threshold: int = field(default_factory=lambda: _int("LLM_CIRCUIT_THRESHOLD", 5))
    llm_circuit_cooldown: float = field(default_factory=lambda: _float("LLM_CIRCUIT_COOLDOWN", 30.0))
    # 流式：首 token 与整体时长上限（秒，0 = 不限制）；超时按中断处理并降级为抽取式
    llm_stream_first_token_timeout: float = field(default_factory=lambda: _float("LLM_STREAM_FIRST_TOKEN_TIMEOUT", 30.0))
    llm_stream_total_timeout: float = field(default_factory=lambda: _float("LLM_STREAM_TOTAL_TIMEOUT", 120.0))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-v3"))

    # 向量通道：auto（有 Key 走 api，否则 hash）/ hash / bge（本地中文语义模型）/ api
    embedding_backend: str = field(default_factory=lambda: os.getenv("EMBEDDING_BACKEND", "auto").strip().lower())
    bge_embedding_model: str = field(default_factory=lambda: os.getenv("BGE_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"))
    # 精排通道：rule（规则精排）/ bge（本地 BGE-Reranker）/ none（不做精排）
    reranker: str = field(default_factory=lambda: os.getenv("RERANKER", "rule").strip().lower())
    bge_reranker_model: str = field(default_factory=lambda: os.getenv("BGE_RERANKER_MODEL", "BAAI/bge-reranker-base"))

    bm25_weight: float = field(default_factory=lambda: _float("BM25_WEIGHT", 0.5))
    vector_weight: float = field(default_factory=lambda: _float("VECTOR_WEIGHT", 0.5))
    rrf_k: int = field(default_factory=lambda: _int("RRF_K", 60))
    top_k: int = field(default_factory=lambda: _int("TOP_K", 8))
    citation_min_score: float = field(default_factory=lambda: _float("CITATION_MIN_SCORE", 0.0))
    # 拒答阈值：问题内容词（按 IDF 加权）在 top 召回切片中的覆盖率低于阈值时拒答。
    # 数值类问题查表/计算失败后按更严格的阈值判定；事实类问题用一般阈值。
    abstain_min_coverage: float = field(default_factory=lambda: _float("ABSTAIN_MIN_COVERAGE", 0.35))
    abstain_min_coverage_numeric: float = field(default_factory=lambda: _float("ABSTAIN_MIN_COVERAGE_NUMERIC", 0.55))
    # Agentic RAG：最多执行几轮工具调用（达到上限后再让模型做一次无工具总结）；是否并行执行同轮多个工具调用
    agent_max_rounds: int = field(default_factory=lambda: _int("AGENT_MAX_ROUNDS", 3))
    agent_parallel_tools: bool = field(
        default_factory=lambda: os.getenv("AGENT_PARALLEL_TOOLS", "1").strip().lower() not in ("0", "false", "no", "off")
    )
    # 多轮上下文压缩：历史工具结果总字符数超过预算时，把更早轮次的工具结果压成一行摘要（0 = 关闭）
    agent_history_budget: int = field(default_factory=lambda: _int("AGENT_HISTORY_BUDGET", 1500))
    # 工具结果缓存条数：确定性工具在同一索引上结果可复用（LRU，0 = 关闭）；TTL 秒数（0 = 永不过期）
    agent_cache_size: int = field(default_factory=lambda: _int("AGENT_CACHE_SIZE", 128))
    agent_cache_ttl: float = field(default_factory=lambda: _float("AGENT_CACHE_TTL", 300.0))
    # 扫描件 OCR 兜底：none（只检测并记录疑似扫描页）/ tesseract（需 pip install pytesseract + 系统 tesseract）
    ocr_backend: str = field(default_factory=lambda: os.getenv("OCR_BACKEND", "none").strip().lower())
    ocr_lang: str = field(default_factory=lambda: os.getenv("OCR_LANG", "chi_sim+eng"))
    ocr_min_chars: int = field(default_factory=lambda: _int("OCR_MIN_CHARS", 20))

    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: _int("API_PORT", 8000))
    # 运维：可选 API Key 鉴权（空 = 不鉴权）；可选 SQLite 会话持久化（空 = 纯内存 LRU）
    api_key: str = field(default_factory=lambda: os.getenv("FINSAGE_API_KEY", "").strip())
    session_db: str = field(default_factory=lambda: os.getenv("FINSAGE_SESSION_DB", "").strip())
    # 会话持久化保留天数（0 = 不清理）
    session_ttl_days: float = field(default_factory=lambda: _float("FINSAGE_SESSION_TTL_DAYS", 30.0))

    # 请求保护：问题最大字数、并发查询上限（超出返回 429）、单次查询超时秒数（0 = 不限制）、慢查询日志阈值
    query_max_chars: int = field(default_factory=lambda: _int("QUERY_MAX_CHARS", 2000))
    query_max_concurrency: int = field(default_factory=lambda: _int("QUERY_MAX_CONCURRENCY", 8))
    query_timeout_s: float = field(default_factory=lambda: _float("QUERY_TIMEOUT_S", 30.0))
    slow_query_ms: float = field(default_factory=lambda: _float("SLOW_QUERY_MS", 2000.0))
    # SSE 心跳间隔（秒，0 = 关闭）：LLM 首 token 前可能长时间静默，定期发注释帧保活
    sse_heartbeat_s: float = field(default_factory=lambda: _float("SSE_HEARTBEAT_S", 15.0))
    # 上传限制：单文件最大字节数与允许的后缀
    ingest_max_bytes: int = field(default_factory=lambda: _int("INGEST_MAX_BYTES", 50 * 1024 * 1024))
    ingest_allowed_ext: str = field(default_factory=lambda: os.getenv("INGEST_ALLOWED_EXT", ".pdf,.md,.markdown,.txt"))

    corpus_dir: Path = field(default_factory=lambda: Path(os.getenv("CORPUS_DIR", "./corpus")))
    index_path: Path = field(default_factory=lambda: Path(os.getenv("INDEX_PATH", "./index/store.json")))

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key) and self.llm_enabled_override is not False

    # 兼容旧字段名
    @property
    def openai_api_key(self) -> str:
        return self.llm_api_key

    @property
    def openai_api_base(self) -> str:
        return self.llm_base_url


@dataclass
class LLMConfig:
    """LLM 连接配置；字段为 None 时跟随 settings（即环境变量 / .env）。"""

    api_key: str | None = None      # 对应 LLM_API_KEY
    base_url: str | None = None     # 对应 LLM_BASE_URL（OpenAI 兼容端点）
    model: str | None = None        # 对应 LLM_MODEL
    temperature: float | None = None
    timeout: float | None = None

    def resolved(self) -> "LLMConfig":
        return LLMConfig(
            api_key=(self.api_key if self.api_key is not None else settings.llm_api_key).strip(),
            base_url=(self.base_url or settings.llm_base_url).strip(),
            model=self.model or settings.llm_model,
            temperature=settings.llm_temperature if self.temperature is None else self.temperature,
            timeout=settings.llm_timeout if self.timeout is None else self.timeout,
        )

    @property
    def enabled(self) -> bool:
        return bool(self.resolved().api_key)


@dataclass
class RetrievalConfig:
    """检索链路配置，便于做消融实验；字段为 None 时跟随 settings。"""

    use_bm25: bool = True
    use_vector: bool = True
    embedding_backend: str | None = None   # None → settings.embedding_backend
    reranker: str | None = None            # None → settings.reranker；"none" 表示不做精排
    top_k: int | None = None
    rrf_k: int | None = None


def llm_settings_path() -> Path:
    """网页端保存的 LLM 设置文件路径（可用 FINSAGE_LLM_SETTINGS 覆盖，默认 data/llm_settings.json）。"""
    return Path(os.getenv("FINSAGE_LLM_SETTINGS", DEFAULT_LLM_SETTINGS_PATH))


def mask_api_key(key: str) -> str:
    """脱敏显示 API Key：只保留前 4 位与后 4 位，绝不把明文回传给前端。"""
    key = (key or "").strip()
    if not key:
        return ""
    if len(key) <= 8:
        return "****"
    return f"{key[:4]}****{key[-4:]}"


def load_persisted_llm_settings() -> dict[str, Any]:
    """读取网页端保存的 LLM 设置（文件不存在或损坏时返回空字典）。"""
    path = llm_settings_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - 配置损坏时回退到环境变量
        return {}
    return data if isinstance(data, dict) else {}


def save_persisted_llm_settings() -> Path:
    """把当前 settings 里的 LLM 配置写入 data/llm_settings.json（仅这四项，不含其他配置）。"""
    path = llm_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "enabled": settings.llm_enabled,
        "api_key": settings.llm_api_key,
        "base_url": settings.llm_base_url,
        "model": settings.llm_model,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:  # Windows 等平台可能不支持，忽略
        pass
    return path


def public_llm_settings() -> dict[str, Any]:
    """给前端/接口的 LLM 配置视图：不含明文 Key，只给掩码。"""
    return {
        "enabled": settings.llm_enabled,
        "configured": bool(settings.llm_api_key),
        "api_key_masked": mask_api_key(settings.llm_api_key),
        "base_url": settings.llm_base_url,
        "model": settings.llm_model,
        "defaults": {"base_url": DEFAULT_LLM_BASE_URL, "model": DEFAULT_LLM_MODEL},
    }


def update_llm_settings(
    *,
    enabled: bool,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    clear_api_key: bool = False,
) -> dict[str, Any]:
    """网页端修改 LLM 配置：校验 → 更新全局 settings → 持久化；返回公开视图。

    api_key 为 None/空串表示保留已保存的 Key；clear_api_key=True 清空 Key。
    """
    new_key = "" if clear_api_key else ((api_key or "").strip() or settings.llm_api_key)
    new_base = (base_url.strip() if base_url is not None else settings.llm_base_url).strip().rstrip("/")
    if not new_base:
        new_base = DEFAULT_LLM_BASE_URL
    if not (new_base.startswith("http://") or new_base.startswith("https://")):
        raise ValueError("Base URL 需以 http:// 或 https:// 开头")
    new_model = ((model or "").strip() or settings.llm_model).strip() or DEFAULT_LLM_MODEL
    if enabled and not new_key:
        raise ValueError("启用 LLM 需要先填写 API Key")
    settings.llm_api_key = new_key
    settings.llm_base_url = new_base
    settings.llm_model = new_model
    settings.llm_enabled_override = bool(enabled)
    save_persisted_llm_settings()
    return public_llm_settings()


def _apply_persisted_llm_settings(target: Settings) -> None:
    """启动时用网页端保存的设置覆盖环境变量（文件存在才生效）。"""
    data = load_persisted_llm_settings()
    if not data:
        return
    if isinstance(data.get("api_key"), str):
        target.llm_api_key = data["api_key"].strip()
    if isinstance(data.get("base_url"), str) and data["base_url"].strip():
        target.llm_base_url = data["base_url"].strip()
    if isinstance(data.get("model"), str) and data["model"].strip():
        target.llm_model = data["model"].strip()
    if isinstance(data.get("enabled"), bool):
        target.llm_enabled_override = data["enabled"]


settings = Settings()
_apply_persisted_llm_settings(settings)
