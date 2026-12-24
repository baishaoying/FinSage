"""配置管理：从 .env 读取，带合理默认值，无 Key 也能运行核心功能。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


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


@dataclass
class Settings:
    # LLM（OpenAI 兼容端点）：优先读 LLM_API_KEY / LLM_BASE_URL，兼容旧的 OPENAI_API_KEY / OPENAI_API_BASE
    llm_api_key: str = field(default_factory=lambda: (os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip())
    llm_base_url: str = field(default_factory=lambda: (os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE") or DEFAULT_LLM_BASE_URL).strip())
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "qwen-plus"))
    llm_temperature: float = field(default_factory=lambda: _float("LLM_TEMPERATURE", 0.0))
    llm_timeout: float = field(default_factory=lambda: _float("LLM_TIMEOUT", 60.0))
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
    # 工具结果缓存条数：确定性工具在同一索引上结果可复用（LRU，0 = 关闭）
    agent_cache_size: int = field(default_factory=lambda: _int("AGENT_CACHE_SIZE", 128))
    # 扫描件 OCR 兜底：none（只检测并记录疑似扫描页）/ tesseract（需 pip install pytesseract + 系统 tesseract）
    ocr_backend: str = field(default_factory=lambda: os.getenv("OCR_BACKEND", "none").strip().lower())
    ocr_lang: str = field(default_factory=lambda: os.getenv("OCR_LANG", "chi_sim+eng"))
    ocr_min_chars: int = field(default_factory=lambda: _int("OCR_MIN_CHARS", 20))

    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: _int("API_PORT", 8000))
    # 运维：可选 API Key 鉴权（空 = 不鉴权）；可选 SQLite 会话持久化（空 = 纯内存 LRU）
    api_key: str = field(default_factory=lambda: os.getenv("FINSAGE_API_KEY", "").strip())
    session_db: str = field(default_factory=lambda: os.getenv("FINSAGE_SESSION_DB", "").strip())

    corpus_dir: Path = field(default_factory=lambda: Path(os.getenv("CORPUS_DIR", "./corpus")))
    index_path: Path = field(default_factory=lambda: Path(os.getenv("INDEX_PATH", "./index/store.json")))

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key)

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


settings = Settings()
