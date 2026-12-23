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


@dataclass
class Settings:
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_api_base: str = field(default_factory=lambda: os.getenv("OPENAI_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "qwen-plus"))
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

    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: _int("API_PORT", 8000))

    corpus_dir: Path = field(default_factory=lambda: Path(os.getenv("CORPUS_DIR", "./corpus")))
    index_path: Path = field(default_factory=lambda: Path(os.getenv("INDEX_PATH", "./index/store.json")))

    @property
    def llm_enabled(self) -> bool:
        return bool(self.openai_api_key.strip())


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
