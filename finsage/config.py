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

    bm25_weight: float = field(default_factory=lambda: _float("BM25_WEIGHT", 0.5))
    vector_weight: float = field(default_factory=lambda: _float("VECTOR_WEIGHT", 0.5))
    rrf_k: int = field(default_factory=lambda: _int("RRF_K", 60))
    top_k: int = field(default_factory=lambda: _int("TOP_K", 8))
    citation_min_score: float = field(default_factory=lambda: _float("CITATION_MIN_SCORE", 0.0))

    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: _int("API_PORT", 8000))

    corpus_dir: Path = field(default_factory=lambda: Path(os.getenv("CORPUS_DIR", "./corpus")))
    index_path: Path = field(default_factory=lambda: Path(os.getenv("INDEX_PATH", "./index/store.json")))

    @property
    def llm_enabled(self) -> bool:
        return bool(self.openai_api_key.strip())


settings = Settings()
