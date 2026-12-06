"""Application configuration, read from environment variables (and an optional .env file).

Every tunable lives here so modules never read os.environ directly.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

try:  # python-dotenv is optional at runtime
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _bool(name: str, default: bool) -> bool:
    return str(_env(name, str(default))).lower() in {"1", "true", "yes", "on"}


def _json(name: str, default: dict) -> dict:
    raw = _env(name)
    if not raw:
        return dict(default)
    return json.loads(raw)


@dataclass(frozen=True)
class Settings:
    app_name: str = "MindShift 3.0 Backend"
    api_prefix: str = "/api/v1"

    # ---- Paths ----
    dataset_path: Path = field(default_factory=lambda: Path(_env("DATASET_PATH", str(BACKEND_DIR / "data" / "master_environmental_dataset.csv"))))
    processed_dir: Path = field(default_factory=lambda: Path(_env("PROCESSED_DIR", str(BACKEND_DIR / "data" / "processed"))))
    db_path: Path = field(default_factory=lambda: Path(_env("DB_PATH", str(BACKEND_DIR / "data" / "processed" / "mindshift.db"))))

    # ---- Helper LLM (prompt extraction, summarisation, judging) via LiteLLM ----
    # Empty = no helper LLM: every component falls back to deterministic Python.
    helper_model: str = field(default_factory=lambda: _env("HELPER_MODEL", "") or "")
    judge_model: str = field(default_factory=lambda: _env("JUDGE_MODEL", "") or "")
    llm_timeout_s: float = field(default_factory=lambda: _float("LLM_TIMEOUT_S", 45.0))

    # ---- Router execution ----
    # When false, the router only selects/estimates and never calls a model.
    enable_execution: bool = field(default_factory=lambda: _bool("ENABLE_EXECUTION", False))
    # Maps dataset "API ID" -> LiteLLM model string, e.g. {"gpt-4o-mini": "openai/gpt-4o-mini"}.
    # Only models listed here are treated as callable.
    model_map: dict = field(default_factory=lambda: _json("ROUTER_MODEL_MAP", {}))
    # Last-resort LiteLLM model (e.g. "groq/openai/gpt-oss-120b") used only when no mapped dataset model
    # works. It is not in the dataset, so its impact is reported as "not estimated".
    # Auto-map dataset models to providers whose API key is set (see components/llm_router/providers.py).
    auto_map: bool = field(default_factory=lambda: _bool("ROUTER_AUTO_MAP", True))
    # Also allow close substitutes (other size/version, moving aliases). Always labelled "equivalent".
    allow_equivalents: bool = field(default_factory=lambda: _bool("ROUTER_ALLOW_EQUIVALENTS", False))
    fallback_model: str = field(default_factory=lambda: _env("ROUTER_FALLBACK_MODEL", "") or "")
    max_escalations: int = field(default_factory=lambda: _int("ROUTER_MAX_ESCALATIONS", 2))
    quality_threshold: float = field(default_factory=lambda: _float("ROUTER_QUALITY_THRESHOLD", 0.6))
    baseline_strategy: str = field(default_factory=lambda: _env("BASELINE_STRATEGY", "max_intelligence") or "max_intelligence")
    max_snapshot_age_days: int = field(default_factory=lambda: _int("MAX_SNAPSHOT_AGE_DAYS", 45))
    recent_snapshots: int = field(default_factory=lambda: _int("DATASET_RECENT_SNAPSHOTS", 7))

    # ---- Context budget (tokens) ----
    context_window: int = field(default_factory=lambda: _int("CONTEXT_WINDOW", 128_000))
    input_budget: int = field(default_factory=lambda: _int("CONTEXT_INPUT_BUDGET", 6_000))
    output_reserve: int = field(default_factory=lambda: _int("CONTEXT_OUTPUT_RESERVE", 2_000))
    keep_recent_turns: int = field(default_factory=lambda: _int("CONTEXT_KEEP_RECENT_TURNS", 4))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "") or "")

    # ---- Uploads ----
    max_upload_mb: float = field(default_factory=lambda: _float("MAX_UPLOAD_MB", 20.0))

    # ---- Security / API ----
    cors_origins: tuple[str, ...] = field(default_factory=lambda: tuple(
        o.strip() for o in (_env("CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000,http://localhost:3000,http://localhost:5173,http://127.0.0.1:5500,null") or "").split(",") if o.strip()
    ))
    store_prompt_text: bool = field(default_factory=lambda: _bool("STORE_PROMPT_TEXT", False))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO") or "INFO")

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def helper_llm_enabled(self) -> bool:
        return bool(self.helper_model)


@lru_cache
def get_settings() -> Settings:
    return Settings()
