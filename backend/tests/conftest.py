"""Test setup: every test runs against a temporary DB and the SYNTHETIC sample dataset
(backend/tests/fixtures/sample_dataset.py). Set MINDSHIFT_REAL_DATASET to a real CSV
path to also run the integration tests in test_real_dataset.py."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    from backend.tests.fixtures.sample_dataset import write_sample

    csv = write_sample(tmp_path / "sample.csv")
    monkeypatch.setenv("DATASET_PATH", str(csv))
    monkeypatch.setenv("PROCESSED_DIR", str(tmp_path / "processed"))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    for var in ("HELPER_MODEL", "JUDGE_MODEL", "EMBEDDING_MODEL", "ROUTER_MODEL_MAP", "ENABLE_EXECUTION",
                "ROUTER_FALLBACK_MODEL", "ROUTER_ALLOW_EQUIVALENTS", "ROUTER_AUTO_MAP", "MAX_SNAPSHOT_AGE_DAYS",
                "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "XAI_API_KEY", "DEEPSEEK_API_KEY",
                "MISTRAL_API_KEY", "GROQ_API_KEY", "AWS_ACCESS_KEY_ID"):
        monkeypatch.delenv(var, raising=False)
    from backend.api.dependencies import reset_dependencies
    from backend.components.llm_router import dataset
    from backend.components.prompt_reorganizer import pipeline
    from backend.core.config import get_settings

    get_settings.cache_clear()
    dataset.clear_cache()
    pipeline._cache.clear()
    reset_dependencies()
    yield tmp_path
    get_settings.cache_clear()
    reset_dependencies()
