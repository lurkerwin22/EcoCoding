"""Integration tests against the REAL dataset. Skipped unless MINDSHIFT_REAL_DATASET points to the CSV."""
import os

import pytest

REAL = os.getenv("MINDSHIFT_REAL_DATASET")
pytestmark = pytest.mark.skipif(not REAL or not os.path.exists(REAL), reason="set MINDSHIFT_REAL_DATASET to run")


@pytest.fixture
def real(monkeypatch):
    monkeypatch.setenv("DATASET_PATH", REAL)
    from backend.components.llm_router.dataset import clear_cache
    from backend.core.config import get_settings
    get_settings.cache_clear(); clear_cache()


def test_real_columns_resolve(real):
    from backend.components.llm_router.dataset import column_report, load_table
    t = load_table()
    rep = column_report(t)
    assert not rep["identification"]["missing"] or set(rep["identification"]["missing"]) <= {"query_length"}
    assert "mean_combined_energy_wh" in rep["environment"]["resolved"]
    assert "ttft_s" in rep["performance"]["resolved"] and "median_tokens_per_s" in rep["performance"]["resolved"]
    assert t.df["model"].nunique() > 50


@pytest.mark.parametrize("length", ["short", "medium", "long", "extra_long"])
def test_real_routing(real, length):
    from backend.components.llm_router.router import route
    r = route("Write a Python function that parses a CSV and computes averages per column.", output_length=length)
    assert r.selection.selected_model["api_id"]
    assert r.impact["selected_model_per_query"]["energy_wh"] is not None
