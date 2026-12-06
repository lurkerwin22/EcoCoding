"""Global monitoring: every pipeline run is logged to SQLite for analytics.

Prompt text is NOT stored unless STORE_PROMPT_TEXT=true (only a SHA-256 hash).
Optional tracing: if LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY are set, LiteLLM's
Langfuse callback is enabled (requires `pip install langfuse`). OpenLIT can be
enabled the same way with OPENLIT_ENABLED=true (requires `pip install openlit`).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from backend.core.config import get_settings
from backend.core.logging import get_logger

log = get_logger("monitoring")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, kind TEXT, conversation_id TEXT,
  prompt_hash TEXT, prompt_text TEXT,
  original_tokens INTEGER, optimized_tokens INTEGER, token_reduction_pct REAL,
  context_baseline_tokens INTEGER, context_optimized_tokens INTEGER,
  output_length TEXT, selected_model TEXT, baseline_model TEXT, executed_model TEXT, execution_status TEXT,
  attempts INTEGER, quality_score REAL,
  energy_wh REAL, carbon_g REAL, water_ml REAL,
  baseline_energy_wh REAL, baseline_carbon_g REAL, baseline_water_ml REAL,
  latency_s REAL, payload TEXT);
"""


class Metrics:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with sqlite3.connect(self.db_path) as c:
            c.executescript(_SCHEMA)

    def record(self, kind: str, prompt: str, data: dict) -> int:
        s = get_settings()
        row = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kind": kind,
            "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest() if prompt else None,
            "prompt_text": prompt if s.store_prompt_text else None, **data,
        }
        if "payload" in row and not isinstance(row["payload"], str):
            row["payload"] = json.dumps(row["payload"], default=str)
        cols = ", ".join(row)
        with self._lock, sqlite3.connect(self.db_path) as c:
            cur = c.execute(f"INSERT INTO runs ({cols}) VALUES ({', '.join('?' * len(row))})", list(row.values()))
            return int(cur.lastrowid)

    def history(self, limit: int = 50) -> list[dict]:
        with sqlite3.connect(self.db_path) as c:
            c.row_factory = sqlite3.Row
            rows = c.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d.pop("payload", None)
            out.append(d)
        return out

    def overview(self) -> dict:
        with sqlite3.connect(self.db_path) as c:
            c.row_factory = sqlite3.Row
            r = c.execute("""
              SELECT COUNT(*) n,
                SUM(original_tokens) orig, SUM(optimized_tokens) opt, AVG(token_reduction_pct) avg_red,
                SUM(context_baseline_tokens) cb, SUM(context_optimized_tokens) co,
                SUM(energy_wh) e, SUM(baseline_energy_wh) be, SUM(carbon_g) cg, SUM(baseline_carbon_g) bcg,
                SUM(water_ml) w, SUM(baseline_water_ml) bw, AVG(quality_score) q
              FROM runs WHERE kind='pipeline'""").fetchone()
            models = c.execute("""SELECT selected_model, COUNT(*) n FROM runs WHERE kind='pipeline'
                                  GROUP BY selected_model ORDER BY n DESC LIMIT 10""").fetchall()

        def pct(b, o):
            return round((b - o) / b * 100, 2) if b and o is not None else None

        return {
            "runs": r["n"],
            "prompt_tokens": {"original": r["orig"], "optimized": r["opt"], "saving_pct": pct(r["orig"], r["opt"]),
                              "avg_reduction_pct_per_run": round(r["avg_red"], 2) if r["avg_red"] is not None else None},
            "context_tokens": {"baseline": r["cb"], "optimized": r["co"], "saving_pct": pct(r["cb"], r["co"])},
            "estimated_impact": {
                "basis": "dataset_estimate (sum over runs)",
                "energy_wh": {"optimized": r["e"], "baseline": r["be"], "saving_pct": pct(r["be"], r["e"])},
                "carbon_gco2e": {"optimized": r["cg"], "baseline": r["bcg"], "saving_pct": pct(r["bcg"], r["cg"])},
                "water_total_ml": {"optimized": r["w"], "baseline": r["bw"], "saving_pct": pct(r["bw"], r["w"])},
            },
            "avg_answer_quality": r["q"],
            "model_usage": [dict(m) for m in models],
        }


def setup_tracing() -> list[str]:
    enabled = []
    try:
        import litellm
    except ImportError:  # pragma: no cover
        return enabled
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        litellm.success_callback = list(set(litellm.success_callback + ["langfuse"]))
        litellm.failure_callback = list(set(litellm.failure_callback + ["langfuse"]))
        enabled.append("langfuse")
    if os.getenv("OPENLIT_ENABLED", "").lower() in {"1", "true", "yes"}:
        try:
            import openlit

            openlit.init()
            enabled.append("openlit")
        except Exception as exc:
            log.warning("OpenLIT requested but not available: %s", type(exc).__name__)
    return enabled
