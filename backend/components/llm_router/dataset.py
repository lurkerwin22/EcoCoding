"""Loads master_environmental_dataset.csv and builds a per-(model, length) table.

* Column names are resolved by normalised matching (case/space/punctuation-insensitive),
  so small naming differences ("First AnswerToken (s)" vs "First Answer Token (s)") work.
  `column_report()` shows which dataset column was used for each metric, and which are missing.
* Aggregation (documented, configurable with DATASET_RECENT_SNAPSHOTS):
    - performance & environmental metrics: mean over the most recent N snapshots of
      each (model, length category);
    - benchmarks: latest non-missing value per model.
* Values are never invented: missing stays NaN and is reported as missing.
* The processed table is cached in memory and as a pickle in data/processed/, keyed by
  the CSV's size and mtime, so the 60k-row CSV is not re-parsed per request.
"""
from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from backend.core.config import get_settings
from backend.core.exceptions import DatasetUnavailable
from backend.core.logging import get_logger

log = get_logger("router.dataset")

LENGTHS = {"short": 300, "medium": 1000, "long": 1500, "extra_long": 2000}

IDENT = {
    "date": ["SnapshotDate", "Snapshot Date", "Date"],
    "model": ["Model"],
    "api_id": ["API ID", "APIID", "api_id"],
    "company": ["Company", "Provider"],
    "size": ["Size"],
    "hardware": ["Hardware"],
    "host": ["Host"],
    "context_window": ["ContextWindow", "Context Window"],
    "length": ["length", "Length", "Length Category"],
    "query_length": ["Query Length", "QueryLength"],
}

BENCHMARKS = {
    "intelligence_index": ["Artificial Analysis Intelligence Index"],
    "gpqa": ["GPQA Diamond"],
    "hle": ["Humanity's Last Exam", "Humanitys Last Exam"],
    "mmlu_pro": ["MMLU-Pro", "MMLU Pro"],
    "mmmu_pro": ["MMMU-Pro", "MMMU Pro"],
    "critpt": ["CritPt"],
    "livecodebench": ["LiveCodeBench"],
    "scicode": ["SciCode"],
    "humaneval": ["HumanEval"],
    "terminal_bench": ["Terminal-Bench Hard", "Terminal Bench Hard"],
    "tau2_telecom": ["τ²-Bench Telecom", "τ2-Bench Telecom", "tau2-Bench Telecom", "Tau2 Bench Telecom"],
    "apex_agents": ["APEX-Agents-AA", "APEX Agents AA"],
    "gdpval": ["GDPval-AA", "GDPval AA"],
    "aime_2024": ["AIME 2024"],
    "aime_2025": ["AIME 2025"],
    "math_500": ["Math 500", "MATH-500"],
    "ifbench": ["IFBench"],
    "aa_lcr": ["AA-LCR", "AA LCR"],
    "omniscience_accuracy": ["AA-Omniscience Accuracy"],
    "omniscience_non_hallucination": ["AA-Omniscience Non-Hallucination Rate"],
    "omniscience_index": ["Artificial Analysis Omniscience Index", "ArtificialAnalysisOmniscience Index"],
}

PERFORMANCE = {
    "ttft_s": ["First Answer Token (s)", "First AnswerToken (s)", "FirstAnswerToken (s)"],
    "median_first_chunk_s": ["Median First Chunk (s)", "MedianFirst Chunk (s)"],
    "median_tokens_per_s": ["Median Tokens/s", "MedianTokens/s"],
}

ENVIRONMENT = {
    f"{stat}_{scen}_{q}": [f"{stat.title()} {scen.title()} {name}"]
    for stat in ("mean", "std")
    for scen in ("combined", "min", "max")
    for q, name in (
        ("energy_wh", "Energy (Wh)"),
        ("carbon_g", "Carbon (gCO2e)"),
        ("water_site_ml", "Water (Site, mL)"),
        ("water_source_ml", "Water (Source, mL)"),
        ("water_total_ml", "Water (Site & Source, mL)"),
    )
}


def _norm(name: str) -> str:
    name = name.replace("²", "2").replace("τ", "tau").replace("\U0001d70f", "tau")  # τ and mathematical 𝜏
    name = re.sub(r"\s*\([^)]*\)\s*$", lambda m: m.group(0) if re.search(r"\((s|wh|gco2e|ml|.*ml)\)", m.group(0), re.I) else "", name)
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _resolve(columns: list[str], spec: dict[str, list[str]]) -> dict[str, str | None]:
    """Exact normalised match. Descriptive suffixes such as "LiveCodeBench (Coding)" are ignored,
    but unit suffixes such as "(s)", "(Wh)", "(Site, mL)" are kept so they still disambiguate."""
    lookup: dict[str, str] = {}
    for c in columns:
        lookup.setdefault(_norm(c), c)
    return {key: next((lookup[_norm(a)] for a in aliases if _norm(a) in lookup), None) for key, aliases in spec.items()}


def to_number(series: pd.Series) -> pd.Series:
    """Parse dataset numbers: '70%' -> 70, '1,079' -> 1079, '−11' (unicode minus) -> -11, '--' -> NaN."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    s = series.astype("string").str.strip()
    s = s.str.replace("\u2212", "-", regex=False).str.replace(",", "", regex=False).str.rstrip("%")
    return pd.to_numeric(s.replace({"--": None, "": None, "n/a": None}), errors="coerce").astype(float)


def parse_dates(series: pd.Series) -> pd.Series:
    out = pd.to_datetime(series, format="%m/%d/%Y", errors="coerce")
    if out.isna().mean() > 0.5:  # not M/D/YYYY: let pandas infer (e.g. ISO dates)
        out = pd.to_datetime(series, errors="coerce")
    return out


def normalize_length(value) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    v = re.sub(r"[\s-]+", "_", str(value).strip().lower())
    return v if v in LENGTHS else None


@dataclass
class ModelTable:
    df: pd.DataFrame  # one row per (model, length)
    columns: dict[str, dict[str, str | None]]
    source: str
    n_rows_raw: int
    snapshot_range: tuple[str, str]
    benchmark_keys: list[str]

    def for_length(self, length: str) -> pd.DataFrame:
        return self.df[self.df["length"] == length].copy()


_lock = threading.Lock()
_cache: dict[str, ModelTable] = {}


def _fingerprint(path: Path, recent: int) -> str:
    st = path.stat()
    return hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{recent}|v3".encode()).hexdigest()[:16]


def build_table(raw: pd.DataFrame, recent: int, source: str) -> ModelTable:
    cols = list(raw.columns)
    ident = _resolve(cols, IDENT)
    bench = _resolve(cols, BENCHMARKS)
    perf = _resolve(cols, PERFORMANCE)
    env = _resolve(cols, ENVIRONMENT)
    for required in ("model", "length"):
        if ident[required] is None:
            raise DatasetUnavailable(f"Dataset is missing the required '{IDENT[required][0]}' column.")

    df = pd.DataFrame({k: raw[c] for k, c in ident.items() if c})
    for spec in (bench, perf, env):
        for k, c in spec.items():
            df[k] = to_number(raw[c]) if c else np.nan
    df["length"] = df["length"].map(normalize_length)
    df = df[df["length"].notna() & df["model"].notna()]
    df["date"] = parse_dates(df["date"]) if "date" in df else pd.NaT
    df = df.sort_values("date")

    bench_keys = [k for k, c in bench.items() if c]
    # latest non-null benchmark per model
    bench_latest = df.groupby("model")[bench_keys].agg(lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan) \
        if bench_keys else pd.DataFrame(index=df["model"].unique())

    metric_keys = [k for k, c in {**perf, **env}.items() if c]
    recent_rows = df.groupby(["model", "length"], group_keys=False).tail(recent)
    agg = recent_rows.groupby(["model", "length"])[metric_keys].mean() if metric_keys else \
        recent_rows.groupby(["model", "length"]).size().to_frame("n")
    meta_cols = [c for c in ("api_id", "company", "size", "hardware", "host", "context_window") if c in df]
    meta = df.groupby(["model", "length"])[meta_cols + ["date"]].last()
    counts = recent_rows.groupby(["model", "length"]).size().rename("snapshots_used")

    table = agg.join(meta).join(counts).reset_index()
    table = table.merge(bench_latest.reset_index().rename(columns={"index": "model"}), on="model", how="left")
    for k in list(perf) + list(env) + list(bench):
        if k not in table:
            table[k] = np.nan
    dates = df["date"].dropna()
    # Staleness is per MODEL (any length category): length categories were not all
    # sampled over the same period (e.g. Extra Long only Apr-Jul 2026).
    model_last = df.groupby("model")["date"].max()
    table["model_last_seen"] = table["model"].map(model_last)
    table["latest_snapshot"] = table["model_last_seen"].dt.date.astype(str)
    table["length_latest_snapshot"] = table["date"].dt.date.astype(str)
    if len(dates):
        # Models absent from recent snapshots are likely retired or renamed upstream.
        table["days_since_seen"] = (dates.max() - table["model_last_seen"]).dt.days
    rng = (str(dates.min().date()), str(dates.max().date())) if len(dates) else ("unknown", "unknown")
    return ModelTable(table, {"identification": ident, "benchmarks": bench, "performance": perf, "environment": env},
                      source, len(raw), rng, bench_keys)


def load_table(path: Path | None = None, recent: int | None = None) -> ModelTable:
    s = get_settings()
    path = Path(path or s.dataset_path)
    recent = recent or s.recent_snapshots
    if not path.exists():
        raise DatasetUnavailable(
            f"Dataset not found at '{path}'. Place master_environmental_dataset.csv there or set DATASET_PATH.")
    key = _fingerprint(path, recent)
    with _lock:
        if key in _cache:
            return _cache[key]
        pkl = s.processed_dir / f"model_table_{key}.pkl"
        if pkl.exists():
            try:
                table = pd.read_pickle(pkl)
                _cache[key] = table
                return table
            except Exception:  # stale/corrupt cache: rebuild
                pass
        log.info("Parsing dataset %s", path)
        raw = pd.read_csv(path, low_memory=False)
        table = build_table(raw, recent, str(path))
        try:
            s.processed_dir.mkdir(parents=True, exist_ok=True)
            pd.to_pickle(table, pkl)
        except OSError:
            pass
        _cache[key] = table
        return table


def clear_cache() -> None:
    with _lock:
        _cache.clear()


def column_report(table: ModelTable) -> dict:
    out = {}
    for family, mapping in table.columns.items():
        out[family] = {"resolved": {k: v for k, v in mapping.items() if v},
                       "missing": [k for k, v in mapping.items() if not v]}
    return out
