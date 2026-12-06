"""SYNTHETIC test fixture - NOT real data.

Builds a tiny CSV with the official dataset's column layout (from the challenge
brief's data dictionary) so the router can be unit-tested without the real
master_environmental_dataset.csv. Every number here is made up for tests only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LENGTHS = {"Short": 300, "Medium": 1000, "Long": 1500, "Extra Long": 2000}

# name, api_id, company, size, intelligence, coding, math, ttft, tps, energy_per_1k_tokens_wh
MODELS = [
    ("Tiny-1", "tiny-1", "AlphaAI", "Nano", 20, 0.20, 0.30, 0.4, 250, 0.4),
    ("Small-2", "small-2", "AlphaAI", "Small", 35, 0.35, 0.45, 0.6, 180, 1.0),
    ("Mid-3", "mid-3", "BetaLabs", "Medium", 50, 0.55, 0.60, 0.9, 120, 3.0),
    ("Coder-4", "coder-4", "BetaLabs", "Medium", 48, 0.75, 0.50, 1.0, 110, 3.5),
    ("Big-5", "big-5", "GammaCorp", "Large", 65, 0.70, 0.85, 8.0, 60, 12.0),
    ("Huge-6 (Reasoning)", "huge-6", "GammaCorp", "Large", 72, 0.80, 0.95, 40.0, 45, 25.0),
    ("NoBench-7", "nobench-7", "DeltaAI", "Small", None, None, None, 0.5, 200, 1.2),  # excluded: no quality data
    ("NoEnergy-8", "noenergy-8", "DeltaAI", "Small", 40, 0.4, 0.4, 0.5, 200, None),  # excluded: no energy
]


def make_rows(dates=("2026-11-16", "2026-11-17", "2026-11-18"), perf_col="First AnswerToken (s)") -> pd.DataFrame:
    rows = []
    for d in dates:
        for name, api, comp, size, ii, cod, mth, ttft, tps, e1k in MODELS:
            for length, qlen in LENGTHS.items():
                energy = None if e1k is None else e1k * qlen / 1000
                carbon = None if energy is None else energy * 0.35
                site = None if energy is None else energy * 0.27
                source = None if energy is None else energy * 3.1
                rows.append({
                    "SnapshotDate": d, "Model": name, "API ID": api, "Company": comp, "Size": size,
                    "Hardware": "DGX H200/H100", "Host": "Azure", "ContextWindow": "128k",
                    "length": length, "Query Length": qlen,
                    "Artificial Analysis Intelligence Index": ii,
                    "LiveCodeBench": cod, "SciCode": None if cod is None else cod * 0.8, "HumanEval": None,
                    "AIME 2025": mth, "Math 500": None if mth is None else min(1.0, mth + 0.1),
                    "GPQA Diamond": None if ii is None else ii / 100, "IFBench": None if ii is None else ii / 120,
                    "AA-LCR": None, "Chatbot Arena": None,
                    perf_col: ttft, "MedianFirst Chunk (s)": ttft, "MedianTokens/s": tps,
                    "Mean Combined Energy (Wh)": energy, "Std Combined Energy (Wh)": None if energy is None else energy * 0.4,
                    "Mean Combined Carbon (gCO2e)": carbon,
                    "Mean Combined Water (Site, mL)": site, "Mean Combined Water (Source, mL)": source,
                    "Mean Combined Water (Site & Source, mL)": None if energy is None else site + source,
                })
    return pd.DataFrame(rows).replace({None: np.nan})


def write_sample(path: Path, **kw) -> Path:
    make_rows(**kw).to_csv(path, index=False)
    return path
