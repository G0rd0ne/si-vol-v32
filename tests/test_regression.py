"""Structural regression test: pipeline output structure validation.

Uses monkeypatch isolation (same pattern as test_runner_integration.py from Chunk 7).
Verifies pipeline output has correct top-level keys and structural invariants.

v.3.2: Removed golden fixture (v2.6.0) comparisons — now we have our own v3.2 JSON.
       Kept structural tests that don't depend on external reference data.
"""
from __future__ import annotations

"""v.3.2"""

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from si_vol import SCHEMA_VERSION, ENGINE_VERSION
from si_vol.config import ContractMeta, PipelineConfig
from si_vol.pipeline.runner import run_pipeline
from tests._regression_helpers import EXPECTED_17_TOP_LEVEL_KEYS


def _make_synthetic_ohlcv(n: int, seed: int = 42, start: str = "2025-06-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prices = 85000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({
        "date": pd.date_range(start, periods=n),
        "open": prices * (1 + rng.normal(0, 0.002, n)),
        "high": prices * (1 + np.abs(rng.normal(0, 0.005, n))),
        "low": prices * (1 - np.abs(rng.normal(0, 0.005, n))),
        "close": prices,
        "volume": rng.integers(500, 2000, n).astype(float),
    })


@pytest.fixture
def synthetic_pipeline_data():
    contracts = {
        "F0": ContractMeta(ticker="SiH6", expiry=date(2026, 3, 19)),
        "F1": ContractMeta(ticker="SiM6", expiry=date(2026, 6, 18)),
        "F2": ContractMeta(ticker="SiU6", expiry=date(2026, 9, 17)),
    }
    f0_df = _make_synthetic_ohlcv(300, seed=10, start="2025-05-20")
    f1_df = _make_synthetic_ohlcv(400, seed=42, start="2025-03-01")
    f2_df = _make_synthetic_ohlcv(400, seed=43, start="2025-03-01")
    ohlcv = {"F0": f0_df, "F1": f1_df, "F2": f2_df}
    expired_ohlcv = {
        "F0": f0_df,
        "F-1": _make_synthetic_ohlcv(200, seed=20, start="2025-01-01"),
        "F-2": _make_synthetic_ohlcv(200, seed=21, start="2024-10-01"),
        "F-3": _make_synthetic_ohlcv(200, seed=22, start="2024-07-01"),
    }
    contracts["F-1"] = ContractMeta(ticker="SiZ5", expiry=date(2025, 12, 18))
    contracts["F-2"] = ContractMeta(ticker="SiU5", expiry=date(2025, 9, 18))
    contracts["F-3"] = ContractMeta(ticker="SiM5", expiry=date(2025, 6, 19))
    return contracts, ohlcv, expired_ohlcv


@pytest.fixture
def patched_runner(monkeypatch, synthetic_pipeline_data):
    contracts, ohlcv, expired_ohlcv = synthetic_pipeline_data
    monkeypatch.setattr("si_vol.pipeline.runner.identify_contracts", lambda *a, **k: contracts)
    monkeypatch.setattr("si_vol.pipeline.runner.load_all_candles", lambda *a, **k: (ohlcv, expired_ohlcv))
    return contracts, ohlcv, expired_ohlcv


@pytest.fixture
def pipeline_output(patched_runner, tmp_path):
    """Runs pipeline once, returns output dict for downstream tests."""
    cfg = PipelineConfig()
    cfg.out_dir = tmp_path
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=ZoneInfo(cfg.timezone))
    return run_pipeline(cfg=cfg, now=fixed_now)


def test_pipeline_output_has_all_17_top_level_keys(pipeline_output):
    assert set(pipeline_output.keys()) == EXPECTED_17_TOP_LEVEL_KEYS


def test_meta_invariants(pipeline_output):
    meta = pipeline_output["meta"]
    assert meta["schema_version"] == SCHEMA_VERSION
    assert meta["engine_version"] == ENGINE_VERSION
    assert meta["timezone"] == "Europe/Moscow"
    assert meta["query_date"] == "2026-04-16"


def test_data_quality_warnings_structure(pipeline_output):
    warnings = pipeline_output["data_quality"]["warnings"]
    assert isinstance(warnings, list)
    for w in warnings:
        assert isinstance(w, dict)
        assert "code" in w
        assert "severity" in w
        assert "message" in w
        assert isinstance(w["code"], str)
        assert w["severity"] in ("critical", "warning", "info")
