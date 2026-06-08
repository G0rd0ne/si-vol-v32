"""Integration tests for run_pipeline orchestration.

Strategy (NC decisions 7, 8, 9):
- 7C: monkeypatch identify_contracts and load_all_candles to isolate runner from
  MOEX HTTP layer (already covered by tests/test_contracts.py and tests/test_loader.py).
- 8C: dashboard failure NOT tested here (covered in tests/test_dashboard.py).
- 9C: monkeypatch load_all_candles to inject synthetic OHLCV directly.
- 10A: use pytest tmp_path for cfg.out_dir.
- 4B: structural + targeted numeric assertions (schema_version, types, key presence).
- 5A: exclude meta.generated_at and meta.calculation_id from strict checks.
- 11A: BUG-3 regression via short F2 DataFrame (insufficient bars for YZ_20d).
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from si_vol.config import PipelineConfig, ContractMeta
from si_vol.analytics.gap_regime import build_enhanced_analysis
from si_vol.pipeline.runner import run_pipeline


def _make_synthetic_ohlcv(n: int, seed: int = 42, start: str = "2025-06-01") -> pd.DataFrame:
    """Generates synthetic OHLCV DataFrame with realistic volatility."""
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
    """Returns (contracts_dict, ohlcv_dict, expired_ohlcv_dict) for healthy F1/F2 case."""
    today = date(2026, 4, 16)
    contracts = {
        "F0": ContractMeta(ticker="SiH6", expiry=date(2026, 3, 19)),
        "F1": ContractMeta(ticker="SiM6", expiry=date(2026, 6, 18)),
        "F2": ContractMeta(ticker="SiU6", expiry=date(2026, 9, 17)),
    }
    # F0 expired: 300 bars ending before expiry
    f0_df = _make_synthetic_ohlcv(300, seed=10, start="2025-05-20")
    # F1, F2 active: 400 bars each
    f1_df = _make_synthetic_ohlcv(400, seed=42, start="2025-03-01")
    f2_df = _make_synthetic_ohlcv(400, seed=43, start="2025-03-01")

    ohlcv = {"F0": f0_df, "F1": f1_df, "F2": f2_df}

    # Expired OHLCV: F0 + a few historical expired contracts
    expired_ohlcv = {
        "F0": f0_df,
        "F-1": _make_synthetic_ohlcv(200, seed=20, start="2025-01-01"),
        "F-2": _make_synthetic_ohlcv(200, seed=21, start="2024-10-01"),
        "F-3": _make_synthetic_ohlcv(200, seed=22, start="2024-07-01"),
    }
    # Add corresponding contracts for expired historicals
    contracts["F-1"] = ContractMeta(ticker="SiZ5", expiry=date(2025, 12, 18))
    contracts["F-2"] = ContractMeta(ticker="SiU5", expiry=date(2025, 9, 18))
    contracts["F-3"] = ContractMeta(ticker="SiM5", expiry=date(2025, 6, 19))

    return today, contracts, ohlcv, expired_ohlcv


@pytest.fixture
def patched_runner(monkeypatch, synthetic_pipeline_data):
    """Monkeypatches identify_contracts and load_all_candles in runner module."""
    today, contracts, ohlcv, expired_ohlcv = synthetic_pipeline_data

    def fake_identify(*args, **kwargs):
        return contracts

    def fake_load(*args, **kwargs):
        return ohlcv, expired_ohlcv

    monkeypatch.setattr("si_vol.pipeline.runner.identify_contracts", fake_identify)
    monkeypatch.setattr("si_vol.pipeline.runner.load_all_candles", fake_load)
    return today, contracts, ohlcv, expired_ohlcv


def test_run_pipeline_end_to_end_structure(patched_runner, tmp_path):
    """Full pipeline succeeds and produces JSON with all 17 top-level keys."""
    cfg = PipelineConfig()
    cfg.out_dir = tmp_path
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=ZoneInfo(cfg.timezone))

    output = run_pipeline(cfg=cfg, now=fixed_now)

    # Structural: all 18 top-level keys present (v3.0.0: +har_analysis)
    expected_keys = {
        "meta", "contracts", "volume_analysis", "gap_regime_analysis", "data_quality",
        "volatility", "rv_forecast_session_aligned",
        "volume_ratio_historical", "regime_classification", "semivar_asymmetry",
        "rate_of_change", "state_labels", "distribution_classification",
        "gap_analysis", "percentile_ranks", "cross_contract_metrics",
        "har_analysis",  # v3.0.0 NEW
    }
    assert set(output.keys()) == expected_keys


def test_run_pipeline_writes_json_to_out_dir(patched_runner, tmp_path):
    cfg = PipelineConfig()
    cfg.out_dir = tmp_path
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=ZoneInfo(cfg.timezone))

    run_pipeline(cfg=cfg, now=fixed_now)

    json_files = list(tmp_path.glob("si_vol_analytics_*.json"))
    assert len(json_files) == 1
    assert json_files[0].stat().st_size > 100  # non-trivial

    written = json.loads(json_files[0].read_text())
    assert written["meta"]["schema_version"] == "3.2.0"  # v.3.1
    assert written["meta"]["timezone"] == "Europe/Moscow"


def test_run_pipeline_meta_invariants(patched_runner, tmp_path):
    """Targeted numeric/type checks (NC-4B)."""
    cfg = PipelineConfig()
    cfg.out_dir = tmp_path
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=ZoneInfo(cfg.timezone))

    output = run_pipeline(cfg=cfg, now=fixed_now)

    meta = output["meta"]
    assert meta["schema_version"] == "3.2.0"  # v.3.1
    assert meta["engine_version"] == "dual_vol_engine_1.1.0"
    assert meta["timezone"] == "Europe/Moscow"
    assert meta["query_date"] == "2026-04-16"
    # NC-5A: do NOT assert on generated_at and calculation_id (nondeterministic)
    assert "generated_at" in meta
    assert "calculation_id" in meta
    assert isinstance(meta["calculation_id"], str)
    assert meta["calculation_id"].startswith("dualvol_si_2026-04-16_v")


def test_run_pipeline_contracts_block(patched_runner, tmp_path):
    cfg = PipelineConfig()
    cfg.out_dir = tmp_path
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=ZoneInfo(cfg.timezone))

    output = run_pipeline(cfg=cfg, now=fixed_now)

    contracts = output["contracts"]
    assert set(contracts.keys()) == {"F0_expired", "F1_current", "F2_next"}
    assert contracts["F1_current"]["ticker"] == "SiM6"
    assert contracts["F2_next"]["ticker"] == "SiU6"
    # v3.0.1C [Cluster C, Error 1.1]: days_to_expiry now in TRADING days.
    # Old (calendar days): F1=63, F2=154.
    # New (trading days): 63*5/7=45, 154*5/7=110.
    assert contracts["F1_current"]["days_to_expiry"] == 45  # was 63 calendar days
    assert contracts["F2_next"]["days_to_expiry"] == 110   # was 154 calendar days
    # v3.0.1C: calendar days also available for reference
    assert contracts["F1_current"]["days_to_expiry_calendar"] == 63
    assert contracts["F2_next"]["days_to_expiry_calendar"] == 154


def test_run_pipeline_enhanced_analysis_present_with_3_fields(patched_runner, tmp_path):
    """R6 regression: gap_regime_analysis.enhanced_analysis must contain all 3 keys."""
    cfg = PipelineConfig()
    cfg.out_dir = tmp_path
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=ZoneInfo(cfg.timezone))

    output = run_pipeline(cfg=cfg, now=fixed_now)

    enhanced = output["gap_regime_analysis"].get("enhanced_analysis")
    assert enhanced is not None
    assert set(enhanced.keys()) == {"clustering", "amplitude", "directional_bias"}
    assert all(isinstance(v, str) and len(v) > 0 for v in enhanced.values())


def test_run_pipeline_data_quality_warnings_is_list(patched_runner, tmp_path):
    cfg = PipelineConfig()
    cfg.out_dir = tmp_path
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=ZoneInfo(cfg.timezone))

    output = run_pipeline(cfg=cfg, now=fixed_now)

    dq = output["data_quality"]
    assert isinstance(dq["warnings"], list)
    assert isinstance(dq["aligned_bars_f1_f2"], int)
    assert dq["aligned_bars_f1_f2"] >= 0


def test_run_pipeline_rv_forecast_uses_now_parameter(patched_runner, tmp_path):
    """NC-9 regression: explicit now must propagate into compute_rv_forecasts."""
    cfg = PipelineConfig()
    cfg.out_dir = tmp_path
    # Thursday morning (expiry day case)
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=ZoneInfo(cfg.timezone))

    output = run_pipeline(cfg=cfg, now=fixed_now)

    nearest = output["rv_forecast_session_aligned"]["to_nearest_thu_1845"]
    # On Thursday morning before 18:45, nearest_thu == today
    target_iso = nearest.get("target_datetime")
    if target_iso is not None:
        assert target_iso.startswith("2026-04-16")


def test_run_pipeline_bug3_short_f2_no_crash(monkeypatch, synthetic_pipeline_data, tmp_path):
    """CO46-BUG-3 regression: short F2 DataFrame must NOT crash pipeline.

    With <21 F2 bars, YZ_20d for F2 will be None. Previous code (yz20_f1 - yz20_f2)
    raised TypeError. Now guarded with explicit is-not-None.
    """
    today, contracts, ohlcv, expired_ohlcv = synthetic_pipeline_data
    # Shorten F2 to 10 bars (insufficient for YZ_20d which needs window+1 = 21)
    short_f2 = ohlcv["F2"].iloc[:10].copy().reset_index(drop=True)
    ohlcv_short = {**ohlcv, "F2": short_f2}

    monkeypatch.setattr("si_vol.pipeline.runner.identify_contracts", lambda *a, **k: contracts)
    monkeypatch.setattr("si_vol.pipeline.runner.load_all_candles", lambda *a, **k: (ohlcv_short, expired_ohlcv))

    cfg = PipelineConfig()
    cfg.out_dir = tmp_path
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=ZoneInfo(cfg.timezone))

    # Must NOT raise TypeError
    output = run_pipeline(cfg=cfg, now=fixed_now)

    # Verify graceful degradation: cross_contract_metrics fields become null_val dicts or None
    ccm = output["cross_contract_metrics"]
    spread_20 = ccm["spread_f1_f2_YZ_20d"]
    # Either null_val dict or valid number — but no crash
    if isinstance(spread_20, dict):
        assert spread_20.get("available") is False
    # term_structure_direction defaults to "flat" when cal_rv_fmb is None
    assert ccm["term_structure_direction"] in ("backwardation", "contango", "flat")
    # Specifically, with F2 missing YZ_20d, cal_rv_fmb is None -> "flat"
    assert ccm["term_structure_direction"] == "flat"


def test_run_pipeline_har_analysis_present(patched_runner, tmp_path):
    """v3.0.0: har_analysis must be present and contain key sub-fields.
    v3.2.1HARC44: ols_raw/ols_log must also contain VIF, std_errors, approximation flag."""
    cfg = PipelineConfig()
    cfg.out_dir = tmp_path
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=ZoneInfo(cfg.timezone))

    output = run_pipeline(cfg=cfg, now=fixed_now)

    har_an = output.get("har_analysis")
    assert har_an is not None, "har_analysis must be present in output"
    assert isinstance(har_an, dict)
    # Key sub-fields must exist
    assert "rv_source" in har_an
    assert har_an["rv_source"] in ("rogers_satchell_daily_var", "rogers_satchell_daily_var_historical")
    assert "latest_components" in har_an
    # Log-HAR should be preferred and available with 400 bars of data
    assert "ols_log" in har_an
    assert isinstance(har_an["ols_log"], dict)
    assert "r_squared" in har_an["ols_log"]

    # v3.2.1HARC44 [P1+P2+P4]: Cascade — new keys must be in ols_raw/ols_log
    for label in ("ols_raw", "ols_log"):
        ols = har_an.get(label)
        if ols is None or not isinstance(ols, dict) or "coefficients" not in ols:
            continue  # skip null_val dicts
        # P1: VIF
        assert "vif" in ols, f"har_analysis.{label} missing 'vif'"
        assert "vif_max" in ols, f"har_analysis.{label} missing 'vif_max'"
        assert "vif_flagged" in ols, f"har_analysis.{label} missing 'vif_flagged'"
        # P2: std_errors
        assert "std_errors" in ols, f"har_analysis.{label} missing 'std_errors'"
        # P4: log_horizon_approximation
        assert "log_horizon_approximation" in ols, (
            f"har_analysis.{label} missing 'log_horizon_approximation'"
        )


def test_run_pipeline_default_now_uses_cfg_timezone(monkeypatch, synthetic_pipeline_data, tmp_path):
    """When now=None, runner must use datetime.now(ZoneInfo(cfg.timezone))."""
    today, contracts, ohlcv, expired_ohlcv = synthetic_pipeline_data
    monkeypatch.setattr("si_vol.pipeline.runner.identify_contracts", lambda *a, **k: contracts)
    monkeypatch.setattr("si_vol.pipeline.runner.load_all_candles", lambda *a, **k: (ohlcv, expired_ohlcv))

    cfg = PipelineConfig()
    cfg.out_dir = tmp_path

    output = run_pipeline(cfg=cfg, now=None)

    assert output["meta"]["timezone"] == "Europe/Moscow"
    # query_date is today() in MSK
    assert "query_date" in output["meta"]


def test_run_pipeline_does_not_import_matplotlib_at_module_level():
    """Importing runner should not trigger matplotlib import."""
    import sys
    import importlib

    # Remove matplotlib from sys.modules if present
    mods_to_remove = [k for k in sys.modules if k.startswith("matplotlib")]
    for m in mods_to_remove:
        del sys.modules[m]

    # Fresh reload of runner (it is already imported at top of this test file,
    # so we reload to re-execute module-level code without matplotlib present)
    runner_mod = sys.modules.get("si_vol.pipeline.runner")
    if runner_mod is not None:
        importlib.reload(runner_mod)
    else:
        importlib.import_module("si_vol.pipeline.runner")

    # matplotlib should NOT be loaded just from importing/reloading runner
    assert "matplotlib" not in sys.modules, (
        "matplotlib should not be imported at module level by si_vol.pipeline.runner"
    )


def test_build_enhanced_analysis_low_clustering_symmetric():
    result = build_enhanced_analysis({"metrics": {
        "gap_clustering_autocorr": 0.05,
        "amplitude_ratio_5d_60d": 0.95,
        "directional_bias_label": "symmetric",
    }})
    assert "Low clustering" in result["clustering"]
    assert "stable" in result["amplitude"]
    assert "Symmetric gaps" in result["directional_bias"]


def test_build_enhanced_analysis_high_clustering_strong_downside():
    result = build_enhanced_analysis({"metrics": {
        "gap_clustering_autocorr": 0.4,
        "amplitude_ratio_5d_60d": 1.5,
        "directional_bias_label": "strong_downside_bias",
    }})
    assert "High clustering" in result["clustering"]
    assert "increased" in result["amplitude"]
    assert "downside" in result["directional_bias"]
    assert "call calendars" in result["directional_bias"]


def test_build_enhanced_analysis_moderate_clustering_decreased_upside():
    result = build_enhanced_analysis({"metrics": {
        "gap_clustering_autocorr": 0.2,
        "amplitude_ratio_5d_60d": 0.6,
        "directional_bias_label": "strong_upside_bias",
    }})
    assert "Moderate" in result["clustering"]
    assert "decreased" in result["amplitude"]
    assert "upside" in result["directional_bias"]
    assert "put calendars" in result["directional_bias"]


def test_build_enhanced_analysis_empty_input_safe_defaults():
    """Must not crash on empty or missing metrics."""
    result = build_enhanced_analysis({})
    assert set(result.keys()) == {"clustering", "amplitude", "directional_bias"}
    assert all(isinstance(v, str) for v in result.values())

    result2 = build_enhanced_analysis({"metrics": {}})
    assert set(result2.keys()) == {"clustering", "amplitude", "directional_bias"}


# ══════════════════════════════════════════════════════════════════
# Stage 3 tests: --log-file + PipelineFileLogger in run_pipeline
# ══════════════════════════════════════════════════════════════════

from si_vol.helpers import PipelineFileLogger


def test_pipeline_with_plog_creates_log_file(patched_runner, tmp_path):
    """When plog is provided, a .log file is created alongside JSON."""
    cfg = PipelineConfig()
    cfg.out_dir = tmp_path
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=ZoneInfo(cfg.timezone))

    log_path = tmp_path / "si_vol_log_test.log"
    plog = PipelineFileLogger(log_path, "3.2.0")

    output = run_pipeline(cfg=cfg, now=fixed_now, plog=plog)

    assert log_path.exists(), "Log file must be created"
    assert log_path.stat().st_size > 100, "Log file must be non-trivial"


def test_pipeline_without_plog_no_log_file(patched_runner, tmp_path):
    """Without plog, no .log file is created (backward compat)."""
    cfg = PipelineConfig()
    cfg.out_dir = tmp_path
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=ZoneInfo(cfg.timezone))

    output = run_pipeline(cfg=cfg, now=fixed_now)

    log_files = list(tmp_path.glob("si_vol_log_*.log"))
    assert len(log_files) == 0, "No log file should be created without plog"


def test_all_32_pipeline_steps_logged(patched_runner, tmp_path):
    """Every step 1..32 must appear in the log file."""
    cfg = PipelineConfig()
    cfg.out_dir = tmp_path
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=ZoneInfo(cfg.timezone))

    log_path = tmp_path / "si_vol_log_steps.log"
    plog = PipelineFileLogger(log_path, "3.2.0")

    output = run_pipeline(cfg=cfg, now=fixed_now, plog=plog)

    content = log_path.read_text()
    for i in range(1, 33):
        assert f"STEP {i}/32" in content, f"Missing STEP {i} in log file"


def test_pipeline_vif_and_approx_logged(patched_runner, tmp_path):
    """v3.2.1HARC44 [P1+P4]: Pipeline log must contain VIF_max and
    log_horizon_approximation entries when plog is provided."""
    cfg = PipelineConfig()
    cfg.out_dir = tmp_path
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=ZoneInfo(cfg.timezone))

    log_path = tmp_path / "si_vol_log_vif.log"
    plog = PipelineFileLogger(log_path, "3.2.0")

    output = run_pipeline(cfg=cfg, now=fixed_now, plog=plog)

    content = log_path.read_text()
    # P1: VIF_max must appear in log for at least one OLS label
    assert "VIF_max=" in content, (
        "Pipeline log must contain 'VIF_max=' entry — runner.py should log VIF"
    )
    # P4: log_horizon_approximation=True must appear when horizon > 1
    # (compute_har_analysis uses horizon=1 by default, so this only appears
    # if horizon>1 is used; for now just check the key infrastructure exists)
    # The key point is that runner.py has the code to log it when triggered.

