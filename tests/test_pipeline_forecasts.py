"""Tests for si_vol.pipeline.forecasts — HAR-RV (OLS) and EWMA forecast logic.

v3.0.0: HAR forecast is now produced by full OLS regression, not simplified
hardcoded-weight HAR. The HAR_forecast dict now has method='OLS_Log_HAR'
instead of method='simplified_HAR'. v.3.2"""
from __future__ import annotations

import pytest
import numpy as np
import pandas as pd
from datetime import date, datetime
from zoneinfo import ZoneInfo

from si_vol.pipeline.forecasts import (
    find_next_thursday, interpret_spread, calc_spread, compute_rv_forecasts,
    compute_har_analysis,  # v3.2.1HARC44: cascade key propagation test
)
from si_vol.config import PipelineConfig
from si_vol.estimators.volatility import yang_zhang_series, rogers_satchell_daily_var

_MSK = ZoneInfo("Europe/Moscow")


@pytest.fixture
def synth_vol_series():
    np.random.seed(42)
    n = 300
    p = 85000 * np.exp(np.cumsum(np.random.normal(0, 0.01, n)))
    df = pd.DataFrame({
        'date': pd.date_range('2025-06-01', periods=n),
        'open': p * (1 + np.random.normal(0, 0.002, n)),
        'high': p * (1 + np.abs(np.random.normal(0, 0.005, n))),
        'low': p * (1 - np.abs(np.random.normal(0, 0.005, n))),
        'close': p,
        'volume': np.random.randint(500, 2000, n).astype(float),
    })
    yz5 = yang_zhang_series(df, 5)
    yz20 = yang_zhang_series(df, 20)
    # v3.0.0: inject Rogers-Satchell daily variance for HAR-OLS
    rs_daily_var = rogers_satchell_daily_var(df)
    return {'F1': {'YZ_5d': yz5, 'YZ_20d': yz20, '_rs_daily_var': rs_daily_var}}


# ---------------------------------------------------------------------------
# find_next_thursday
# ---------------------------------------------------------------------------

def test_find_next_thursday_on_thursday_returns_today():
    assert find_next_thursday(date(2026, 4, 16)) == date(2026, 4, 16)


def test_find_next_thursday_wednesday():
    assert find_next_thursday(date(2026, 4, 15)) == date(2026, 4, 16)


def test_find_next_thursday_friday():
    assert find_next_thursday(date(2026, 4, 17)) == date(2026, 4, 23)


def test_find_next_thursday_weekend():
    assert find_next_thursday(date(2026, 4, 18)) == date(2026, 4, 23)
    assert find_next_thursday(date(2026, 4, 19)) == date(2026, 4, 23)


# ---------------------------------------------------------------------------
# interpret_spread
# ---------------------------------------------------------------------------

def test_interpret_spread_consensus_for_zero():
    assert interpret_spread(0.0) == "consensus"


def test_interpret_spread_none_unknown():
    assert interpret_spread(None) == "unknown"


def test_interpret_spread_thresholds():
    assert interpret_spread(0.02) == "HAR_OLS_significantly_higher"
    assert interpret_spread(-0.02) == "EWMA_significantly_higher"
    assert interpret_spread(0.01) == "mild_disagreement"


# ---------------------------------------------------------------------------
# calc_spread
# ---------------------------------------------------------------------------

def test_calc_spread_handles_none_and_unavailable():
    assert calc_spread(None, None) is None
    assert calc_spread({"available": False}, {"available": True, "forecast_RV": 0.1}) is None
    assert calc_spread({"available": True, "forecast_RV": None}, {"available": True, "forecast_RV": 0.1}) is None


def test_calc_spread_basic():
    har = {"available": True, "forecast_RV": 0.16}
    ewma = {"available": True, "forecast_RV": 0.15}
    assert calc_spread(har, ewma) == pytest.approx(0.01, abs=1e-6)


# ---------------------------------------------------------------------------
# compute_rv_forecasts — structure
# ---------------------------------------------------------------------------

def test_compute_rv_forecasts_structure(synth_vol_series):
    cfg = PipelineConfig()
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=_MSK)
    result = compute_rv_forecasts(synth_vol_series, {}, date(2026, 4, 16), cfg, now=fixed_now)
    assert "to_nearest_thu_1845" in result
    assert "to_next_thu_1845" in result
    assert "llm_hint" in result
    nearest = result["to_nearest_thu_1845"]
    expected_keys = {
        "EWMA_forecast", "HAR_forecast", "HAR_vs_EWMA_spread_pp",
        "forecast_consensus", "recommended_forecast", "target_datetime",
        "fractional_trading_days", "forecast_RV", "available",
    }
    assert expected_keys.issubset(set(nearest.keys()))


# ---------------------------------------------------------------------------
# v3.0.0: HAR_forecast now uses OLS method
# ---------------------------------------------------------------------------

def test_compute_rv_forecasts_har_ols_method(synth_vol_series):
    cfg = PipelineConfig()
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=_MSK)
    result = compute_rv_forecasts(synth_vol_series, {}, date(2026, 4, 16), cfg, now=fixed_now)
    nearest = result["to_nearest_thu_1845"]
    har = nearest["HAR_forecast"]
    if isinstance(har, dict) and har.get("available"):
        assert har["method"] in ("OLS_Log_HAR", "OLS_HAR")
        assert har.get("beta_source") == "OLS_estimated"
        assert "coefficients" in har
        assert "r_squared" in har


# ---------------------------------------------------------------------------
# CO46-BUG-2: spread == 0.0 must not become None
# ---------------------------------------------------------------------------

def test_compute_rv_forecasts_bug2_spread_zero_not_none(synth_vol_series):
    cfg = PipelineConfig()
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=_MSK)
    result = compute_rv_forecasts(synth_vol_series, {}, date(2026, 4, 16), cfg, now=fixed_now)
    nearest = result["to_nearest_thu_1845"]
    har = nearest["HAR_forecast"]
    ewma = nearest["EWMA_forecast"]
    if (isinstance(har, dict) and isinstance(ewma, dict)
            and har.get("available") and ewma.get("available")
            and har.get("forecast_RV") == ewma.get("forecast_RV")):
        assert nearest["HAR_vs_EWMA_spread_pp"] == 0.0
        assert nearest["forecast_consensus"] == "consensus"


# ---------------------------------------------------------------------------
# CO46-BUG-1: expiry Thursday morning
# ---------------------------------------------------------------------------

def test_compute_rv_forecasts_bug1_expiry_thursday_morning(synth_vol_series):
    cfg = PipelineConfig()
    expiry_thu = date(2026, 4, 16)
    morning = datetime(2026, 4, 16, 10, 0, tzinfo=_MSK)
    result = compute_rv_forecasts(synth_vol_series, {}, expiry_thu, cfg, now=morning)
    target_iso = result["to_nearest_thu_1845"]["target_datetime"]
    assert target_iso is not None
    assert target_iso.startswith("2026-04-16")


# ---------------------------------------------------------------------------
# NC-9: expiry Thursday evening
# ---------------------------------------------------------------------------

def test_compute_rv_forecasts_nc9_expiry_thursday_evening(synth_vol_series):
    cfg = PipelineConfig()
    expiry_thu = date(2026, 4, 16)
    evening = datetime(2026, 4, 16, 19, 0, tzinfo=_MSK)
    result = compute_rv_forecasts(synth_vol_series, {}, expiry_thu, cfg, now=evening)
    target_iso = result["to_nearest_thu_1845"]["target_datetime"]
    assert target_iso is not None
    assert target_iso.startswith("2026-04-23")


# ---------------------------------------------------------------------------
# NC-9: now=None defaults to cfg.timezone
# ---------------------------------------------------------------------------

def test_compute_rv_forecasts_now_defaults_to_cfg_timezone(synth_vol_series):
    cfg = PipelineConfig()
    result = compute_rv_forecasts(synth_vol_series, {}, date(2026, 4, 16), cfg)
    assert "to_nearest_thu_1845" in result
    assert result["to_nearest_thu_1845"]["available"] in (True, False)


# ---------------------------------------------------------------------------
# Timezone-aware: target_datetime ISO string must include UTC offset
# ---------------------------------------------------------------------------

def test_compute_rv_forecasts_target_datetime_is_timezone_aware(synth_vol_series):
    cfg = PipelineConfig()
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=_MSK)
    result = compute_rv_forecasts(synth_vol_series, {}, date(2026, 4, 16), cfg, now=fixed_now)

    for slot in ("to_nearest_thu_1845", "to_next_thu_1845"):
        target_iso = result[slot]["target_datetime"]
        assert target_iso is not None, f"{slot}: target_datetime is None"
        assert "+" in target_iso or target_iso.endswith("Z"), (
            f"{slot}: target_datetime '{target_iso}' is naive (no UTC offset)"
        )

    for slot in ("to_nearest_thu_1845", "to_next_thu_1845"):
        ewma = result[slot]["EWMA_forecast"]
        if ewma.get("available"):
            ewma_target = ewma.get("target_datetime")
            assert ewma_target is not None
            assert "+" in ewma_target or ewma_target.endswith("Z"), (
                f"{slot}.EWMA_forecast.target_datetime '{ewma_target}' is naive"
            )


# ---------------------------------------------------------------------------
# Timezone-aware: no TypeError from mixed naive/aware subtraction
# ---------------------------------------------------------------------------

def test_compute_rv_forecasts_no_naive_aware_mixing(synth_vol_series):
    cfg = PipelineConfig()
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=_MSK)
    result = compute_rv_forecasts(synth_vol_series, {}, date(2026, 4, 16), cfg, now=fixed_now)
    assert result is not None


# ---------------------------------------------------------------------------
# v3.2.1HARC44 [P1+P2+P4]: Cascade key propagation through compute_har_analysis
# ---------------------------------------------------------------------------

@pytest.fixture
def synth_ohlcv_f1():
    """Synthetic OHLCV DataFrame for compute_har_analysis tests."""
    np.random.seed(42)
    n = 400
    p = 85000 * np.exp(np.cumsum(np.random.normal(0, 0.01, n)))
    return pd.DataFrame({
        'date': pd.date_range('2025-03-01', periods=n),
        'open': p * (1 + np.random.normal(0, 0.002, n)),
        'high': p * (1 + np.abs(np.random.normal(0, 0.005, n))),
        'low': p * (1 - np.abs(np.random.normal(0, 0.005, n))),
        'close': p,
        'volume': np.random.randint(500, 2000, n).astype(float),
    })


def test_compute_har_analysis_cascades_vif_std_errors_approx(synth_ohlcv_f1):
    """v3.2.1HARC44: ols_raw/ols_log in har_analysis must contain
    vif, vif_max, vif_flagged, std_errors, log_horizon_approximation."""
    cfg = PipelineConfig()
    result = compute_har_analysis(synth_ohlcv_f1, cfg)

    for label in ("ols_raw", "ols_log"):
        ols = result.get(label)
        if ols is None or not isinstance(ols, dict) or "coefficients" not in ols:
            continue  # skip null_val dicts (insufficient data)

        # P1: VIF keys must be present
        assert "vif" in ols, f"Missing 'vif' in har_analysis.{label}"
        assert "vif_max" in ols, f"Missing 'vif_max' in har_analysis.{label}"
        assert "vif_flagged" in ols, f"Missing 'vif_flagged' in har_analysis.{label}"

        # P1: vif must be a dict (value depends on data)
        assert isinstance(ols["vif"], dict), f"har_analysis.{label}.vif is not dict"

        # P2: std_errors must be present
        assert "std_errors" in ols, f"Missing 'std_errors' in har_analysis.{label}"

        # P4: log_horizon_approximation must be present
        assert "log_horizon_approximation" in ols, (
            f"Missing 'log_horizon_approximation' in har_analysis.{label}"
        )

