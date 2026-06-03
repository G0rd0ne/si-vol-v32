"""v.3.2"""
import pytest
import pandas as pd
from datetime import date
from si_vol.analytics.volume import (
    avg_volume_nd,
    activity_weight,
    f2_reliability_label,
    calc_historical_volume_ratio_by_dte,
)
from si_vol.config import ContractMeta
from si_vol.helpers import null_val, is_null


@pytest.fixture
def vol_df():
    return pd.DataFrame({
        'date': pd.date_range('2026-04-01', periods=20),
        'volume': [1000.0 + i * 10 for i in range(20)],
        'close': [85000.0] * 20, 'open': [85000.0] * 20,
        'high': [85100.0] * 20, 'low': [84900.0] * 20,
    })


def test_avg_volume_nd(vol_df):
    res = avg_volume_nd(vol_df, 5, date(2026, 4, 16))
    assert res is not None
    assert abs(res - 1120.0) < 1.0


def test_avg_volume_nd_empty():
    assert avg_volume_nd(pd.DataFrame(), 5, date(2026, 4, 16)) is None


def test_activity_weight(vol_df):
    assert activity_weight(vol_df) == 1.0


def test_f2_reliability_labels():
    assert f2_reliability_label(28.86, 1.0) == 'adequate'
    assert f2_reliability_label(3.5, 1.0) == 'high'
    assert f2_reliability_label(50.0, 1.0) == 'reduced'
    assert f2_reliability_label(None, 1.0) == 'reduced'
    assert f2_reliability_label(20.0, 0.4) == 'reduced'


def _contract_meta(ticker, expiry):
    meta = object.__new__(ContractMeta)
    object.__setattr__(meta, "ticker", ticker)
    object.__setattr__(meta, "expiry", expiry)
    return meta


class _VolCfg:
    lookback_candles = 1
    dte_tolerance = 0


def test_calc_historical_volume_ratio_uses_non_empty_expired_ohlcv_next_dataframe():
    """v3.0.1C [Cluster C, Error 1.1]: DTE now in trading days.
    The test data has F1 expiring 2026-06-01, data date 2026-05-22.
    Calendar DTE = 10 days, trading DTE = 10*5/7 = 7.
    So tgt_f1=10 no longer matches — we need tgt_f1=7 for trading-day matching,
    or adjust tolerance.
    """
    df1 = pd.DataFrame({
        "date": pd.to_datetime(["2026-05-22"]),
        "volume": [100.0],
    })
    df2 = pd.DataFrame({
        "date": pd.to_datetime(["2026-05-22"]),
        "volume": [50.0],
    })

    result = calc_historical_volume_ratio_by_dte(
        ohlcv={},
        contracts={
            "F1": _contract_meta("F1", date(2026, 6, 1)),
            "F2": _contract_meta("F2", date(2026, 9, 1)),
        },
        expired_ohlcv={"F1": df1, "F2": df2},
        today=date(2026, 5, 23),
        tgt_f1=7,   # v3.0.1C: trading days (was 10 calendar days)
        tgt_f2=72,  # v3.0.1C: trading days (was 102 calendar days)
        vol_cfg=_VolCfg(),
    )

    assert result["historical_avg_pct"] == 50.0


# ── Regression tests for current-volume case handling ────────────────────────

def _make_ohlcv_df(volume: float, today: date = date(2026, 5, 23)) -> pd.DataFrame:
    """One-row OHLCV DataFrame with a date strictly before today."""
    return pd.DataFrame({
        "date": pd.to_datetime([date(2026, 5, 22)]),
        "volume": [volume],
        "close": [85000.0], "open": [85000.0],
        "high": [85100.0], "low": [84900.0],
    })


def _base_call(ohlcv: dict) -> dict:
    """Call calc_historical_volume_ratio_by_dte with minimal valid args."""
    return calc_historical_volume_ratio_by_dte(
        ohlcv=ohlcv,
        contracts={
            "F1": _contract_meta("F1", date(2026, 6, 1)),
            "F2": _contract_meta("F2", date(2026, 9, 1)),
        },
        expired_ohlcv={},
        today=date(2026, 5, 23),
        tgt_f1=10,
        tgt_f2=102,
        vol_cfg=_VolCfg(),
    )


def test_zero_f2_volume_returns_ratio_zero_and_correct_status():
    """Zero F2 volume with positive F1 -> current_ratio_pct == 0.0, status == 'zero_f2_volume'."""
    result = _base_call({
        "F1": _make_ohlcv_df(1000.0),
        "F2": _make_ohlcv_df(0.0),
    })
    assert result["current_ratio_pct"] == 0.0
    assert result["current_volume_status"] == "zero_f2_volume"


def test_zero_f2_volume_warning_code_is_f2_zero_volume():
    """Zero F2 volume -> current_volume_warning.code == 'F2_ZERO_VOLUME'."""
    result = _base_call({
        "F1": _make_ohlcv_df(1000.0),
        "F2": _make_ohlcv_df(0.0),
    })
    warning = result["current_volume_warning"]
    assert warning is not None
    assert warning["code"] == "F2_ZERO_VOLUME"
    assert warning["severity"] == "warning"


def test_zero_f1_volume_returns_null_val_and_critical_warning():
    """Zero F1 volume -> null_val with reason 'zero_f1_volume', severity 'critical'."""
    result = _base_call({
        "F1": _make_ohlcv_df(0.0),
        "F2": _make_ohlcv_df(500.0),
    })
    assert is_null(result["current_ratio_pct"])
    assert result["current_ratio_pct"].get("reason") == "zero_f1_volume"
    assert result["current_volume_status"] == "zero_f1_volume"
    warning = result["current_volume_warning"]
    assert warning is not None
    assert warning["code"] == "F1_ZERO_VOLUME"
    assert warning["severity"] == "critical"


def test_missing_current_volume_returns_null_val():
    """No F1/F2 in ohlcv -> null_val with reason 'missing_current_volume'."""
    result = _base_call({})
    assert is_null(result["current_ratio_pct"])
    assert result["current_ratio_pct"].get("reason") == "missing_current_volume"
    assert result["current_volume_status"] == "missing_current_volume"
    warning = result["current_volume_warning"]
    assert warning is not None
    assert warning["code"] == "CURRENT_VOLUME_MISSING"
    assert warning["severity"] == "warning"


def test_normal_positive_volumes_return_numeric_ratio():
    """Both F1 and F2 positive -> numeric current_ratio_pct, status 'ok', no warning."""
    result = _base_call({
        "F1": _make_ohlcv_df(1000.0),
        "F2": _make_ohlcv_df(500.0),
    })
    assert isinstance(result["current_ratio_pct"], float)
    assert result["current_ratio_pct"] == 50.0
    assert result["current_volume_status"] == "ok"
    assert result["current_volume_warning"] is None
