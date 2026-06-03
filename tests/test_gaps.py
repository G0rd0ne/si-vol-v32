"""v.3.2"""
import pytest
import numpy as np
import pandas as pd
from si_vol.estimators.gaps import gap_statistics
from si_vol.config import PipelineConfig
from si_vol.helpers import null_val

@pytest.fixture
def sample_ohlcv():
    np.random.seed(42)
    n = 300
    prices = 85000 * np.exp(np.cumsum(np.random.normal(0, 0.01, n)))
    return pd.DataFrame({
        'date': pd.date_range('2025-06-01', periods=n),
        'open':  prices * (1 + np.random.normal(0, 0.005, n)),
        'high':  prices * (1 + np.abs(np.random.normal(0, 0.005, n))),
        'low':   prices * (1 - np.abs(np.random.normal(0, 0.005, n))),
        'close': prices,
        'volume': np.random.randint(500, 2000, n).astype(float),
    })

def test_gap_statistics_sufficient_data_structure(sample_ohlcv):
    cfg = PipelineConfig()
    res = gap_statistics(sample_ohlcv, 20, cfg)
    assert res.get('available') is True
    assert isinstance(res.get('frequency_pct'), float)
    assert isinstance(res.get('n_gaps'), int)

def test_gap_statistics_insufficient_data_returns_null():
    cfg = PipelineConfig()
    tiny = pd.DataFrame({'date': pd.date_range('2026-01-01', periods=3), 'close': [100.0, 99.0, 98.5]})
    res = gap_statistics(tiny, 20, cfg)
    assert res == null_val("insufficient_data_need_21_bars")

def test_quantile_keys_present(sample_ohlcv):
    cfg = PipelineConfig()
    res = gap_statistics(sample_ohlcv, 20, cfg)
    expected = {'p10', 'p25', 'p50', 'p75', 'p90', 'p95'}
    assert set(res.get('gap_quantiles', {}).keys()) == expected

def test_sigma_distribution_keys(sample_ohlcv):
    cfg = PipelineConfig()
    res = gap_statistics(sample_ohlcv, 20, cfg)
    expected = {'0.0-0.25σ', '0.25-0.5σ', '0.5-0.75σ', '0.75-1.0σ', '≥1.0σ'}
    assert set(res.get('gap_sigma_distribution', {}).keys()) == expected

def test_clustering_and_directional_keys(sample_ohlcv):
    cfg = PipelineConfig()
    res = gap_statistics(sample_ohlcv, 20, cfg)
    assert 'autocorr_lag1' in res.get('gap_clustering', {})
    assert 'bias_label' in res.get('directional_bias', {})

def test_n_gaps_count_type(sample_ohlcv):
    cfg = PipelineConfig()
    res = gap_statistics(sample_ohlcv, 20, cfg)
    assert isinstance(res['n_gaps'], int)
    assert res['n_gaps'] >= 0

def test_directional_bias_includes_share_of_significant(sample_ohlcv):
    """directional_bias must include share_of_significant_pct fields."""
    cfg = PipelineConfig()
    res = gap_statistics(sample_ohlcv, 20, cfg)
    dir_bias = res.get("directional_bias", {})
    assert "up_gap_share_of_significant_pct" in dir_bias
    assert "down_gap_share_of_significant_pct" in dir_bias
    # Both shares must sum to 100 (or 0 if no significant gaps)
    up_share = dir_bias["up_gap_share_of_significant_pct"]
    down_share = dir_bias["down_gap_share_of_significant_pct"]
    if isinstance(up_share, float) and isinstance(down_share, float):
        assert abs(up_share + down_share - 100.0) < 0.2, f"Shares must sum to 100: {up_share} + {down_share}"

def test_directional_bias_shares_zero_when_no_significant_gaps():
    """When n_sig=0 (gaps exist but none are >=1σ), both share_of_significant_pct must be 0.0."""
    cfg = PipelineConfig()
    np.random.seed(42)
    n = 30
    # Varying close prices so rolling_std > 0
    close = 100.0 + np.cumsum(np.random.normal(0, 0.1, n))
    # open == previous close -> overnight gaps are exactly 0
    open_prices = np.concatenate([[close[0]], close[:-1]])
    
    tiny = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=n),
        "open":  open_prices,
        "high":  np.maximum(open_prices, close) + 0.1,
        "low":   np.minimum(open_prices, close) - 0.1,
        "close": close,
        "volume": [1000.0]*n,
    })
    res = gap_statistics(tiny, 20, cfg)
    # Ensure we didn't fall into the no_valid_gap_data branch
    assert res.get("available") is True, f"Expected available=True, got {res}"
    
    dir_bias = res.get("directional_bias", {})
    assert dir_bias.get("up_gap_share_of_significant_pct") == 0.0
    assert dir_bias.get("down_gap_share_of_significant_pct") == 0.0
