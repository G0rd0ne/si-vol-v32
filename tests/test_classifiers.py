"""v.3.2"""
import pytest
from si_vol.analytics.classifiers import (
    classify_skew, classify_kurtosis,
    classify_semivar_asymmetry, classify_basis_vol
)
from si_vol.config import ThresholdConfig
from si_vol.helpers import null_val

@pytest.fixture
def thr():
    return ThresholdConfig()

def test_skew_boundaries(thr):
    assert classify_skew(0.1972, thr) == "symmetric"
    assert classify_skew(-0.8, thr) == "left"
    assert classify_skew(0.9, thr) == "right"
    assert classify_skew(None, thr) == "unknown"

def test_kurtosis_boundaries(thr):
    assert classify_kurtosis(-2.31, thr) == "platykurtic"
    assert classify_kurtosis(-0.996, thr) == "normal"
    assert classify_kurtosis(1.5, thr) == "leptokurtic"
    assert classify_kurtosis(None, thr) == "unknown"

def test_semivar_asymmetry_strong_downside(thr):
    res = classify_semivar_asymmetry(0.073542, 0.026001, 3, 2, thr)
    # v.3.1.1L [L.13]: n_down=3, n_up=2, total=5 < semivar_low_sample_n=8
    # → label degraded to "possible_strong_downside_bias" with reliability="low_sample"
    # Old: label was "strong_downside_bias" regardless of sample size
    assert res.get('label') == 'possible_strong_downside_bias'
    assert abs(res.get('down_up_ratio') - 2.8284) < 0.001
    assert res.get('available') is True
    assert res.get('reliability') == 'low_sample'

def test_semivar_asymmetry_extreme_downside(thr):
    res = classify_semivar_asymmetry(0.05, 0.0, 3, 0, thr)
    assert res.get('label') == 'extreme_downside'
    assert res.get('down_up_ratio') is None
    # v.3.1.1L [L.13]: reliability field present
    assert 'reliability' in res


def test_semivar_asymmetry_adequate_sample(thr):
    """v.3.1.1L [L.10, L.13]: Test with adequate sample size.
    n_down=11, n_up=9, total=20 >= 8 → no degradation.
    ratio = 0.117385/0.068047 = 1.725 → strong_downside_bias (not extreme, 1.7 < 3.0)
    """
    res = classify_semivar_asymmetry(0.117385, 0.068047, 11, 9, thr)
    assert res.get('label') == 'strong_downside_bias'
    assert res.get('reliability') == 'adequate'
    assert res.get('available') is True


def test_semivar_asymmetry_extreme_ratio(thr):
    """v.3.1.1L [L.10]: Test extreme semivar ratio (>= 3.0).
    ratio = 0.125419/0.025797 = 4.86 → extreme_downside_bias (not strong)
    """
    res = classify_semivar_asymmetry(0.125419, 0.025797, 12, 8, thr)
    assert res.get('label') == 'extreme_downside_bias'
    assert res.get('reliability') == 'adequate'

def test_semivar_asymmetry_missing_down(thr):
    res = classify_semivar_asymmetry(None, 0.02, 0, 2, thr)
    assert res == null_val('semivar_down_unavailable')

def test_semivar_asymmetry_missing_up(thr):
    res = classify_semivar_asymmetry(0.05, None, 3, 0, thr)
    assert res == null_val('semivar_up_zero_or_unavailable')

def test_basis_vol_levels(thr):
    assert classify_basis_vol(0.01, thr) == 'low'
    assert classify_basis_vol(0.022, thr) == 'elevated'
    assert classify_basis_vol(0.03, thr) == 'high'
    assert classify_basis_vol(None, thr) == 'unknown'
