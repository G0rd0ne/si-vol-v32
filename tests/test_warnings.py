"""v.3.2"""
import pytest
from si_vol.analytics.warnings import build_data_quality_warnings
from si_vol.config import ThresholdConfig

@pytest.fixture
def base_ctx():
    thr = ThresholdConfig()
    vol = {'F1': {'vol_of_vol_5d': 0.02}}
    rv = {'to_nearest_thu_1845': {'forecast_RV': 0.15}, 'to_next_thu_1845': {'forecast_RV': 0.16}}
    ga = {'F1_current': {'5d': {'frequency_pct': 3.0}, '20d': {'frequency_pct': 4.0}, '60d': {'frequency_pct': 5.0}}}
    return vol, rv, ga, thr

def test_vomma_warning(base_ctx):
    vol, rv, ga, thr = base_ctx
    vol['F1']['vol_of_vol_5d'] = 0.45
    w = build_data_quality_warnings(vol, rv, 0.02, 'adequate', ga, thr)
    assert any(x['code'] == 'VOMMA_RISK_HIGH' for x in w)

def test_forecast_identity(base_ctx):
    vol, rv, ga, thr = base_ctx
    rv['to_nearest_thu_1845']['forecast_RV'] = 0.156139
    rv['to_next_thu_1845']['forecast_RV'] = 0.156139
    w = build_data_quality_warnings(vol, rv, 0.02, 'adequate', ga, thr)
    assert any(x['code'] == 'FORECAST_IDENTITY_F1_EQ_F2' for x in w)

def test_gap_regime_warning(base_ctx):
    vol, rv, ga, thr = base_ctx
    ga['F1_current']['5d']['frequency_pct'] = 10.2
    ga['F1_current']['20d']['frequency_pct'] = 7.7
    ga['F1_current']['60d']['frequency_pct'] = 4.0
    ga['F1_current']['5d']['amplitude_avg'] = 0.012
    ga['F1_current']['5d']['gap_clustering'] = {'autocorr_lag1': 0.08, 'interpretation': 'low'}
    ga['F1_current']['5d']['directional_bias'] = {'bias_label': 'symmetric', 'up_gap_frequency_pct': 5.0, 'down_gap_frequency_pct': 5.0}
    w = build_data_quality_warnings(vol, rv, 0.02, 'adequate', ga, thr)
    assert any(x['code'] == 'GAP_REGIME_EMERGING' for x in w)

def test_f2_liquidity_artifact(base_ctx):
    vol, rv, ga, thr = base_ctx
    ga['F2_next'] = {'5d': {'frequency_pct': 15.0}}
    ga['F1_current']['5d']['frequency_pct'] = 5.0
    w = build_data_quality_warnings(vol, rv, 0.02, 'reduced', ga, thr)
    assert any(x['code'] == 'F2_GAP_LIQUIDITY_ARTIFACT' for x in w)

def test_no_warnings(base_ctx):
    vol, rv, ga, thr = base_ctx
    w = build_data_quality_warnings(vol, rv, 0.01, 'high', ga, thr)
    assert len(w) == 0

def test_gap_regime_warning_has_enhanced_analysis_in_regime_details(base_ctx):
    """GAP_REGIME_EMERGING warning must carry regime_details.enhanced_analysis
    with exactly the three keys: clustering, amplitude, directional_bias."""
    vol, rv, ga, thr = base_ctx
    ga['F1_current']['5d']['frequency_pct'] = 10.2
    ga['F1_current']['20d']['frequency_pct'] = 7.7
    ga['F1_current']['60d']['frequency_pct'] = 4.0
    ga['F1_current']['5d']['amplitude_avg'] = 0.012
    ga['F1_current']['5d']['gap_clustering'] = {'autocorr_lag1': 0.08, 'interpretation': 'low'}
    ga['F1_current']['5d']['directional_bias'] = {
        'bias_label': 'symmetric',
        'up_gap_frequency_pct': 5.0,
        'down_gap_frequency_pct': 5.0,
    }
    warnings = build_data_quality_warnings(vol, rv, 0.02, 'adequate', ga, thr)

    gap_warn = next((x for x in warnings if x['code'] == 'GAP_REGIME_EMERGING'), None)
    assert gap_warn is not None, "GAP_REGIME_EMERGING warning not emitted"

    regime_details = gap_warn.get('regime_details')
    assert regime_details is not None, "regime_details missing from GAP_REGIME_EMERGING warning"

    enhanced = regime_details.get('enhanced_analysis')
    assert enhanced is not None, "enhanced_analysis missing from regime_details"
    assert set(enhanced.keys()) == {'clustering', 'amplitude', 'directional_bias'}, (
        f"Unexpected keys in enhanced_analysis: {set(enhanced.keys())}"
    )
    for key, val in enhanced.items():
        assert isinstance(val, str) and len(val) > 0, (
            f"enhanced_analysis['{key}'] is not a non-empty string: {val!r}"
        )


# ── v3.2.1HARC44 [P1]: VIF multicollinearity warning tests ────────────

def test_vif_high_raw_warning(base_ctx):
    """HAR_VIF_HIGH_RAW warning must be emitted when ols_raw.vif_flagged=True."""
    vol, rv, ga, thr = base_ctx
    har_analysis = {
        "ols_raw": {"vif_flagged": True, "vif_max": 25.3},
        "ols_log": {"vif_flagged": False},
    }
    w = build_data_quality_warnings(vol, rv, 0.01, 'high', ga, thr, har_analysis=har_analysis)
    assert any(x['code'] == 'HAR_VIF_HIGH_RAW' for x in w), (
        "HAR_VIF_HIGH_RAW warning not emitted when ols_raw.vif_flagged=True"
    )

def test_vif_high_log_warning(base_ctx):
    """HAR_VIF_HIGH_LOG warning must be emitted when ols_log.vif_flagged=True."""
    vol, rv, ga, thr = base_ctx
    har_analysis = {
        "ols_raw": {"vif_flagged": False},
        "ols_log": {"vif_flagged": True, "vif_max": 18.7},
    }
    w = build_data_quality_warnings(vol, rv, 0.01, 'high', ga, thr, har_analysis=har_analysis)
    assert any(x['code'] == 'HAR_VIF_HIGH_LOG' for x in w), (
        "HAR_VIF_HIGH_LOG warning not emitted when ols_log.vif_flagged=True"
    )

def test_no_vif_warning_when_flagged_false(base_ctx):
    """No HAR_VIF_HIGH_* warning when both vif_flagged=False."""
    vol, rv, ga, thr = base_ctx
    har_analysis = {
        "ols_raw": {"vif_flagged": False, "vif_max": 5.2},
        "ols_log": {"vif_flagged": False, "vif_max": 4.8},
    }
    w = build_data_quality_warnings(vol, rv, 0.01, 'high', ga, thr, har_analysis=har_analysis)
    vif_warnings = [x for x in w if x['code'].startswith('HAR_VIF_HIGH')]
    assert len(vif_warnings) == 0, (
        f"VIF warnings emitted when vif_flagged=False: {[x['code'] for x in vif_warnings]}"
    )

def test_vif_warning_has_recommendation(base_ctx):
    """VIF warning must contain 'recommendation' and 'affected_strategies'."""
    vol, rv, ga, thr = base_ctx
    har_analysis = {
        "ols_raw": {"vif_flagged": True, "vif_max": 30.0},
        "ols_log": {"vif_flagged": False},
    }
    w = build_data_quality_warnings(vol, rv, 0.01, 'high', ga, thr, har_analysis=har_analysis)
    vif_warn = next((x for x in w if x['code'] == 'HAR_VIF_HIGH_RAW'), None)
    assert vif_warn is not None, "HAR_VIF_HIGH_RAW warning not emitted"
    assert 'recommendation' in vif_warn, "VIF warning missing 'recommendation'"
    assert isinstance(vif_warn['recommendation'], str) and len(vif_warn['recommendation']) > 0, (
        "VIF warning recommendation must be a non-empty string"
    )
    assert 'affected_strategies' in vif_warn, "VIF warning missing 'affected_strategies'"
    assert isinstance(vif_warn['affected_strategies'], list) and len(vif_warn['affected_strategies']) > 0, (
        "VIF warning affected_strategies must be a non-empty list"
    )
