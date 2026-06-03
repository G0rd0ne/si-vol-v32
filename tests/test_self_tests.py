"""v.3.2: Self-tests unit tests using synthetic data (no golden fixture dependency)."""
import copy
import pytest
from si_vol.pipeline.self_tests import run_self_tests


def _make_valid_output() -> dict:
    """Minimal valid pipeline output dict that passes all self-tests."""
    return {
        "volatility": {
            "F1_current": {
                "semivar_up_5d": 0.075,
                "vol_of_vol_5d": 0.20,
            },
        },
        "semivar_asymmetry": {
            "F1_5d": {"label": "moderate_downside"},
        },
        "gap_analysis": {
            "F1_current": {"5d": {}, "20d": {}, "60d": {}},
        },
        "data_quality": {
            "warnings": [],
        },
        "har_analysis": {
            "rv_source": "rogers_satchell_daily_var",
            "latest_components": {"RV_1d": 0.001, "RV_5d": 0.001, "RV_20d": 0.001},
        },
        "state_labels": {
            "overall_market_state": "tense",
            "strategy_hint": "cautious",
            "confidence_level": "low",
            "label_conflicts": [],
            "regime_changed": False,
            "regime_persistence_days": 5,
        },
        "regime_classification": {
            "regime_changed": False,
            "previous_level": "normal",
            "previous_dynamics": "stable",
        },
        "volume_ratio_historical": {"z_vs_history": -0.5},
    }


def _make_valid_rv() -> dict:
    """Minimal valid rv_forecast_session_aligned dict."""
    return {
        "to_nearest_thu_1845": {
            "forecast_RV": 0.1345,
            "HAR_forecast": {"available": True, "forecast_RV": 0.14},
            "EWMA_forecast": {"available": True, "forecast_RV": 0.13},
            "HAR_vs_EWMA_spread_pp": 1.0,
        },
    }





@pytest.fixture
def base_output():
    return _make_valid_output()


@pytest.fixture
def base_rv():
    return _make_valid_rv()


def test_positive_no_errors(base_output, base_rv):
    errs = run_self_tests(base_output, base_rv)
    assert errs == [], f"Expected zero errors on valid synthetic output, got: {errs}"


def test_t1_missing_forecast_rv(base_output):
    errs = run_self_tests(base_output, {})
    assert any("T1" in e for e in errs)


def test_t1_none_forecast_rv(base_output):
    bad_rv = {"to_nearest_thu_1845": {"forecast_RV": None}}
    errs = run_self_tests(base_output, bad_rv)
    assert any("T1" in e for e in errs)


def test_t3_missing_volume_ratio_historical(base_output, base_rv):
    bad = copy.deepcopy(base_output)
    bad.pop("volume_ratio_historical", None)
    errs = run_self_tests(bad, base_rv)
    assert any("T3" in e for e in errs)


def test_t4_warnings_not_list(base_output, base_rv):
    bad = copy.deepcopy(base_output)
    bad.setdefault("data_quality", {})["warnings"] = "not a list"
    errs = run_self_tests(bad, base_rv)
    assert any("T4" in e for e in errs)


def test_t5_semivar_zero_without_extreme_downside(base_output, base_rv):
    bad = copy.deepcopy(base_output)
    bad.setdefault("volatility", {}).setdefault("F1_current", {})["semivar_up_5d"] = 0.0
    bad.setdefault("semivar_asymmetry", {})["F1_5d"] = {"label": "symmetric"}
    errs = run_self_tests(bad, base_rv)
    assert any("T5" in e for e in errs)


def test_t5_semivar_zero_with_extreme_downside_ok(base_output, base_rv):
    bad = copy.deepcopy(base_output)
    bad.setdefault("volatility", {}).setdefault("F1_current", {})["semivar_up_5d"] = 0.0
    bad.setdefault("semivar_asymmetry", {})["F1_5d"] = {"label": "extreme_downside"}
    errs = run_self_tests(bad, base_rv)
    assert not any("T5" in e for e in errs)


def test_t6_non_string_window_key(base_output, base_rv):
    bad = copy.deepcopy(base_output)
    bad["gap_analysis"] = {"F1_current": {5: {}}}
    errs = run_self_tests(bad, base_rv)
    assert any("T6" in e for e in errs)


def test_t7_vov_high_without_vomma_warning(base_output, base_rv):
    bad = copy.deepcopy(base_output)
    bad.setdefault("volatility", {}).setdefault("F1_current", {})["vol_of_vol_5d"] = 0.5
    bad.setdefault("data_quality", {})["warnings"] = []
    errs = run_self_tests(bad, base_rv)
    assert any("T7" in e for e in errs)


def test_t8_spread_arithmetic_violation(base_output):
    bad_rv = {
        "to_nearest_thu_1845": {
            "forecast_RV": 0.156,
            "HAR_forecast": {"available": True, "forecast_RV": 0.16},
            "EWMA_forecast": {"available": True, "forecast_RV": 0.15},
            "HAR_vs_EWMA_spread_pp": 5.0,
        }
    }
    errs = run_self_tests(base_output, bad_rv)
    assert any("T8" in e for e in errs)


def test_t8_spread_arithmetic_consistent_ok(base_output):
    bad_rv = {
        "to_nearest_thu_1845": {
            "forecast_RV": 0.156,
            "HAR_forecast": {"available": True, "forecast_RV": 0.16},
            "EWMA_forecast": {"available": True, "forecast_RV": 0.15},
            "HAR_vs_EWMA_spread_pp": 1.0,
        }
    }
    errs = run_self_tests(base_output, bad_rv)
    assert not any("T8" in e for e in errs)


# ---------------------------------------------------------------------------
# T9 [v3.0.0]: har_analysis must be present
# ---------------------------------------------------------------------------

def test_t9_har_analysis_missing(base_rv):
    bad = {"data_quality": {"warnings": []}}
    errs = run_self_tests(bad, base_rv)
    assert any("T9" in e for e in errs)


def test_t9_har_analysis_missing_subkeys(base_rv):
    bad = {
        "data_quality": {"warnings": []},
        "har_analysis": {"some_key": "value"},  # missing rv_source and latest_components
    }
    errs = run_self_tests(bad, base_rv)
    assert any("T9" in e for e in errs)


def test_t9_har_analysis_ok(base_rv):
    good = {
        "data_quality": {"warnings": []},
        "har_analysis": {
            "rv_source": "rogers_satchell_daily_var",
            "latest_components": {"RV_1d": 0.001, "RV_5d": 0.001, "RV_20d": 0.001},
        },
    }
    errs = run_self_tests(good, base_rv)
    assert not any("T9" in e for e in errs)
