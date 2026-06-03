"""Tests for si_vol/analytics/gap_regime.py. v.3.2"""
from __future__ import annotations

import pytest

from si_vol.analytics.gap_regime import _analyze_regime_transition


def test_regime_transition_detected():
    gap_data = {
        "F1_current": {
            "5d": {
                "frequency_pct": 9.4,
                "amplitude_avg": 1.22,
                "directional_bias": {"bias_label": "symmetric"},
            },
            "20d": {
                "frequency_pct": 7.4,
                "amplitude_avg": 1.53,
                "directional_bias": {"bias_label": "symmetric"},
            },
            "60d": {
                "frequency_pct": 3.8,
                "amplitude_avg": 1.69,
                "directional_bias": {"bias_label": "strong_downside_bias"},
            },
        }
    }
    result = _analyze_regime_transition(gap_data)

    assert result["detected"] is True
    assert result["gap_character"] == "frequent_small"
    assert result["strategic_implications"]["short_gamma_risk"] == "moderate"
    assert result["strategic_implications"]["strike_adjustment"] == "widen_put"


def test_regime_transition_not_detected_symmetric_background():
    """No transition when 60d bias is already symmetric."""
    gap_data = {
        "F1_current": {
            "5d": {
                "frequency_pct": 12.0,
                "amplitude_avg": 1.5,
                "directional_bias": {"bias_label": "symmetric"},
            },
            "20d": {
                "frequency_pct": 8.0,
                "amplitude_avg": 1.4,
                "directional_bias": {"bias_label": "symmetric"},
            },
            "60d": {
                "frequency_pct": 5.0,
                "amplitude_avg": 1.3,
                "directional_bias": {"bias_label": "symmetric"},
            },
        }
    }
    result = _analyze_regime_transition(gap_data)
    # bias_shift requires 60d != symmetric, so transition should NOT be detected
    assert result["detected"] is False


def test_regime_transition_no_gaps():
    """When all amplitudes are zero, gap_character should be 'no_gaps'."""
    gap_data = {
        "F1_current": {
            "5d": {
                "frequency_pct": 0.0,
                "amplitude_avg": 0.0,
                "directional_bias": {"bias_label": "symmetric"},
            },
            "20d": {
                "frequency_pct": 0.0,
                "amplitude_avg": 0.0,
                "directional_bias": {"bias_label": "symmetric"},
            },
            "60d": {
                "frequency_pct": 0.0,
                "amplitude_avg": 0.0,
                "directional_bias": {"bias_label": "symmetric"},
            },
        }
    }
    result = _analyze_regime_transition(gap_data)
    assert result["gap_character"] == "no_gaps"


def test_regime_transition_missing_f1_current():
    """Graceful handling when F1_current is absent."""
    result = _analyze_regime_transition({})
    assert isinstance(result, dict)
    assert "detected" in result
    assert result["detected"] is False


def test_regime_transition_none_values_in_windows():
    """Graceful handling when window dicts contain None instead of sub-dicts."""
    gap_data = {
        "F1_current": {
            "5d": None,
            "20d": None,
            "60d": None,
        }
    }
    result = _analyze_regime_transition(gap_data)
    assert isinstance(result, dict)
    assert "detected" in result


def test_regime_transition_output_keys():
    """Ensure all required keys are always present in the output."""
    result = _analyze_regime_transition({})
    required_keys = {
        "detected", "strength", "gap_character",
        "from", "to", "intermediate", "strategic_implications",
    }
    assert required_keys.issubset(result.keys())

    implication_keys = {
        "short_gamma_risk", "strike_adjustment",
        "theta_decay_assumption", "transition_confirmed_20d",
    }
    assert implication_keys.issubset(result["strategic_implications"].keys())


def test_regime_transition_strength_capped_at_one():
    """Strength score must never exceed 1.0."""
    gap_data = {
        "F1_current": {
            "5d": {
                "frequency_pct": 100.0,
                "amplitude_avg": 5.0,
                "directional_bias": {"bias_label": "symmetric"},
            },
            "20d": {
                "frequency_pct": 50.0,
                "amplitude_avg": 3.0,
                "directional_bias": {"bias_label": "symmetric"},
            },
            "60d": {
                "frequency_pct": 1.0,
                "amplitude_avg": 1.0,
                "directional_bias": {"bias_label": "strong_downside_bias"},
            },
        }
    }
    result = _analyze_regime_transition(gap_data)
    assert result["strength"] <= 1.0
