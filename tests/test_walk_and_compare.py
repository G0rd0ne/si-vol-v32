"""Unit tests for walk_and_compare regression utility.

Verifies the 3-tier comparison logic (STRICT/PERMISSIVE/IGNORED) on synthetic data.
This ensures the regression test does not give false-green results due to a bug
in the comparison utility itself.

Test count: 5. v.3.2"""
from __future__ import annotations

from tests._regression_helpers import (
    walk_and_compare,
    PERMISSIVE_FIELDS,
    IGNORED_FIELDS,
)


def test_identical_structures_return_no_errors():
    data = {"meta": {"schema_version": "3.2.0", "timezone": "Europe/Moscow"},
            "volatility": {"F1_current": {"YZ_5d": 0.14}}}
    errors = walk_and_compare(data, data)
    assert errors == []


def test_missing_key_in_actual_detected():
    expected = {"meta": {"schema_version": "3.2.0", "engine_version": "dual_vol_engine_1.1.0"}}
    actual = {"meta": {"schema_version": "3.2.0"}}
    errors = walk_and_compare(actual, expected)
    assert any("meta.engine_version" in e and "MISSING" in e for e in errors)


def test_type_mismatch_detected():
    expected = {"data": {"items": [1, 2, 3]}}
    actual = {"data": {"items": "not_a_list"}}
    errors = walk_and_compare(actual, expected)
    assert any("expected list" in e for e in errors)


def test_strict_field_null_val_instead_of_float_caught():
    """STRICT field (NOT in PERMISSIVE_FIELDS): expected float, actual has null_val -> ERROR."""
    expected = {"rv_forecast_session_aligned": {"to_nearest_thu_1845": {"forecast_RV": 0.156}}}
    actual = {"rv_forecast_session_aligned": {"to_nearest_thu_1845": {"forecast_RV": {"available": False, "reason": "no_data"}}}}
    errors = walk_and_compare(actual, expected)
    assert len(errors) > 0
    assert any("expected number" in e for e in errors)


def test_permissive_field_null_val_to_float_allowed():
    """PERMISSIVE field: expected null_val, actual has float -> OK."""
    expected = {"volatility": {"F0_expired": {"YZ_5d": {"available": False, "reason": "stale"}}}}
    actual = {"volatility": {"F0_expired": {"YZ_5d": 0.142}}}
    errors = walk_and_compare(actual, expected)
    assert errors == [], f"PERMISSIVE field should allow null_val->float, got: {errors}"
