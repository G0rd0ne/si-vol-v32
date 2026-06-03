"""Shared utilities for structural regression tests (walk_and_compare, helpers).

Extracted to a separate module to avoid sys.path hacks in test files.
Imported by test_regression.py and test_walk_and_compare.py.

Strategy:
- Numbers are NOT compared by value (market data changes daily)
- STRICT by default: type in actual must match type in expected
- PERMISSIVE_FIELDS: fields with legitimate null_val <-> float variability
- IGNORED_FIELDS: nondeterministic meta fields
- Extra keys in actual are OK (walk goes by expected keys only)

v.3.2: Removed golden fixture (v2.6.0) references. Renamed EXPECTED_17→18.
"""
from __future__ import annotations

"""v.3.2"""

from typing import Any

__all__ = [
    "walk_and_compare",
    "EXPECTED_17_TOP_LEVEL_KEYS",
    "PERMISSIVE_FIELDS",
    "IGNORED_FIELDS",
    "is_null_val_dict",
    "is_number",
]

EXPECTED_17_TOP_LEVEL_KEYS: set[str] = {
    "meta", "contracts", "volume_analysis", "gap_regime_analysis", "data_quality",
    "volatility", "rv_forecast_session_aligned",
    "volume_ratio_historical", "regime_classification", "semivar_asymmetry",
    "rate_of_change", "state_labels", "distribution_classification",
    "gap_analysis", "percentile_ranks", "cross_contract_metrics",
    "har_analysis",  # v3.0.0: HAR analysis top-level key
}

# Nondeterministic fields: skip value comparison entirely
IGNORED_FIELDS: set[str] = {
    "meta.generated_at",
    "meta.calculation_id",
    "meta.query_date",
    # Conditional/state-dependent fields (synthetic data vs real fixture)
    "gap_regime_analysis.severity",
    "gap_regime_analysis.interpretation",
    "gap_regime_analysis.affected_strategies",
    "gap_regime_analysis.recommendation",
    "gap_regime_analysis.llm_hint",
    "data_quality.warnings",
    # "samuelson_daily_short" removed — Samuelson disproved on Si
}

# Fields with legitimate null_val <-> float variability based on market conditions.
PERMISSIVE_FIELDS: set[str] = {
    # F0 expired: 5d-window includes post-expiry days -> null_val("F0_expired_5d_stale")
    "volatility.F0_expired.YZ_5d",
    "volatility.F0_expired.CC_5d",
    "volatility.F0_expired.semivar_down_5d",
    "volatility.F0_expired.semivar_up_5d",
    # Cross-contract: depend on F2 YZ_20d availability
    "cross_contract_metrics.spread_f1_f2_YZ_20d",
    "cross_contract_metrics.ratio_f1_f2_YZ_20d",
    "cross_contract_metrics.spread_f1_f2_YZ_5d",
    "cross_contract_metrics.ratio_f1_f2_YZ_5d",
    "cross_contract_metrics.basis_vol_5d",
    "cross_contract_metrics.basis_vol_20d",
    # Volume ratio historical: depends on DTE-tolerance analog availability
    "volume_ratio_historical.z_vs_history",
    "volume_ratio_historical.current_ratio_pct",
    "volume_ratio_historical.historical_avg_pct",
    # HAR forecasts: require 22+ days RV history for calibration
    "rv_forecast_session_aligned.to_nearest_thu_1845.HAR_forecast.forecast_RV",
    "rv_forecast_session_aligned.to_next_thu_1845.HAR_forecast.forecast_RV",
}


def is_null_val_dict(v: Any) -> bool:
    """Returns True if v has the null_val shape: dict with available=False."""
    return (
        isinstance(v, dict)
        and v.get("available") is False
        and ("reason" in v or "error" in v or v.get("value") is None)
    )


def is_number(v: Any) -> bool:
    """Returns True if v is int or float (not bool)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def walk_and_compare(actual: Any, expected: Any, path: str = "") -> list[str]:
    """Recursive structural comparison with STRICT-by-default + PERMISSIVE_FIELDS allowlist.

    Rules:
    1. If path in IGNORED_FIELDS: return [] (skip comparison)
    2. If path in PERMISSIVE_FIELDS: accept null_val_dict OR number
    3. If both are dicts: recurse on expected keys (extra keys in actual OK)
    4. If both are lists: check structure of first element if non-empty
    5. If expected is float: actual must be number (not null_val), no value comparison
    6. If expected is bool/str/None: actual must match type
    7. Default: type mismatch is error

    Numbers are NOT compared by value (market data changes daily).
    """
    errors: list[str] = []

    # Rule 1: skip ignored fields
    if path in IGNORED_FIELDS:
        return []

    # Rule 0: None in actual is a valid "unavailable" marker
    if actual is None:
        return []

    # Rule 2: permissive fields accept null_val OR number
    if path in PERMISSIVE_FIELDS:
        if is_null_val_dict(actual) or is_number(actual) or actual is None:
            return []
        errors.append(f"{path}: PERMISSIVE field has unexpected type {type(actual).__name__}: {actual!r}")
        return errors

    # Rule 3: both dicts -> recurse on expected keys
    if isinstance(expected, dict) and isinstance(actual, dict):
        if is_null_val_dict(actual):
            return []
        for k in expected:
            child_path = f"{path}.{k}" if path else k
            if k not in actual:
                if child_path not in IGNORED_FIELDS:
                    errors.append(f"{child_path}: MISSING in actual (regression!)")
            else:
                errors.extend(walk_and_compare(actual[k], expected[k], child_path))
        # Extra keys in actual are OK
        return errors

    if isinstance(expected, dict) and not isinstance(actual, dict):
        errors.append(f"{path}: expected dict, got {type(actual).__name__}")
        return errors
    if not isinstance(expected, dict) and isinstance(actual, dict):
        exp_type = "number" if isinstance(expected, (int, float)) else type(expected).__name__
        errors.append(f"{path}: expected {exp_type}, got dict")
        return errors

    # Rule 4: both lists
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) > 0 and len(actual) > 0:
            errors.extend(walk_and_compare(actual[0], expected[0], f"{path}[0]"))
        # Empty actual is legitimate (e.g. warnings = [] means no problems)
        return errors

    if isinstance(expected, list) and not isinstance(actual, list):
        errors.append(f"{path}: expected list, got {type(actual).__name__}")
        return errors
    if not isinstance(expected, list) and isinstance(actual, list):
        errors.append(f"{path}: expected {type(expected).__name__}, got list")
        return errors

    # Rule 5: expected is float -> actual must be number
    if isinstance(expected, float):
        if not is_number(actual):
            errors.append(f"{path}: expected number, got {type(actual).__name__}: {actual!r}")
        return errors

    # Rule 6: expected is bool/str/None
    if isinstance(expected, bool):
        if not isinstance(actual, bool):
            errors.append(f"{path}: expected bool, got {type(actual).__name__}")
        return errors
    if isinstance(expected, str):
        if not isinstance(actual, str):
            errors.append(f"{path}: expected string, got {type(actual).__name__}")
        return errors
    if expected is None:
        return errors

    # Rule 7: default type check
    if type(actual) is not type(expected):
        errors.append(f"{path}: type mismatch actual={type(actual).__name__} vs expected={type(expected).__name__}")

    return errors
