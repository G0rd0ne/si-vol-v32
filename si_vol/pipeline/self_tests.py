"""Integrity self-tests for pipeline JSON output. v.3.2"""
from __future__ import annotations
from typing import Any
from si_vol.config import get_logger
from si_vol.helpers import vscalar

__all__ = ["run_self_tests"]

log = get_logger(__name__)


def run_self_tests(
    output: dict[str, Any],
    rv_forecast_session: dict[str, Any],
) -> list[str]:
    """Runs integrity checks on pipeline output JSON.

    Returns list of error strings (empty if all checks pass).
    """
    errs: list[str] = []

    # T1 fix [CO46]: structured access instead of fragile str() search.
    nearest = rv_forecast_session.get("to_nearest_thu_1845", {})
    if not isinstance(nearest, dict) or nearest.get("forecast_RV") is None:
        errs.append("T1_forecast_rv_present: forecast_RV missing or None in to_nearest_thu_1845")

    if "volume_ratio_historical" not in output:
        errs.append("T3: volume_ratio_historical отсутствует")

    dq = output.get("data_quality", {}).get("warnings", [])
    if not isinstance(dq, list):
        errs.append("T4: data_quality.warnings должен быть list")

    f1_vd = output.get("volatility", {}).get("F1_current", {})
    sup = f1_vd.get("semivar_up_5d")
    if sup == 0.0:
        asym = output.get("semivar_asymmetry", {}).get("F1_5d", {})
        if asym.get("label") != "extreme_downside":
            errs.append("T5: semivar_up_5d=0.0 но label != extreme_downside")

    ga = output.get("gap_analysis", {})
    for contract_key in ga:
        for w_key in ga[contract_key]:
            if not isinstance(w_key, str) or not w_key.endswith("d"):
                errs.append(f"T6: gap_analysis[{contract_key}] нестроковый ключ: {w_key!r}")
                break

    vov_5d = vscalar(output.get("volatility", {}).get("F1_current", {}), "vol_of_vol_5d")
    if vov_5d is not None and vov_5d > 0.40:
        codes = [w.get("code") for w in dq if isinstance(w, dict)]
        if "VOMMA_RISK_HIGH" not in codes:
            errs.append("T7: VoV > 0.40 но VOMMA_RISK_HIGH отсутствует")

    # T8 [Q9]: HAR_vs_EWMA_spread_pp arithmetic consistency check.
    # Catches formula typos and r_vol/r_pct rounding-domain drift.
    if isinstance(nearest, dict):
        har = nearest.get("HAR_forecast", {})
        ewma = nearest.get("EWMA_forecast", {})
        spread_pp = nearest.get("HAR_vs_EWMA_spread_pp")
        if (isinstance(har, dict) and isinstance(ewma, dict)
                and har.get("available") and ewma.get("available")
                and spread_pp is not None):
            har_rv = har.get("forecast_RV")
            ewma_rv = ewma.get("forecast_RV")
            if har_rv is not None and ewma_rv is not None:
                expected_pp = round((har_rv - ewma_rv) * 100, 1)
                if abs(expected_pp - round(spread_pp, 1)) > 0.05:
                    errs.append(
                        f"T8_spread_arithmetic: spread_pp={spread_pp} "
                        f"!= expected~{expected_pp} (HAR={har_rv}, EWMA={ewma_rv})"
                    )

    # T9 [v3.0.0]: har_analysis must be present and contain key fields
    har_an = output.get("har_analysis")
    if har_an is None:
        errs.append("T9: har_analysis section missing from output")
    elif isinstance(har_an, dict):
        # Check it's not a null_val
        if har_an.get("available") is False:
            errs.append("T9: har_analysis is unavailable (insufficient data)")
        else:
            # Key structural fields should be present
            required_subkeys = ("rv_source", "latest_components")
            for sk in required_subkeys:
                if sk not in har_an:
                    errs.append(f"T9: har_analysis missing required sub-key '{sk}'")

    # v3.0.1D [Cluster D]: state_labels must contain new aggregated fields
    sl = output.get("state_labels")
    if isinstance(sl, dict):
        # Error 1.9: overall_market_state, strategy_hint, confidence_level
        for field in ("overall_market_state", "strategy_hint", "confidence_level", "label_conflicts"):
            if field not in sl:
                errs.append(f"T10_v3.0.1D: state_labels missing required field '{field}'")
        # Error 1.7: regime_changed, regime_persistence_days
        for field in ("regime_changed", "regime_persistence_days"):
            if field not in sl:
                errs.append(f"T10_v3.0.1D: state_labels missing required field '{field}'")
        # Error 1.9: overall_market_state must be from valid set
        valid_states = {"calm", "tense", "volatile", "crisis", "uncertain"}
        oms = sl.get("overall_market_state")
        if oms is not None and oms not in valid_states:
            errs.append(f"T10_v3.0.1D: state_labels.overall_market_state='{oms}' not in {valid_states}")
        # Error 1.9: confidence_level must be from valid set
        valid_conf = {"low", "medium", "high"}
        cl = sl.get("confidence_level")
        if cl is not None and cl not in valid_conf:
            errs.append(f"T10_v3.0.1D: state_labels.confidence_level='{cl}' not in {valid_conf}")

    # v3.0.1D [Cluster D]: regime_classification must contain hysteresis fields
    rc = output.get("regime_classification")
    if isinstance(rc, dict):
        for field in ("regime_changed", "previous_level", "previous_dynamics"):
            if field not in rc:
                errs.append(f"T11_v3.0.1D: regime_classification missing required field '{field}'")

    return errs
