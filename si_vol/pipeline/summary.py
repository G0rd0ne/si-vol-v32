"""Data summary report generator for pipeline JSON output. v.3.2"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any

from si_vol.config import get_logger
from si_vol.helpers import is_null

__all__ = ["summarize_json_data", "print_summary_report"]

log = get_logger(__name__)


def _count_valid_metrics(metrics: dict) -> int:
    return sum(1 for k, v in metrics.items() if not is_null(v) and not k.startswith("_"))


def summarize_json_data(json_path: Path) -> dict[str, Any]:
    """Reads pipeline JSON and produces section-by-section status summary."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    report: dict[str, Any] = {
        "meta": {
            "calculation_id": data["meta"]["calculation_id"],
            "query_date": data["meta"]["query_date"],
            "schema_version": data["meta"]["schema_version"],
        },
        "sections": {},
    }

    # 1. Contracts
    contracts = data.get("contracts", {})
    report["sections"]["contracts"] = {
        "status": "✅ OK" if len(contracts) == 3 else "⚠️ INCOMPLETE",
        "summary": (
            f"F0={contracts.get('F0_expired', {}).get('ticker', 'missing')}, "
            f"F1={contracts.get('F1_current', {}).get('ticker', 'missing')}, "
            f"F2={contracts.get('F2_next', {}).get('ticker', 'missing')}"
        ),
    }

    # 2. Volume Analysis
    vol_analysis = data.get("volume_analysis", {})
    avg_vol = vol_analysis.get("avg_volume_5d_F1")
    vol_ratio = vol_analysis.get("volume_ratio_f1_f2")
    vol_status = "✅ OK" if (
        avg_vol is not None and not is_null(avg_vol)
        and vol_ratio is not None and not is_null(vol_ratio)
    ) else "⚠️ INCOMPLETE"
    report["sections"]["volume_analysis"] = {
        "status": vol_status,
        "summary": (
            f"F1 avg_vol={avg_vol}, F1/F2 ratio={vol_ratio}, "
            f"F2 reliability={vol_analysis.get('f2_reliability_label')}"
        ),
    }

    # 3. Data Quality
    dq = data.get("data_quality", {})
    warnings_list = dq.get("warnings", [])
    warnings_count = len(warnings_list)
    aligned_bars = dq.get("aligned_bars_f1_f2")
    critical_warnings = sum(1 for w in warnings_list if isinstance(w, dict) and w.get("severity") == "critical")
    dq_status = "✅ OK" if aligned_bars and aligned_bars >= 21 else "❌ INSUFFICIENT"
    report["sections"]["data_quality"] = {
        "status": dq_status,
        "summary": f"{warnings_count} warnings ({critical_warnings} critical), aligned_bars={aligned_bars}",
        "warnings": [
            {"code": w.get("code"), "severity": w.get("severity")}
            for w in warnings_list if isinstance(w, dict)
        ],
    }

    # 4. Volatility
    volatility = data.get("volatility", {})
    f0_count = _count_valid_metrics(volatility.get("F0_expired", {}))
    f1_count = _count_valid_metrics(volatility.get("F1_current", {}))
    f2_count = _count_valid_metrics(volatility.get("F2_next", {}))
    vol_status_2 = "✅ OK" if f1_count >= 10 and f2_count >= 10 else "⚠️ INCOMPLETE"
    report["sections"]["volatility"] = {
        "status": vol_status_2,
        "summary": f"F0: {f0_count} metrics, F1: {f1_count} metrics, F2: {f2_count} metrics",
    }

    # 5. RV Forecast
    rv_forecast = data.get("rv_forecast_session_aligned", {})
    f1_forecast = rv_forecast.get("to_nearest_thu_1845", {})
    f2_forecast = rv_forecast.get("to_next_thu_1845", {})
    rv_status = "✅ OK" if (
        isinstance(f1_forecast, dict) and isinstance(f2_forecast, dict)
        and f1_forecast.get("available") and f2_forecast.get("available")
    ) else "⚠️ INCOMPLETE"
    f1_rv = f1_forecast.get("forecast_RV") if isinstance(f1_forecast, dict) else None
    f2_rv = f2_forecast.get("forecast_RV") if isinstance(f2_forecast, dict) else None
    f1_target = f1_forecast.get("target_datetime", "N/A") if isinstance(f1_forecast, dict) else "N/A"
    f2_target = f2_forecast.get("target_datetime", "N/A") if isinstance(f2_forecast, dict) else "N/A"
    report["sections"]["rv_forecast"] = {
        "status": rv_status,
        "summary": (
            f"Nearest Thu 18:45 ({f1_target}): RV={f1_rv}, "
            f"Next Thu 18:45 ({f2_target}): RV={f2_rv}"
        ),
        "nearest_thursday": {
            "target_datetime": f1_target,
            "forecast_RV": f1_rv,
            "fractional_days": f1_forecast.get("fractional_trading_days") if isinstance(f1_forecast, dict) else None,
        },
        "next_thursday": {
            "target_datetime": f2_target,
            "forecast_RV": f2_rv,
            "fractional_days": f2_forecast.get("fractional_trading_days") if isinstance(f2_forecast, dict) else None,
        },
    }

    # 7. Gap Analysis
    gap_analysis = data.get("gap_analysis", {})
    gap_contracts = list(gap_analysis.keys())
    gap_windows = [
        w for w in ["5d", "20d", "60d"]
        if gap_contracts and all(w in gap_analysis.get(c, {}) for c in gap_contracts)
    ]
    gap_status = "✅ OK" if len(gap_contracts) == 3 and len(gap_windows) == 3 else "⚠️ INCOMPLETE"
    report["sections"]["gap_analysis"] = {
        "status": gap_status,
        "summary": f"{len(gap_contracts)} contracts × {len(gap_windows)} windows",
    }

    # 8. Cross Contract Metrics
    cross_metrics = data.get("cross_contract_metrics", {})
    basis_vol_20d = cross_metrics.get("basis_vol_20d")
    stress = cross_metrics.get("front_specific_stress", {})
    stress_label = stress.get("label") if isinstance(stress, dict) else None
    cross_status = "✅ OK" if (
        basis_vol_20d is not None and not is_null(basis_vol_20d)
        and stress_label is not None and stress_label != "unknown"
    ) else "⚠️ INCOMPLETE"
    report["sections"]["cross_contract_metrics"] = {
        "status": cross_status,
        "summary": (
            f"basis_vol_20d={basis_vol_20d}, "
            f"spread_20d={cross_metrics.get('spread_f1_f2_YZ_20d')}, "
            f"stress={stress_label}"
        ),
    }

    # 9. State Labels
    state_labels = data.get("state_labels", {})
    unknown_count = sum(1 for v in state_labels.values() if v == "unknown")
    state_status = "✅ OK" if unknown_count == 0 else f"⚠️ {unknown_count} unknown"
    report["sections"]["state_labels"] = {
        "status": state_status,
        "summary": (
            f"vol_regime={state_labels.get('vol_regime')}, "
            f"basis_vol_label={state_labels.get('basis_vol_label')}, "
            f"front_specific_stress={state_labels.get('front_specific_stress')}"
        ),
    }

    # 10. Volume Ratio Historical Analysis
    vol_ratio_hist = data.get("volume_ratio_historical", {})
    current_ratio = vol_ratio_hist.get("current_ratio_pct")
    historical_avg = vol_ratio_hist.get("historical_avg_pct")
    historical_std = vol_ratio_hist.get("historical_std_pct")
    z_score = vol_ratio_hist.get("z_vs_history")
    interpretation = vol_ratio_hist.get("interpretation", "N/A")
    cur_valid = current_ratio if not is_null(current_ratio) else None
    hist_avg_valid = historical_avg if not is_null(historical_avg) else None
    z_valid = z_score if not is_null(z_score) else None
    vrh_status = "✅ OK" if (
        cur_valid is not None and hist_avg_valid is not None and z_valid is not None
    ) else "⚠️ INCOMPLETE"
    report["sections"]["volume_ratio_analysis"] = {
        "status": vrh_status,
        "summary": (
            f"Current F2/F1={cur_valid}%, Historical avg={hist_avg_valid}%±{historical_std}, "
            f"z-score={z_valid}"
        ),
        "current_ratio_pct": cur_valid,
        "historical_avg_pct": hist_avg_valid,
        "historical_std_pct": historical_std,
        "z_score": z_valid,
        "interpretation": interpretation,
        "note": vol_ratio_hist.get("note", ""),
    }

    # 11. HAR Analysis (v3.0.0)
    har_an = data.get("har_analysis", {})
    har_status = "✅ OK" if isinstance(har_an, dict) and "latest_components" in har_an else "⚠️ INCOMPLETE"
    ols_log = har_an.get("ols_log", {}) if isinstance(har_an, dict) else {}
    r_sq = ols_log.get("r_squared") if isinstance(ols_log, dict) else None
    bt_log = har_an.get("backtest_summary", {}).get("log", {}) if isinstance(har_an, dict) else {}
    rho = bt_log.get("spearman_rho")
    cov_68 = bt_log.get("coverage_68")
    cov_90 = bt_log.get("coverage_90")
    qr_available = isinstance(har_an.get("quantile_regression"), dict) and "coefficients" in har_an.get("quantile_regression", {})
    report["sections"]["har_analysis"] = {
        "status": har_status,
        "summary": (
            f"RV source={har_an.get('rv_source', 'N/A')}, "
            f"Log-HAR R²={r_sq}, Spearman ρ={rho}, "
            f"Coverage 68%={cov_68}, 90%={cov_90}, "
            f"QR={'available' if qr_available else 'unavailable'}"
        ),
        "ols_log_r_squared": r_sq,
        "backtest_spearman_rho": rho,
        "coverage_68": cov_68,
        "coverage_90": cov_90,
        "quantile_regression": "available" if qr_available else "unavailable",
    }

    # 12. Overall Status
    all_statuses = [s["status"] for s in report["sections"].values()]
    critical_fails = sum(1 for s in all_statuses if "❌" in s)
    warnings = sum(1 for s in all_statuses if "⚠️" in s)
    if critical_fails > 0:
        report["overall_status"] = "❌ FAILED"
    elif warnings > 0:
        report["overall_status"] = f"⚠️ PARTIAL ({warnings} warnings)"
    else:
        report["overall_status"] = "✅ COMPLETE"

    return report


def print_summary_report(report: dict[str, Any]) -> None:
    """Pretty-prints summary report to stdout (used by CLI, not by tests)."""
    print("\n" + "=" * 80)
    print(f"DATA SUMMARY REPORT — {report['meta']['calculation_id']}")
    print(f"Query Date: {report['meta']['query_date']} | Schema: {report['meta']['schema_version']}")
    print("=" * 80)
    print(f"\nOVERALL STATUS: {report['overall_status']}\n")
    print("-" * 80)
    for section_name, section_data in report["sections"].items():
        status_icon = section_data["status"]
        summary = section_data["summary"]
        print(f"{status_icon:12} | {section_name:30} | {summary}")
        if "warnings" in section_data and section_data["warnings"]:
            for w in section_data["warnings"]:
                print(f"             └─ {w['severity']:8} {w['code']}")
        if section_name == "rv_forecast" and "nearest_thursday" in section_data:
            nearest = section_data["nearest_thursday"]
            next_thu = section_data["next_thursday"]
            print(f"             └─ Nearest Thu: {nearest['target_datetime']} → RV={nearest['forecast_RV']} ({nearest['fractional_days']} trading days)")
            print(f"             └─ Next Thu:    {next_thu['target_datetime']} → RV={next_thu['forecast_RV']} ({next_thu['fractional_days']} trading days)")
        if section_name == "volume_ratio_analysis" and "z_score" in section_data:
            print(f"             └─ Interpretation: {section_data['interpretation']}")
            if section_data.get("note"):
                print(f"             └─ Note: {section_data['note']}")
    print("-" * 80)
    print()
