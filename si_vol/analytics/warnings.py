"""Automated data quality warning generation.

v3.0.1A [Cluster A]: Added warnings for:
- LOW_R_SQUARED: R² < 0.15 in HAR model (Error 3)
- INSUFFICIENT_DATA: < 500 trading days in F1 (Error 8)
- HAR_LOW_STATISTICAL_POWER: OLS fitted on < 250 obs (Error 8)
- HAR_BETAS_IMPLAUSIBLE: negative betas or sum outside [0.5, 1.5] (Error 3) v.3.2"""
from __future__ import annotations
from typing import Any, Optional
from si_vol.config import ThresholdConfig, get_logger
from si_vol.helpers import vscalar, is_null
from si_vol.analytics.gap_regime import detect_emerging_gap_regime, build_enhanced_analysis

__all__ = ["build_data_quality_warnings"]

log = get_logger(__name__)

def build_data_quality_warnings(
    vol_data: dict, rv_forecast_session: dict, basis_vol_20: Optional[float],
    f2_rel_label: str, gap_analysis: dict, thr: ThresholdConfig,
    f1_trading_days: int = 0,          # v3.0.1A [Cluster A, Error 8]
    har_analysis: Optional[dict] = None,  # v3.0.1A [Cluster A, Error 3]
    dte_f1: Optional[int] = None,         # v3.0.1C [Cluster C, Error 1.8]
    state_labels: Optional[dict] = None,     # v3.0.1D [Cluster D, Error 1.9]
) -> list[dict[str, Any]]:
    """Generates structured data quality warnings."""
    warns: list[dict[str, Any]] = []
    vov_5d = vscalar(vol_data.get("F1", {}), "vol_of_vol_5d")
    if vov_5d is not None and vov_5d > thr.vov_elevated:
        warns.append({"code": "VOMMA_RISK_HIGH", "severity": "critical",
                      "message": f"F1 VoV_5d={vov_5d:.4f} > {thr.vov_elevated}. Delay short-vega.",
                      "affected_strategies": ["Iron Condor", "Iron Butterfly", "BWB", "Calendar"]})

    f1_fc = rv_forecast_session.get("to_nearest_thu_1845", {})
    f2_fc = rv_forecast_session.get("to_next_thu_1845", {})
    fc_f1 = f1_fc.get("forecast_RV") if isinstance(f1_fc, dict) else None
    fc_f2 = f2_fc.get("forecast_RV") if isinstance(f2_fc, dict) else None
    if fc_f1 is not None and fc_f2 is not None and abs(fc_f1 - fc_f2) < thr.forecast_identity_tol:
        warns.append({"code": "FORECAST_IDENTITY_F1_EQ_F2", "severity": "critical",
                      "message": f"forecast_RV F1={fc_f1:.6f} == F2={fc_f2:.6f}. Calendar kill-signal.",
                      "affected_strategies": ["Calendar"]})

    if basis_vol_20 is not None and basis_vol_20 > thr.basis_vol_elevated:
        warns.append({"code": "BASIS_VOL_HIGH", "severity": "warning",
                      "message": f"basis_vol_20d={basis_vol_20:.6f} > {thr.basis_vol_elevated}.",
                      "affected_strategies": ["Calendar"]})

    gap_regime = detect_emerging_gap_regime(gap_analysis, thr)
    if gap_regime.get("emerging"):
        # Attach enhanced_analysis so regime_details is self-contained for LLM consumers.
        gap_regime["enhanced_analysis"] = build_enhanced_analysis(gap_regime)
        sev_map = {"high": "critical", "moderate": "warning", "low-moderate": "warning", "low": "info"}
        warns.append({"code": "GAP_REGIME_EMERGING",
                      "severity": sev_map.get(gap_regime.get("severity", "low"), "warning"),
                      "message": f"Emerging gap regime: {gap_regime.get('regime_type')}. Freqs: 5d={gap_regime['metrics'].get('gap_5d')}%, 20d={gap_regime['metrics'].get('gap_20d')}%, 60d={gap_regime['metrics'].get('gap_60d')}%.",
                      "affected_strategies": gap_regime.get("affected_strategies", []),
                      "regime_details": gap_regime})

    f2_gap = gap_analysis.get("F2_next", {})
    f1_gap = gap_analysis.get("F1_current", {})
    f2_g5 = f2_gap.get("5d", {}) if isinstance(f2_gap, dict) else {}
    f1_g5 = f1_gap.get("5d", {}) if isinstance(f1_gap, dict) else {}
    freq_f2_5 = f2_g5.get("frequency_pct") if isinstance(f2_g5, dict) else None
    freq_f1_5 = f1_g5.get("frequency_pct") if isinstance(f1_g5, dict) else None
    if f2_rel_label == "reduced" and freq_f2_5 is not None and freq_f1_5 is not None and freq_f2_5 > freq_f1_5 * 1.5:
        warns.append({"code": "F2_GAP_LIQUIDITY_ARTIFACT", "severity": "warning",
                      "message": f"F2 gap_5d={freq_f2_5:.1f}% >> F1 gap_5d={freq_f1_5:.1f}% with reduced reliability.",
                      "affected_strategies": ["Calendar"]})

    # ── v3.0.1A [Cluster A] NEW WARNINGS ──────────────────────────────────

    # Error 8: Insufficient data (< 500 trading days)
    if 0 < f1_trading_days < 500:
        warns.append({
            "code": "INSUFFICIENT_DATA",
            "severity": "critical",
            "message": (
                f"F1 has only {f1_trading_days} trading days (< 500). "
                f"Low statistical power: HAR coefficients unstable, R² unreliable. "
                f"Expand dataset to ≥5 years for production-grade estimates."
            ),
            "affected_strategies": ["All volatility-dependent"],
        })
    elif 0 < f1_trading_days < 800:
        warns.append({
            "code": "MARGINAL_DATA",
            "severity": "warning",
            "message": (
                f"F1 has {f1_trading_days} trading days (500–799). "
                f"Statistical power is adequate but not optimal. "
                f"Expand to ≥1250 days (5 years) for robust HAR inference."
            ),
            "affected_strategies": ["Calendar", "Iron Condor"],
        })

    # Error 3: Low R² and model quality from har_analysis
    if har_analysis is not None and isinstance(har_analysis, dict) and not is_null(har_analysis):
        # Check log-HAR R² (preferred model)
        ols_log = har_analysis.get("ols_log", {})
        ols_raw = har_analysis.get("ols_raw", {})

        for label, ols_entry in [("log", ols_log), ("raw", ols_raw)]:
            if not isinstance(ols_entry, dict) or is_null(ols_entry):
                continue

            r_sq = ols_entry.get("r_squared")
            stat_power = ols_entry.get("statistical_power", "unknown")
            betas_plausible = ols_entry.get("betas_plausible", True)
            n_obs = ols_entry.get("n_obs", 0)
            n_rs_nan = ols_entry.get("n_rs_nan", 0)

            # Low R² warning (critical if < 0.15, warning if < 0.25)
            if r_sq is not None:
                if r_sq < 0.15:
                    warns.append({
                        "code": f"LOW_R_SQUARED_{label.upper()}",
                        "severity": "critical",
                        "message": (
                            f"HAR-{label} R² = {r_sq:.3f} (< 0.15). "
                            f"Model explains < 15% of RV variation — forecasts unreliable. "
                            f"Possible causes: insufficient data, structural breaks, "
                            f"or HAR misspecification. Do NOT trust point forecasts for premium analysis."
                        ),
                        "affected_strategies": ["Calendar", "Iron Condor", "BWB"],
                    })
                elif r_sq < 0.25:
                    warns.append({
                        "code": f"BELOW_TARGET_R_SQUARED_{label.upper()}",
                        "severity": "warning",
                        "message": (
                            f"HAR-{label} R² = {r_sq:.3f} (0.15–0.25). "
                            f"Model has marginal predictive power. Use with caution for premium decisions."
                        ),
                        "affected_strategies": ["Calendar", "Iron Condor"],
                    })

            # Implausible betas warning
            if not betas_plausible:
                coeffs = ols_entry.get("coefficients", {})
                beta_sum = sum(
                    coeffs.get(k, 0.0)
                    for k in ("RV_1d", "RV_5d", "RV_20d")
                    if isinstance(coeffs.get(k), (int, float))
                )
                has_negative = any(
                    coeffs.get(k, 0.0) < 0
                    for k in ("RV_1d", "RV_5d", "RV_20d")
                    if isinstance(coeffs.get(k), (int, float))
                )
                reason_parts = []
                if has_negative:
                    reason_parts.append("negative beta(s) — violates RV persistence")
                if not (0.5 <= beta_sum <= 1.5):
                    reason_parts.append(f"beta sum = {beta_sum:.3f} outside [0.5, 1.5]")
                warns.append({
                    "code": f"HAR_BETAS_IMPLAUSIBLE_{label.upper()}",
                    "severity": "warning",
                    "message": (
                        f"HAR-{label} betas are implausible: {', '.join(reason_parts)}. "
                        f"Model may be overfitting noise or structurally misspecified."
                    ),
                    "affected_strategies": ["All HAR-dependent"],
                })

            # Low statistical power warning
            if stat_power == "low":
                warns.append({
                    "code": f"HAR_LOW_STATISTICAL_POWER_{label.upper()}",
                    "severity": "warning",
                    "message": (
                        f"HAR-{label} fitted on {n_obs} observations (< 250). "
                        f"Low statistical power — coefficient estimates unreliable. "
                        f"Expand dataset for production use."
                    ),
                    "affected_strategies": ["All HAR-dependent"],
                })

            # RS NaN data loss warning (v3.0.1A, Error 2 aftermath)
            if n_rs_nan > 0 and n_obs > 0:
                loss_pct = n_rs_nan / (n_obs + n_rs_nan) * 100
                if loss_pct > 10:
                    warns.append({
                        "code": f"RS_DATA_LOSS_{label.upper()}",
                        "severity": "warning",
                        "message": (
                            f"{n_rs_nan} RS daily variances are NaN ({loss_pct:.1f}% data loss). "
                            f"These are micro-range days where RS cannot estimate variance. "
                            f"Consider hybrid RS/CC estimator for these days."
                        ),
                        "affected_strategies": ["All HAR-dependent"],
                    })

            # 233fix [P1]: VIF multicollinearity warning
            if isinstance(ols_entry, dict) and ols_entry.get("vif_flagged"):
                vif_max_val = ols_entry.get("vif_max")
                warns.append({
                    "code": f"HAR_VIF_HIGH_{label.upper()}",
                    "severity": "warning",
                    "message": (
                        f"HAR-{label} VIF_max = {vif_max_val:.1f} (>=10). "
                        f"Multicollinearity detected: HAR components (RV_1d, RV_5d, RV_20d) "
                        f"are nested means -> inflated coefficient SE. "
                        f"Point forecasts are unbiased, but coefficient interpretation "
                        f"and std errors are unreliable."
                    ),
                    "affected_strategies": ["All HAR-dependent"],
                    "recommendation": (
                        "VIF < 10 is acceptable for prediction. If inference on individual "
                        "coefficients is needed, consider ridge regression or dropping "
                        "one component."
                    ),
                })


    # ── v3.0.1D [Cluster D, Error 1.9] LABEL CONFLICT WARNINGS ────────────
    # state_labels now contains label_conflicts from _detect_label_conflicts().
    # Elevate these to data quality warnings so they appear in the warnings list
    # and are visible to LLM consumers who may not scan state_labels in detail.
    if state_labels is not None and isinstance(state_labels, dict):
        label_conflicts = state_labels.get("label_conflicts", [])
        if isinstance(label_conflicts, list) and len(label_conflicts) > 0:
            warns.append({
                "code": "SEMANTIC_LABEL_CONFLICT",
                "severity": "warning",
                "message": (
                    f"{len(label_conflicts)} semantic label conflict(s) detected: "
                    + "; ".join(label_conflicts)
                ),
                "affected_strategies": ["All label-dependent"],
                "conflict_details": label_conflicts,
            })

        # v3.0.1D [Cluster D, Error 1.9]: Low confidence warning
        confidence = state_labels.get("confidence_level")
        if confidence == "low":
            warns.append({
                "code": "LOW_CONFIDENCE_STATE",
                "severity": "warning",
                "message": (
                    "state_labels confidence_level=low (4+ unknown labels). "
                    "Aggregated state and strategy hints may be unreliable. "
                    "Expand dataset or verify data quality before relying on these signals."
                ),
                "affected_strategies": ["All label-dependent"],
            })

        # v3.0.1D [Cluster D, Error 1.7]: Regime persistence warning
        persistence = state_labels.get("regime_persistence_days")
        regime_changed = state_labels.get("regime_changed", False)
        if regime_changed and isinstance(persistence, (int, float)) and persistence == 1:
            warns.append({
                "code": "REGIME_JUST_CHANGED",
                "severity": "info",
                "message": (
                    "Regime changed on this run (persistence=1 day). "
                    "Verify the change is genuine and not boundary noise. "
                    "If it reverts tomorrow, the hysteresis dead zone may need widening."
                ),
                "affected_strategies": ["Calendar", "Iron Condor"],
            })

    return warns
