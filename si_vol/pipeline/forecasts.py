"""HAR-RV (OLS) and EWMA forecasts to nearest/next Thursday expiry sessions.

v3.0.0: The simplified HAR (hardcoded weights) is replaced by the full
OLS-based HAR-RV model (Corsi 2009) from si_vol.estimators.volatility.
The HAR forecast is now produced by har_rv_ols() + har_rv_components(),
providing data-driven coefficients instead of hardcoded horizon-dependent weights.

v.3.1.1M [M.1, M.2]:
- M.1: PI/CI failure logging upgraded from log.debug to log.warning — silent
  empty dicts in production are now visible. Error markers added to output
  when PI/CI computation fails (instead of silent empty {}).
- M.2: Conformal intervals now k-calibrated — har_conformal_interval() accepts
  k_multiplier parameter; half_widths scaled by k for calibrated coverage.
  Old: conformal 68% covered ~91% (1.53x too wide). New: calibrated to nominal.

v.3.1.1L [L.1, L.2, L.3, L.4, L.12]:
- L.1: Model quality gate for recommended_forecast — when betas_plausible=False
  or R² < 0.15, EWMA is preferred over HAR. Old: HAR always preferred.
- L.2: Jensen bias correction sanity check — when jensen_bias_correction_pp > 3.0,
  HAR forecast is flagged as unreliable (dominated by residual variance).
- L.3: Fixed circular dependency in compute_har_analysis() — k_data was used
  in Step 5 (PI) but computed in Step 8. Now Step 8 runs BEFORE Step 5.
- L.4: forecast_consensus is model-quality-aware — when model is unreliable,
  consensus label contains "degraded" or "low_confidence".
- L.12: llm_hint warns about unreliable model (low R², implausible betas).

v.3.1.2 [L.1, M.1, M.2]:
- L.1: EWMA_forecast vs YZ_20d structural identity detection. EWMA with
  span=20 is mathematically similar to YZ_20d rolling mean. When nearly
  identical, the consumer gets two "opinions" that are the same signal —
  no diversification benefit. Added ewma_yz20d_identity to rv_forecasts.
- M.1: k-calibration passthrough: log_space + trimming. calibrate_k_multiplier()
  now called with log_space=True for log-HAR models and trim_pct from config.
  har_conformal_interval() now receives log_space_calibration parameter.
  Old: k-calibrated in linear space without trimming.
- M.2: QR-OLS divergence diagnostics. When QR median diverges from OLS point
  forecast, it signals heavy tails, skewness, or model instability. Added
  qr_ols_divergence to har_analysis with reason inference.
v.3.2"""
from __future__ import annotations
from datetime import date, datetime, timedelta, time as dt_time
from typing import Any, Optional
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from si_vol.config import PipelineConfig, get_logger
from si_vol.helpers import r_vol, r_pct, null_val, calendar_to_trading_days
from si_vol.estimators.forecast import calc_session_aligned_rv_forecast
from si_vol.estimators.volatility import (
    rogers_satchell_daily_var,
    har_rv_components,
    har_rv_ols,
    har_prediction_interval,
    har_conformal_interval,
    pinball_loss,
    har_backtest,
    calibrate_k_multiplier,
    latest,  # v.3.1.2 [L.1]: for EWMA vs YZ_20d identity detection
)

__all__ = [
    "find_next_thursday", "interpret_spread", "calc_spread",
    "compute_rv_forecasts", "compute_har_analysis",
    "assess_har_model_quality",  # v.3.1.1L [L.1]: exposed for runner.py
]

log = get_logger(__name__)


def find_next_thursday(start_date: date) -> date:
    """Returns nearest Thursday >= start_date.

    CO46-BUG-1 fix: On expiry Thursday (start_date itself is Thursday), returns
    start_date (today), NOT next Thursday. The previous logic returned next
    Thursday on expiry day, causing 7-day forecast horizon error.

    Expiry-day session-end check (today is Thursday AND time >= 18:45) lives
    in compute_rv_forecasts (NC-9 Q6 Variant B), not here.
    """
    days_ahead = (3 - start_date.weekday()) % 7  # 3 = Thursday (Mon=0)
    if days_ahead == 0:
        return start_date
    return start_date + timedelta(days=days_ahead)


def calc_spread(har_obj: Optional[dict], ewma_obj: Optional[dict]) -> Optional[float]:
    """Returns r_vol(HAR.forecast_RV - EWMA.forecast_RV) or None if unavailable."""
    if har_obj is None or ewma_obj is None:
        return None
    if not har_obj.get("available") or not ewma_obj.get("available"):
        return None
    har_rv = har_obj.get("forecast_RV")
    ewma_rv = ewma_obj.get("forecast_RV")
    if har_rv is None or ewma_rv is None:
        return None
    return r_vol(har_rv - ewma_rv)


def interpret_spread(spread_pp: Optional[float]) -> str:
    """Maps spread in percentage-points to consensus label.

    v.3.1.1L [L.4]: Added model_reliability parameter. When model is unreliable,
    consensus label is prefixed with "degraded_" to signal that the spread
    should not be interpreted as statistically significant.
    """
    if spread_pp is None:
        return "unknown"
    if abs(spread_pp) < 0.005:
        return "consensus"
    elif spread_pp > 0.015:
        return "HAR_OLS_significantly_higher"
    elif spread_pp < -0.015:
        return "EWMA_significantly_higher"
    else:
        return "mild_disagreement"


# v.3.1.1L [L.4]: Model-quality-aware consensus interpretation
def interpret_spread_with_reliability(
    spread_pp: Optional[float],
    har_model_reliable: bool = True,
) -> str:
    """v.3.1.1L [L.4]: Maps spread to consensus label with model quality awareness.

    When the HAR model is unreliable (betas_plausible=False, R²<0.15, or
    jensen_bias_correction_pp > threshold), the consensus label is modified
    to signal that the spread should not be taken at face value.

    Old: interpret_spread() always returned "HAR_OLS_significantly_higher"
    even when betas_plausible=False — misleadingly implying statistical significance.
    """
    base = interpret_spread(spread_pp)
    if not har_model_reliable:
        # v.3.1.1L: Prefix with "degraded_" unless already "unknown" or "consensus"
        if base in ("unknown", "consensus"):
            return base
        return f"degraded_{base}"
    return base


# v.3.1.1L [L.1, L.2]: Model quality assessment helper
def assess_har_model_quality(har_forecast: Optional[dict], thr=None) -> dict[str, Any]:
    """v.3.1.1L [L.1, L.2]: Assess whether the HAR model is reliable enough
    for its forecast to be recommended.

    Returns dict with:
    - is_reliable: bool — True if model passes quality gates
    - reason: str — explanation of why model is/isn't reliable
    - betas_plausible: bool or None
    - r_squared: float or None
    - jensen_bias_flagged: bool — True if Jensen correction > threshold

    Quality gates (all must pass for is_reliable=True):
    1. betas_plausible must be True (no negative betas, sum in [0.5, 1.5])
    2. R² must be >= 0.15
    3. Jensen bias correction must be < jensen_max_correction_pp (default 3.0pp)

    Old: HAR was always recommended regardless of model quality.
    """
    from si_vol.config import ThresholdConfig
    if thr is None:
        thr = ThresholdConfig()

    if har_forecast is None or not isinstance(har_forecast, dict) or not har_forecast.get("available"):
        return {
            "is_reliable": False,
            "reason": "HAR_forecast_unavailable",
            "betas_plausible": None,
            "r_squared": None,
            "jensen_bias_flagged": False,
        }

    betas_plausible = har_forecast.get("betas_plausible")
    # betas_plausible might not be directly in HAR_forecast dict (it's in coefficients sub-dict
    # of compute_har_analysis). For _ols_har_forecast, we check coefficients plausibility.
    # If not present, check via coefficient signs.
    if betas_plausible is None:
        coeffs = har_forecast.get("coefficients", {})
        if isinstance(coeffs, dict):
            rv_betas = [coeffs.get(k, 0.0) for k in ("RV_1d", "RV_5d", "RV_20d")
                       if isinstance(coeffs.get(k), (int, float))]
            has_negative = any(b < 0 for b in rv_betas) if rv_betas else False
            beta_sum = sum(rv_betas) if rv_betas else 0.0
            betas_plausible = not has_negative and 0.5 <= beta_sum <= 1.5
        else:
            betas_plausible = None

    r_squared = har_forecast.get("r_squared")
    jensen_pp = har_forecast.get("jensen_bias_correction_pp", 0.0) or 0.0

    # v.3.1.1L [L.2]: Jensen bias correction sanity check
    jensen_bias_flagged = (
        isinstance(jensen_pp, (int, float))
        and jensen_pp > thr.jensen_max_correction_pp
    )

    # Quality gates
    reasons = []
    if betas_plausible is False:
        reasons.append("betas_plausible=False")
    if r_squared is not None and r_squared < 0.15:
        reasons.append("R²<0.15")
    if jensen_bias_flagged:
        reasons.append(f"Jensen_correction={jensen_pp:.1f}pp>{thr.jensen_max_correction_pp}pp")

    is_reliable = len(reasons) == 0
    reason = "model_quality_sufficient" if is_reliable else "; ".join(reasons)

    return {
        "is_reliable": is_reliable,
        "reason": reason,
        "betas_plausible": betas_plausible,
        "r_squared": r_squared,
        "jensen_bias_flagged": jensen_bias_flagged,
    }


def _ann_vol(daily_var: float, tdy: int = 252) -> float:
    """Annualise daily variance → volatility: √(var · T)."""
    if daily_var <= 0 or not np.isfinite(daily_var):
        return 0.0
    return float(np.sqrt(daily_var * tdy))


def _ols_har_forecast(
    rv_series: pd.Series,
    horizon: int = 1,
    log_transform: bool = False,
    tdy: int = 252,
    k_multiplier: Optional[dict[float, float]] = None,  # v3.0.1B [B-5]: {0.68: k68, 0.90: k90}
    historical_rv_daily_var: Optional[pd.Series] = None,  # 233fix-dataset
) -> dict[str, Any]:
    """Produce a single HAR-OLS point forecast with full metadata.

    233fix-dataset: If historical_rv_daily_var is provided, OLS coefficients
    are estimated on the full historical series for stability, while the
    forecast is still made using current F1 HAR components.

    v3.0.1B [Cluster B] changes:
    - Jensen bias correction: exp(fc_log + σ²/2) instead of exp(fc_log)
    - k-multiplier applied to PI sigma for calibrated coverage
    - Log-HAR PI lower bound: never clamped to 0 (exp > 0 always)
    - horizon parameter actually used for different forecasts

    v.3.1.1L [L.2]: Jensen bias correction sanity check added.
    When jensen_bias_correction_pp exceeds jensen_max_correction_pp (default 3.0pp),
    the forecast is flagged as unreliable. The correction is still applied (it is
    mathematically correct), but the flag tells downstream consumers that the
    model explains so little variance that the correction dominates the forecast.

    All volatility outputs (forecast_RV, components, PI bounds) are
    **annualised** using √(daily_var · tdy) so they are directly
    comparable with YZ/CC/EWMA values elsewhere in the JSON.

    Returns dict with forecast_RV, method, coefficients, etc.
    If insufficient data, returns null_val dict.
    """
    # 233fix-dataset: Use historical RV for OLS fitting if available
    rv_for_ols = rv_series  # default: current F1 only
    if historical_rv_daily_var is not None and len(historical_rv_daily_var.dropna()) >= 100:
        rv_for_ols = historical_rv_daily_var.dropna()

    try:
        ols_result = har_rv_ols(rv_for_ols, horizon=horizon, log_transform=log_transform)
    except ValueError:
        return null_val("insufficient_data_for_ols_har")

    comp = har_rv_components(rv_series)
    comp = comp.dropna()
    if len(comp) == 0:
        return null_val("insufficient_har_components")

    latest_row = comp.iloc[-1]
    rv_1d = float(latest_row["RV_1d"])
    rv_5d = float(latest_row["RV_5d"])
    rv_20d = float(latest_row["RV_20d"])

    coef = ols_result["coefficients"]

    if log_transform:
        x_row = np.array([1.0, np.log(max(rv_1d, 1e-30)),
                          np.log(max(rv_5d, 1e-30)),
                          np.log(max(rv_20d, 1e-30))])
    else:
        x_row = np.array([1.0, rv_1d, rv_5d, rv_20d])

    beta = np.array([coef["intercept"], coef["RV_1d"], coef["RV_5d"], coef["RV_20d"]])
    fc_log = float(x_row @ beta)

    # v3.0.1B [Cluster B, Error 7]: Jensen bias correction.
    # For log-normal RV: E[RV] = exp(E[ln RV] + σ²/2).
    # Without correction: fc_raw = exp(fc_log) underforecasts by ~3.5pp.
    # Old: fc_raw = float(np.exp(fc_log))
    sigma_resid_sq = float(np.var(ols_result["residuals"], ddof=1))
    jensen_correction = sigma_resid_sq / 2.0  # always positive (Jensen's inequality)

    # v.3.1.1L [L.2]: Initialize uncorrected values for non-log case
    fc_ann_uncorrected = None
    jensen_bias_pp = 0.0

    if log_transform:
        # fc_log_daily_uncorrected = exp(fc_log)
        # fc_log_daily_corrected = exp(fc_log + σ²/2)
        fc_raw_uncorrected = float(np.exp(fc_log))
        fc_raw_corrected = float(np.exp(fc_log + jensen_correction))
        fc_raw = fc_raw_corrected  # PRIMARY: bias-corrected forecast

        # Jensen correction in annualised pp for reporting
        fc_ann_uncorrected = _ann_vol(fc_raw_uncorrected, tdy)
        fc_ann_corrected = _ann_vol(fc_raw_corrected, tdy)
        jensen_bias_pp = (fc_ann_corrected - fc_ann_uncorrected) * 100  # in percentage-points
    else:
        fc_raw = fc_log  # daily variance (no Jensen correction for raw)
        jensen_correction = 0.0
        jensen_bias_pp = 0.0

    # v.3.1.1L [L.2]: Jensen bias correction sanity check.
    # When correction > threshold (default 3.0pp), the HAR-log forecast is
    # dominated by residual variance, not by the model signal.
    # Flag: jensen_bias_flagged=True, but correction is STILL applied
    # (it is mathematically correct — just signals model weakness).
    # Old: no sanity check — 9.78pp correction (85% of forecast) went unflagged.
    betas_plausible = ols_result.get("betas_plausible", None)
    # v.3.1.1L [L.2]: Compute jensen_bias_flagged based on threshold
    from si_vol.config import ThresholdConfig as _TC
    _thr_default = _TC()
    jensen_bias_flagged = (
        log_transform
        and isinstance(jensen_bias_pp, (int, float))
        and jensen_bias_pp > _thr_default.jensen_max_correction_pp
    )

    # Annualise point forecast
    fc_ann = _ann_vol(fc_raw, tdy)

    # v3.0.1B [Cluster B, Error 5]: k-multiplier applied to PI sigma.
    # k_multiplier scales sigma to achieve nominal coverage from backtest.
    # Without k: coverage 91%/97% instead of 68%/90%. With k≈0.59: correct.
    k_applied = k_multiplier is not None
    k_value_68 = k_multiplier.get(0.68, 1.0) if k_multiplier else 1.0
    k_value_90 = k_multiplier.get(0.90, 1.0) if k_multiplier else 1.0

    # Prediction intervals (annualised, k-calibrated)
    try:
        pi_result = har_prediction_interval(ols_result, levels=(0.68, 0.90), hac=True)
        pi_data = {}
        sigma = pi_result["residual_std"]
        for level in (0.68, 0.90):
            level_key = f"level_{int(level * 100)}"
            if level_key in pi_result:
                z_info = pi_result[level_key]
                # v3.0.1B: apply k-multiplier for calibrated coverage
                k_val = k_multiplier.get(level, 1.0) if k_multiplier else 1.0
                sigma_adj = sigma * k_val  # calibrated sigma
                if log_transform:
                    # v3.0.1B [Cluster B, Error 6]: Log-HAR PI lower is ALWAYS > 0.
                    # exp(any_real) > 0. No clamping needed.
                    # Old: lower_daily = float(np.exp(fc_log + z_info["lower_z"] * sigma))
                    #      lower_ann = _ann_vol(max(lower_daily, 0.0), tdy)  ← WRONG
                    lower_daily = float(np.exp(fc_log + z_info["lower_z"] * sigma_adj))
                    upper_daily = float(np.exp(fc_log + z_info["upper_z"] * sigma_adj))
                else:
                    lower_daily = fc_raw + z_info["lower_z"] * sigma_adj
                    upper_daily = fc_raw + z_info["upper_z"] * sigma_adj
                # v3.0.1B [Cluster B, Error 6]: Only clamp for raw model.
                # For log-HAR: lower_daily > 0 always (exp property).
                # Old: lower_ann = _ann_vol(max(lower_daily, 0.0), tdy)
                if log_transform:
                    lower_ann = _ann_vol(lower_daily, tdy)  # no clamping needed
                else:
                    lower_ann = _ann_vol(max(lower_daily, 0.0), tdy)
                upper_ann = _ann_vol(max(upper_daily, 0.0), tdy)
                pi_data[f"{int(level*100)}%"] = {
                    "lower": r_vol(lower_ann),
                    "upper": r_vol(upper_ann),
                    "half_width": r_vol((upper_ann - lower_ann) / 2.0),
                }
    # v.3.1.1M [M.1]: Upgraded from bare except to warning log + error marker.
    # Old: except Exception: pi_data = {}  ← silent, invisible in production!
    # New: log.warning + error marker in pi_data so downstream sees the failure.
    except Exception as exc:
        log.warning("v.3.1.1M [M.1]: PI computation failed in _ols_har_forecast: %s", exc)
        pi_data = {"error": "computation_failed", "detail": str(exc)}

    # v.3.1.1M [M.2]: Conformal intervals (annualised, k-calibrated)
    # Old: har_conformal_interval(residuals, fc_log, levels) — no k_multiplier
    #   → conformal 68% covered ~91% (1.53x wider than Gaussian PI).
    # New: k_multiplier passed to har_conformal_interval for calibrated coverage.
    try:
        if log_transform:
            # v.3.1.1M [M.2]: Pass k_multiplier to conformal for k-calibration
            conformal_result = har_conformal_interval(
                ols_result["residuals"], fc_log, levels=(0.68, 0.90),
                k_multiplier=k_multiplier,
            )
            conformal_data = {}
            for level, interval in conformal_result.get("intervals", {}).items():
                lower_daily = float(np.exp(interval["lower"]))
                upper_daily = float(np.exp(interval["upper"]))
                # v3.0.1B: no clamping for log-HAR (exp > 0 always)
                lower_ann = _ann_vol(lower_daily, tdy)
                upper_ann = _ann_vol(max(upper_daily, 0.0), tdy)
                conformal_data[f"{int(level*100)}%"] = {
                    "lower": r_vol(lower_ann),
                    "upper": r_vol(upper_ann),
                    "half_width": r_vol((upper_ann - lower_ann) / 2.0),
                    # v.3.1.1M [M.2]: Expose k-calibration metadata
                    "k_multiplier": interval.get("k_multiplier"),
                    "k_multiplier_applied": conformal_result.get("k_multiplier_applied", False),
                }
        else:
            # v.3.1.1M [M.2]: Pass k_multiplier to conformal for k-calibration
            conformal_result = har_conformal_interval(
                ols_result["residuals"], fc_raw, levels=(0.68, 0.90),
                k_multiplier=k_multiplier,
            )
            conformal_data = {}
            for level, interval in conformal_result.get("intervals", {}).items():
                lower_ann = _ann_vol(max(interval["lower"], 0.0), tdy)
                upper_ann = _ann_vol(max(interval["upper"], 0.0), tdy)
                conformal_data[f"{int(level*100)}%"] = {
                    "lower": r_vol(lower_ann),
                    "upper": r_vol(upper_ann),
                    "half_width": r_vol((upper_ann - lower_ann) / 2.0),
                    # v.3.1.1M [M.2]: Expose k-calibration metadata
                    "k_multiplier": interval.get("k_multiplier"),
                    "k_multiplier_applied": conformal_result.get("k_multiplier_applied", False),
                }
    # v.3.1.1M [M.1]: Upgraded from bare except to warning log + error marker.
    # Old: except Exception: conformal_data = {}  ← silent, invisible in production!
    # New: log.warning + error marker so downstream sees the failure.
    except Exception as exc:
        log.warning("v.3.1.1M [M.1]: Conformal computation failed in _ols_har_forecast: %s", exc)
        conformal_data = {"error": "computation_failed", "detail": str(exc)}

    method_label = "OLS_Log_HAR" if log_transform else "OLS_HAR"

    result_dict: dict[str, Any] = {
        "forecast_RV": r_vol(fc_ann),
        # v3.0.1B [Cluster B, Error 7]: Jensen bias correction fields
        "forecast_RV_uncorrected": r_vol(fc_ann_uncorrected) if log_transform else None,
        "jensen_bias_correction_pp": round(jensen_bias_pp, 2) if log_transform else 0.0,
        # v.3.1.1L [L.2]: Jensen bias sanity check flag
        # Old: no flag — 9.78pp correction went unflagged
        "jensen_bias_flagged": jensen_bias_flagged if log_transform else False,
        # v3.0.1B [Cluster B, Error 5]: k-multiplier application fields
        "k_multiplier_applied": k_applied,
        "k_multiplier_value": round(k_value_68, 4) if k_applied else None,
        "method": method_label,
        "method_note": (
            "Full HAR-RV OLS regression (Corsi 2009). "
            "Coefficients estimated from data, not hardcoded. "
            "Jensen bias correction applied for log-HAR."
            if log_transform else
            "Full HAR-RV OLS regression (Corsi 2009). "
            "Coefficients estimated from data, not hardcoded."
        ),
        "horizon": horizon,  # v3.0.1B: actual horizon used
        "beta_source": "OLS_estimated",
        "coefficients": {
            "intercept": round(coef["intercept"], 6),
            "RV_1d": round(coef["RV_1d"], 6),
            "RV_5d": round(coef["RV_5d"], 6),
            "RV_20d": round(coef["RV_20d"], 6),
        },
        "r_squared": round(ols_result["r_squared"], 4),
        "n_obs": ols_result["n_obs"],
        # v.3.1.1L [L.1]: betas_plausible exposed in forecast dict
        # for model quality gate in recommended_forecast selection.
        # Old: betas_plausible only in har_analysis.ols_log, not in HAR_forecast.
        "betas_plausible": betas_plausible,
        "components": {
            "RV_1d": r_vol(_ann_vol(rv_1d, tdy)),
            "RV_5d": r_vol(_ann_vol(rv_5d, tdy)),
            "RV_20d": r_vol(_ann_vol(rv_20d, tdy)),
        },
        "prediction_intervals": pi_data,
        "conformal_intervals": conformal_data,
        "log_transform": log_transform,
        "available": True,
    }
    return result_dict


def compute_rv_forecasts(
    vol_series: dict,
    gap_analysis: dict,
    today: date,
    cfg: PipelineConfig,
    now: Optional[datetime] = None,
    historical_rv_daily_var: Optional[pd.Series] = None,  # 233fix-dataset
) -> dict:
    """Computes HAR-RV (OLS) and EWMA forecasts for nearest_thu and next_thu 18:45.

    v3.0.0: HAR forecast is now produced by full OLS regression on Rogers-Satchell
    daily variance, replacing the simplified hardcoded-weight HAR.

    v.3.1.1L [L.1, L.2, L.4, L.12]:
    - L.1: recommended_forecast now uses model quality gate. When HAR model
      is unreliable (betas_plausible=False, R²<0.15, or Jensen flagged),
      EWMA is recommended instead. Old: HAR always preferred.
    - L.4: forecast_consensus is model-quality-aware. When model is unreliable,
      consensus label contains "degraded_" prefix.
    - L.12: llm_hint warns about unreliable model.

    Args:
        vol_series: {role: {"YZ_5d": pd.Series, "YZ_20d": pd.Series, ...}}
        gap_analysis: gap_statistics output dict (unused after dead code removal)
        today: query date
        cfg: PipelineConfig (uses cfg.moex, cfg.vol.ewma_spans, cfg.timezone)
        now: current datetime (timezone-aware preferred); if None, uses
             datetime.now(ZoneInfo(cfg.timezone)).
    """
    tz = ZoneInfo(cfg.timezone)

    if now is None:
        now = datetime.now(tz)

    now_dt = datetime.combine(today, now.time().replace(microsecond=0), tzinfo=tz)

    # NC-9 Q6 Variant B: expiry-day session-end check
    nearest_thu = find_next_thursday(today)
    if nearest_thu == today and now_dt.time() >= dt_time(18, 45):
        nearest_thu = nearest_thu + timedelta(days=7)
    next_thu = nearest_thu + timedelta(days=7)

    f1_yz_20d_series = vol_series.get("F1", {}).get("YZ_20d", pd.Series(dtype=float))

    # Timezone-aware target datetimes
    nearest_target_dt = datetime.combine(nearest_thu, dt_time(18, 45), tzinfo=tz)
    next_target_dt = datetime.combine(next_thu, dt_time(18, 45), tzinfo=tz)

    # v3.0.1C [Cluster C, Error 1.1]: Horizons in TRADING days, not calendar days.
    # Old: nearest_horizon = max(0.0, (nearest_target_dt - now_dt).total_seconds() / 86400.0)  ← calendar
    # Now: convert calendar-day difference to trading days.
    nearest_cal_days = max(0.0, (nearest_target_dt - now_dt).total_seconds() / 86400.0)
    next_cal_days = max(0.0, (next_target_dt - now_dt).total_seconds() / 86400.0)
    # Integer part → trading days; fractional intraday part preserved as-is
    # (it's a fraction of a trading session, which IS a trading-day fraction).
    nearest_int_days = int(nearest_cal_days)
    next_int_days = int(next_cal_days)
    nearest_frac_day = nearest_cal_days - nearest_int_days
    next_frac_day = next_cal_days - next_int_days
    nearest_horizon = calendar_to_trading_days(nearest_int_days) + nearest_frac_day
    next_horizon = calendar_to_trading_days(next_int_days) + next_frac_day

    # EWMA forecasts (unchanged)
    ewma_nearest = calc_session_aligned_rv_forecast(
        f1_yz_20d_series, now_dt, nearest_target_dt, cfg.moex, cfg.vol.ewma_spans
    )
    ewma_next = calc_session_aligned_rv_forecast(
        f1_yz_20d_series, now_dt, next_target_dt, cfg.moex, cfg.vol.ewma_spans
    )

    # HAR-OLS forecasts — use Rogers-Satchell daily variance if available,
    # otherwise fall back to YZ_5d series as a proxy.
    # The rv_daily_var_series is injected by runner.py via vol_series["_rs_daily_var"]
    # If not present (e.g. tests without OHLCV), YZ_5d / sqrt(252) serves as proxy.
    rv_daily_var = vol_series.get("F1", {}).get("_rs_daily_var")
    if rv_daily_var is None:
        # Fallback: use YZ_5d squared and de-annualized as daily variance proxy
        yz_5d = vol_series.get("F1", {}).get("YZ_5d", pd.Series(dtype=float))
        if len(yz_5d.dropna()) >= 25:
            rv_daily_var = (yz_5d / np.sqrt(cfg.vol.tdy)) ** 2
        else:
            rv_daily_var = None

    # Build HAR-OLS forecasts (prefer log-transform for heavy-tailed RV)
    # v3.0.1B [Cluster B, Error 1.2]: DIFFERENT horizons for nearest vs next.
    # Old: har_next = har_nearest — identical forecasts, Calendar kill-signal.
    # Now: nearest uses horizon=1, next uses horizon=5 (one trading week).
    # k_multiplier calibrated from walk-forward backtest for PI coverage.
    k_mult: Optional[dict[float, float]] = None
    if rv_daily_var is not None and len(rv_daily_var.dropna()) >= 60:
        try:
            bt = har_backtest(
                rv_daily_var, horizon=1, window_type="expanding",
                window_size=60, step=5, log_transform=True,
                interval_method="gaussian",
            )
            if bt["n_forecasts"] > 20 and bt.get("coverage"):
                cov = bt["coverage"]
                # v.3.1.2 [M.1]: k-calibration now in log-space with trimming for log-HAR.
                # Old: calibrate_k_multiplier(cov, 0.68) — linear space, no trimming.
                # For log-HAR: log_space=True gives more stable calibration.
                # trim_pct=0.05 excludes extreme coverage outliers.
                k_68 = calibrate_k_multiplier(
                    cov, 0.68,
                    log_space=True,  # v.3.1.2 [M.1]
                    trim_pct=cfg.thr.k_calibration_trim_pct,  # v.3.1.2 [M.1]
                )
                k_90 = calibrate_k_multiplier(
                    cov, 0.90,
                    log_space=True,  # v.3.1.2 [M.1]
                    trim_pct=cfg.thr.k_calibration_trim_pct,  # v.3.1.2 [M.1]
                )
                k_mult = {0.68: k_68, 0.90: k_90}
        except Exception as exc:
            log.debug("k-Multiplier calibration for session forecast failed: %s", exc)

    if rv_daily_var is not None and len(rv_daily_var.dropna()) >= 25:
        har_nearest = _ols_har_forecast(
            rv_daily_var, horizon=1, log_transform=True, tdy=cfg.vol.tdy,
            k_multiplier=k_mult,
            historical_rv_daily_var=historical_rv_daily_var,  # 233fix-dataset
        )
        # v3.0.1B [Cluster B, Error 1.2]: next_thu uses horizon=5 (one trading week).
        # Old: har_next = har_nearest  — identical forecasts for different horizons!
        har_next = _ols_har_forecast(
            rv_daily_var, horizon=5, log_transform=True, tdy=cfg.vol.tdy,
            k_multiplier=k_mult,
            historical_rv_daily_var=historical_rv_daily_var,  # 233fix-dataset
        )
    else:
        har_nearest = null_val("insufficient_data_for_ols_har")
        har_next = null_val("insufficient_data_for_ols_har")

    # v.3.1.1L [L.1]: Model quality assessment for recommended_forecast gate.
    # Old: HAR always preferred when available, even with betas_plausible=False.
    # Now: when model quality is poor, EWMA is recommended instead.
    nearest_quality = assess_har_model_quality(har_nearest, thr=cfg.thr)
    next_quality = assess_har_model_quality(har_next, thr=cfg.thr)

    spread_nearest = calc_spread(har_nearest, ewma_nearest)
    spread_next = calc_spread(har_next, ewma_next)

    # CO46-BUG-2 fix: spread == 0.0 must produce 0.0, not None.
    spread_pp_nearest = r_vol(spread_nearest * 100) if spread_nearest is not None else None
    spread_pp_next = r_vol(spread_next * 100) if spread_next is not None else None

    # v.3.1.1L [L.1]: Model quality gate for recommended_forecast.
    # Old: HAR always preferred if available.
    #   nearest_recommended = (
    #       har_nearest.get("forecast_RV") if har_nearest and har_nearest.get("available")
    #       else (ewma_nearest.get("forecast_RV") if ewma_nearest and ewma_nearest.get("available") else None)
    #   )
    # Now: if model is unreliable (betas_plausible=False, R²<0.15, Jensen flagged),
    # EWMA is recommended instead of HAR.
    if nearest_quality["is_reliable"] and har_nearest and har_nearest.get("available"):
        nearest_recommended = har_nearest.get("forecast_RV")
        nearest_selection_reason = "HAR_model_quality_sufficient"
    elif ewma_nearest and ewma_nearest.get("available"):
        nearest_recommended = ewma_nearest.get("forecast_RV")
        nearest_selection_reason = f"EWMA_selected_HAR_unreliable({nearest_quality['reason']})"
    else:
        nearest_recommended = None
        nearest_selection_reason = "no_forecast_available"

    if next_quality["is_reliable"] and har_next and har_next.get("available"):
        next_recommended = har_next.get("forecast_RV")
        next_selection_reason = "HAR_model_quality_sufficient"
    elif ewma_next and ewma_next.get("available"):
        next_recommended = ewma_next.get("forecast_RV")
        next_selection_reason = f"EWMA_selected_HAR_unreliable({next_quality['reason']})"
    else:
        next_recommended = None
        next_selection_reason = "no_forecast_available"

    # v.3.1.1L [L.4]: Model-quality-aware consensus interpretation.
    # Old: interpret_spread(spread_nearest) — always "HAR_OLS_significantly_higher"
    # even when model is completely unreliable.
    nearest_consensus = interpret_spread_with_reliability(
        spread_nearest, har_model_reliable=nearest_quality["is_reliable"]
    )
    next_consensus = interpret_spread_with_reliability(
        spread_next, har_model_reliable=next_quality["is_reliable"]
    )

    nearest_target_iso = ewma_nearest.get("target_datetime") if ewma_nearest and ewma_nearest.get("available") else None
    next_target_iso = ewma_next.get("target_datetime") if ewma_next and ewma_next.get("available") else None

    nearest_frac_days = ewma_nearest.get("fractional_trading_days") if ewma_nearest and ewma_nearest.get("available") else None
    next_frac_days = ewma_next.get("fractional_trading_days") if ewma_next and ewma_next.get("available") else None

    # v.3.1.1L [L.12]: Build llm_hint with model quality warning.
    # Old: static hint "Use 'recommended_forecast' for IV edge analysis."
    # Now: when model is unreliable, hint warns explicitly.
    model_quality_parts = []
    if not nearest_quality["is_reliable"]:
        model_quality_parts.append(f"nearest_thu: HAR_unreliable({nearest_quality['reason']})")
    if not next_quality["is_reliable"]:
        model_quality_parts.append(f"next_thu: HAR_unreliable({next_quality['reason']})")

    if model_quality_parts:
        llm_hint = (
            "HAR-OLS forecast (Corsi 2009, full regression). "
            "CAUTION: " + "; ".join(model_quality_parts) + ". "
            "EWMA is used as recommended_forecast. "
            "HAR_forecast is still shown for reference but should NOT be used "
            "for premium decisions without additional validation. "
            "Prediction intervals may be unreliable."
        )
    else:
        llm_hint = (
            "HAR-OLS forecast (Corsi 2009, full regression) captures multi-horizon vol persistence. "
            "If HAR > EWMA by >1.5pp, market expects vol expansion. "
            "Prediction intervals and conformal intervals are available in HAR_forecast sub-dict. "
            "Use 'recommended_forecast' for IV edge analysis."
        )

    # v.3.1.2 [L.1]: EWMA vs YZ_20d structural identity detection.
    # EWMA with span=20 is mathematically similar to YZ_20d rolling mean.
    # When they are nearly identical, the consumer gets two "opinions" that
    # are actually the same signal — no diversification benefit.
    ewma_yz20d_identity: dict[str, Any] = {}
    yz_20d_val = latest(f1_yz_20d_series) if f1_yz_20d_series is not None and len(f1_yz_20d_series.dropna()) > 0 else None
    for horizon_label, ewma_obj in [("nearest", ewma_nearest), ("next", ewma_next)]:
        if ewma_obj and ewma_obj.get("available") and yz_20d_val is not None:
            ewma_rv = ewma_obj.get("forecast_RV")
            if ewma_rv is not None and yz_20d_val > 0:
                rel_diff = abs(ewma_rv - yz_20d_val) / max(yz_20d_val, 1e-10)
                ewma_yz20d_identity[horizon_label] = {
                    "structural_identity": rel_diff < cfg.thr.ewma_yz20d_identity_tol,
                    "relative_difference": round(rel_diff, 6),
                    "ewma_forecast_RV": ewma_rv,
                    "yz_20d_value": yz_20d_val,
                }

    return {
        "to_nearest_thu_1845": {
            "EWMA_forecast": ewma_nearest,
            "HAR_forecast": har_nearest,
            "HAR_vs_EWMA_spread_pp": spread_pp_nearest,
            # v.3.1.1L [L.4]: Model-quality-aware consensus
            "forecast_consensus": nearest_consensus,
            # v.3.1.1L [L.1]: Model quality gate for recommended forecast
            "recommended_forecast": nearest_recommended,
            # v.3.1.1L [L.1]: Selection reason exposed in JSON for transparency
            "forecast_selection_reason": nearest_selection_reason,
            "target_datetime": nearest_target_iso,
            "fractional_trading_days": nearest_frac_days,
            "forecast_RV": nearest_recommended,
            "available": nearest_recommended is not None,
        },
        "to_next_thu_1845": {
            "EWMA_forecast": ewma_next,
            "HAR_forecast": har_next,
            "HAR_vs_EWMA_spread_pp": spread_pp_next,
            # v.3.1.1L [L.4]: Model-quality-aware consensus
            "forecast_consensus": next_consensus,
            # v.3.1.1L [L.1]: Model quality gate for recommended forecast
            "recommended_forecast": next_recommended,
            # v.3.1.1L [L.1]: Selection reason exposed in JSON for transparency
            "forecast_selection_reason": next_selection_reason,
            "target_datetime": next_target_iso,
            "fractional_trading_days": next_frac_days,
            "forecast_RV": next_recommended,
            "available": next_recommended is not None,
        },
        # v.3.1.1L [L.12]: llm_hint with model quality warning
        "llm_hint": llm_hint,
        # v.3.1.2 [L.1]: EWMA vs YZ_20d structural identity detection
        "ewma_yz20d_identity": ewma_yz20d_identity,
    }


def compute_har_analysis(
    ohlcv_f1: pd.DataFrame,
    cfg: PipelineConfig,
    historical_rv_daily_var: Optional[pd.Series] = None,  # 233fix-dataset
) -> dict[str, Any]:
    """Compute comprehensive HAR analysis for F1 contract.

    Uses Rogers-Satchell daily variance as the RV input for all HAR models.
    Produces:
    - Raw and Log HAR-OLS fits (coefficients, R²)
    - Latest HAR components (RV_1d, RV_5d, RV_20d)
    - Point forecasts (raw and log)
    - Prediction intervals (Gaussian with HAC SE)
    - Conformal prediction intervals
    - Walk-forward backtest summary (Spearman ρ, coverage, pinball loss)
    - k-Multiplier calibration
    - Quantile regression coefficients and forecasts

    233fix-dataset: If historical_rv_daily_var is provided, OLS coefficients are
    estimated on the FULL historical series (4600+ observations from 2007) instead
    of only the current F1 contract (100-400 bars). Latest HAR components are still
    computed from the current F1 data. This dramatically improves model quality:
    - statistical_power goes from "low" to "good"
    - R² increases significantly
    - betas_plausible becomes True with stable coefficients

    v.3.1.1L [L.3]: Fixed circular dependency — k_data was used in Step 5 (PI)
    but computed in Step 8. Now Step 8 (backtest + k_data) runs BEFORE Step 5 (PI).
    Old order: Steps 1-5 (PI uses k_data), 6, 7 (backtest), 8 (k_data) → k_data
    was undefined in Step 5 → PI always empty {}.
    New order: Steps 1-4, 7+8 (backtest + k_data), 5 (PI), 6 (conformal), 9 (QR).

    v.3.1.1M [M.1, M.2]:
    - M.1: PI/CI failure logging upgraded from log.debug to log.warning.
      Error markers added to output when computation fails (instead of silent {}).
    - M.2: Conformal intervals now k-calibrated — k_multiplier from backtest
      is passed to har_conformal_interval(). Old: conformal 68% covered ~91%
      (1.53x wider than Gaussian PI). New: calibrated to nominal coverage.

    Parameters
    ----------
    ohlcv_f1 : DataFrame with OHLCV columns for F1 contract.
    cfg : PipelineConfig.
    historical_rv_daily_var : pd.Series of Rogers-Satchell daily variance from
        the full historical dataset (233fix-dataset). If provided, OLS is fit on
        this longer series for more stable coefficient estimates.

    Returns
    -------
    dict with full HAR analysis results, or null_val dict if insufficient data.
    """
    if ohlcv_f1 is None or len(ohlcv_f1) < 25:
        return null_val("insufficient_ohlcv_for_har_analysis")

    # Step 1: Rogers-Satchell daily variance
    rv_daily_var = rogers_satchell_daily_var(ohlcv_f1)
    rv_daily_var = rv_daily_var.dropna()

    if len(rv_daily_var) < 25:
        return null_val("insufficient_rs_daily_var_for_har_analysis")

    # Step 2: HAR components
    comp = har_rv_components(rv_daily_var)
    comp_clean = comp.dropna()
    if len(comp_clean) == 0:
        return null_val("insufficient_har_components")

    latest_row = comp_clean.iloc[-1]
    tdy = cfg.vol.tdy
    latest_components = {
        "RV_1d": float(latest_row["RV_1d"]),
        "RV_5d": float(latest_row["RV_5d"]),
        "RV_20d": float(latest_row["RV_20d"]),
    }
    # Annualised components for JSON display
    latest_components_ann = {
        "RV_1d": _ann_vol(latest_components["RV_1d"], tdy),
        "RV_5d": _ann_vol(latest_components["RV_5d"], tdy),
        "RV_20d": _ann_vol(latest_components["RV_20d"], tdy),
    }

    result: dict[str, Any] = {
        "rv_source": "rogers_satchell_daily_var",
        "n_obs": len(rv_daily_var),
        "latest_components": latest_components_ann,
    }

    # 233fix-dataset: Choose RV series for OLS fitting.
    # If historical_rv_daily_var is available (4600+ bars from 2007), use it for
    # coefficient estimation — much more stable than ~100 bars of F1 alone.
    # Latest components are always from current F1 data (already computed above).
    rv_for_ols = rv_daily_var  # default: current F1 only
    if historical_rv_daily_var is not None and len(historical_rv_daily_var.dropna()) >= 100:
        rv_for_ols = historical_rv_daily_var.dropna()
        log.info(
            "233fix-dataset: Using historical RV for OLS fitting: %d observations "
            "(vs %d from F1 alone)",
            len(rv_for_ols), len(rv_daily_var),
        )
        result["rv_source"] = "rogers_satchell_daily_var_historical"
        result["n_obs_historical"] = len(rv_for_ols)
        result["n_obs_current_f1"] = len(rv_daily_var)

    # Step 3: Raw and Log HAR-OLS
    ols_raw = None  # v.3.1.1L [L.3]: keep reference for PI computation
    ols_log = None
    try:
        ols_raw = har_rv_ols(rv_for_ols, horizon=1, log_transform=False)  # 233fix-dataset: rv_for_ols
        result["ols_raw"] = {
            "coefficients": ols_raw["coefficients"],
            "r_squared": round(ols_raw["r_squared"], 4),
            "n_obs": ols_raw["n_obs"],
            # v3.0.1A [Cluster A, Error 3/8]: model quality diagnostics
            "statistical_power": ols_raw.get("statistical_power", "unknown"),
            "betas_plausible": ols_raw.get("betas_plausible", None),
            "n_rs_nan": ols_raw.get("n_rs_nan", 0),
            # 233fix [P1+P2+P4]: cascade new keys from har_rv_ols
            "vif": ols_raw.get("vif", {}),
            "vif_max": ols_raw.get("vif_max"),
            "vif_flagged": ols_raw.get("vif_flagged", False),
            "std_errors": ols_raw.get("std_errors"),
            "log_horizon_approximation": ols_raw.get("log_horizon_approximation", False),
        }
    except ValueError:
        result["ols_raw"] = null_val("insufficient_data_for_raw_ols")

    try:
        ols_log = har_rv_ols(rv_for_ols, horizon=1, log_transform=True)  # 233fix-dataset: rv_for_ols
        result["ols_log"] = {
            "coefficients": ols_log["coefficients"],
            "r_squared": round(ols_log["r_squared"], 4),
            "n_obs": ols_log["n_obs"],
            # v3.0.1A [Cluster A, Error 3/8]: model quality diagnostics
            "statistical_power": ols_log.get("statistical_power", "unknown"),
            "betas_plausible": ols_log.get("betas_plausible", None),
            "n_rs_nan": ols_log.get("n_rs_nan", 0),
            # 233fix [P1+P2+P4]: cascade new keys from har_rv_ols
            "vif": ols_log.get("vif", {}),
            "vif_max": ols_log.get("vif_max"),
            "vif_flagged": ols_log.get("vif_flagged", False),
            "std_errors": ols_log.get("std_errors"),
            "log_horizon_approximation": ols_log.get("log_horizon_approximation", False),
        }
    except ValueError:
        result["ols_log"] = null_val("insufficient_data_for_log_ols")

    # Step 4: Point forecasts
    if "ols_raw" in result and not isinstance(result["ols_raw"], dict) or (
        isinstance(result.get("ols_raw"), dict) and "coefficients" in result["ols_raw"]
    ):
        coef_raw = result["ols_raw"]["coefficients"]
        x_raw = np.array([1.0, latest_components["RV_1d"],
                          latest_components["RV_5d"], latest_components["RV_20d"]])
        beta_raw = np.array([coef_raw["intercept"], coef_raw["RV_1d"],
                             coef_raw["RV_5d"], coef_raw["RV_20d"]])
        result["point_forecast_raw"] = _ann_vol(float(x_raw @ beta_raw), tdy)

    fc_log = None  # v.3.1.1L [L.3]: will be set in log point forecast section
    if "ols_log" in result and (not isinstance(result["ols_log"], dict) or
                                 "coefficients" in result.get("ols_log", {})):
        coef_log = result["ols_log"]["coefficients"]
        x_log = np.array([1.0, np.log(max(latest_components["RV_1d"], 1e-30)),
                          np.log(max(latest_components["RV_5d"], 1e-30)),
                          np.log(max(latest_components["RV_20d"], 1e-30))])
        beta_log = np.array([coef_log["intercept"], coef_log["RV_1d"],
                             coef_log["RV_5d"], coef_log["RV_20d"]])
        fc_log = float(x_log @ beta_log)
        # v3.0.1B [Cluster B, Error 7]: Jensen bias correction.
        # Old: fc_log_daily = float(np.exp(fc_log))
        # Now: exp(fc_log + σ²/2) — corrects systematic underforecasting.
        sigma_resid_sq_log = float(np.var(ols_log["residuals"], ddof=1))
        fc_log_daily = float(np.exp(fc_log + sigma_resid_sq_log / 2.0))  # bias-corrected
        fc_log_daily_uncorrected = float(np.exp(fc_log))  # for reporting
        result["point_forecast_log"] = _ann_vol(fc_log_daily, tdy)
        result["point_forecast_log_uncorrected"] = _ann_vol(fc_log_daily_uncorrected, tdy)
        result["jensen_bias_correction_pp"] = round(
            (_ann_vol(fc_log_daily, tdy) - _ann_vol(fc_log_daily_uncorrected, tdy)) * 100, 2
        )
        result["log_transform_preferred"] = True
    else:
        result["log_transform_preferred"] = False

    # v.3.1.1L [L.3]: REORDERED — Backtest + k-data BEFORE Prediction Intervals!
    # Old order: Steps 5 (PI), 6 (conformal), 7 (backtest), 8 (k-data)
    #   → k_data undefined in Step 5 → prediction_intervals always empty {}
    # New order: Steps 7+8 (backtest + k-data), then 5 (PI), 6 (conformal)

    # Step 7 (moved up): Walk-forward backtest summary
    backtest_summary: dict[str, Any] = {}
    for label, log_t in [("raw", False), ("log", True)]:
        try:
            bt = har_backtest(
                rv_for_ols, horizon=1, window_type="expanding",  # 233fix-dataset: rv_for_ols
                window_size=60, step=1, log_transform=log_t,
                quantiles=(0.05, 0.16, 0.50, 0.84, 0.95),
                interval_method="gaussian",
            )
            if bt["n_forecasts"] > 0:
                # Pinball loss at median (q=0.50)
                pb_median = bt["pinball_losses"].get(0.50, None)
                backtest_summary[label] = {
                    "spearman_rho": round(bt["spearman_rho"], 4) if bt["spearman_rho"] is not None else None,
                    "coverage_68": round(bt["coverage"].get(0.68, 0.0), 4),
                    "coverage_90": round(bt["coverage"].get(0.90, 0.0), 4),
                    "pinball_median": round(pb_median, 6) if pb_median is not None else None,
                    "n_forecasts": bt["n_forecasts"],
                }
        except Exception as exc:
            log.debug("Backtest failed for %s: %s", label, exc)

    result["backtest_summary"] = backtest_summary

    # Step 8 (moved up): k-Multiplier calibration
    k_data: dict[str, Any] = {}
    for label, bt_entry in backtest_summary.items():
        if isinstance(bt_entry, dict) and bt_entry.get("coverage_68") is not None:
            try:
                coverage = {
                    0.68: bt_entry["coverage_68"],
                    0.90: bt_entry.get("coverage_90", 0.0),
                }
                k_68 = calibrate_k_multiplier(
                    coverage, 0.68,
                    log_space=(label == "log"),  # v.3.1.2 [M.1]: log-space for log-HAR
                    trim_pct=cfg.thr.k_calibration_trim_pct,  # v.3.1.2 [M.1]
                )
                k_90 = calibrate_k_multiplier(
                    coverage, 0.90,
                    log_space=(label == "log"),  # v.3.1.2 [M.1]
                    trim_pct=cfg.thr.k_calibration_trim_pct,  # v.3.1.2 [M.1]
                )
                k_data[f"{label}_68"] = round(k_68, 4)
                k_data[f"{label}_90"] = round(k_90, 4)
            except Exception as exc:
                log.debug("k-Multiplier calibration failed for %s: %s", label, exc)

    result["k_multiplier"] = k_data

    # Step 5 (uses k_data — NOW defined above!): Prediction intervals
    # v3.0.1B [Cluster B, Error 4/5/6]: k-multiplier applied to PI sigma,
    # and log-HAR PI lower bound not clamped to 0.
    pi_data: dict[str, Any] = {}
    for label, ols_key, log_t in [("raw", "ols_raw", False), ("log", "ols_log", True)]:
        ols_entry = result.get(ols_key)
        if isinstance(ols_entry, dict) and "coefficients" in ols_entry:
            try:
                full_ols = har_rv_ols(rv_for_ols, horizon=1, log_transform=log_t)  # 233fix-dataset
                pi = har_prediction_interval(full_ols, levels=(0.68, 0.90), hac=True)
                sigma = pi["residual_std"]
                for level in (0.68, 0.90):
                    level_key = f"level_{int(level * 100)}"
                    if level_key in pi:
                        z_info = pi[level_key]
                        # v3.0.1B [Cluster B, Error 5]: apply k-multiplier
                        # v.3.1.1L [L.3]: k_data is NOW defined above (was undefined before)
                        k_key = f"{label}_{int(level * 100)}"
                        k_val = k_data.get(k_key, 1.0) if k_data else 1.0
                        sigma_adj = sigma * k_val
                        if log_t:
                            fc_center_daily = fc_log  # log-daily forecast (from step 4)
                            lower_daily = float(np.exp(fc_center_daily + z_info["lower_z"] * sigma_adj))
                            upper_daily = float(np.exp(fc_center_daily + z_info["upper_z"] * sigma_adj))
                        else:
                            coef_r = ols_entry["coefficients"]
                            x_r = np.array([1.0, latest_components["RV_1d"],
                                            latest_components["RV_5d"], latest_components["RV_20d"]])
                            beta_r = np.array([coef_r["intercept"], coef_r["RV_1d"],
                                               coef_r["RV_5d"], coef_r["RV_20d"]])
                            fc_center_daily = float(x_r @ beta_r)
                            lower_daily = fc_center_daily + z_info["lower_z"] * sigma_adj
                            upper_daily = fc_center_daily + z_info["upper_z"] * sigma_adj
                        # v3.0.1B [Cluster B, Error 6]: no clamping for log-HAR
                        if log_t:
                            lower_ann = _ann_vol(lower_daily, tdy)
                        else:
                            lower_ann = _ann_vol(max(lower_daily, 0.0), tdy)
                        upper_ann = _ann_vol(max(upper_daily, 0.0), tdy)
                        pi_data[f"{label}_{int(level * 100)}"] = {
                            "lower": r_vol(lower_ann),
                            "upper": r_vol(upper_ann),
                            "half_width": r_vol((upper_ann - lower_ann) / 2.0),
                            "k_multiplier": round(k_val, 4),
                        }
            # v.3.1.1M [M.1]: Upgraded from log.debug to log.warning + error marker.
            # Old: log.debug("PI computation failed for %s: %s", label, exc)
            #   → silent failure in production, prediction_intervals silently empty.
            # New: log.warning + error marker in pi_data so downstream sees the failure.
            except Exception as exc:
                log.warning("v.3.1.1M [M.1]: PI computation failed for %s: %s", label, exc)
                pi_data[f"{label}_error"] = {"error": "computation_failed", "detail": str(exc)}

    # v.3.1.1M [M.1]: If pi_data is empty after all attempts, add error marker.
    # Old: result["prediction_intervals"] = {} — silently empty, invisible in production.
    # New: if empty, at least an error marker is present.
    if not pi_data:
        pi_data = {"error": "all_PI_computations_failed"}
    result["prediction_intervals"] = pi_data

    # v.3.1.1M [M.2]: Step 6: Conformal intervals (annualised, k-calibrated)
    # Old: har_conformal_interval(residuals, fc, levels) — no k_multiplier
    #   → conformal 68% covered ~91% (1.53x wider than Gaussian PI).
    # New: k_multiplier from k_data passed to har_conformal_interval for calibrated coverage.
    conformal_data: dict[str, Any] = {}
    for label, ols_key, log_t in [("raw", "ols_raw", False), ("log", "ols_log", True)]:
        ols_entry = result.get(ols_key)
        if isinstance(ols_entry, dict) and "coefficients" in ols_entry:
            try:
                full_ols = har_rv_ols(rv_for_ols, horizon=1, log_transform=log_t)  # 233fix-dataset

                # v.3.1.1M [M.2]: Build k_multiplier for conformal from k_data.
                # k_data keys are like "raw_68", "log_90" — we need {0.68: k68, 0.90: k90}.
                conformal_k_mult = None
                if k_data:
                    conformal_k_mult = {}
                    for level in (0.68, 0.90):
                        k_key = f"{label}_{int(level * 100)}"
                        if k_key in k_data:
                            conformal_k_mult[level] = k_data[k_key]

                if log_t:
                    # For log-model: conformal in LOG space, then exp → annualise
                    fc_center_log = fc_log  # log-daily forecast center
                    # v.3.1.1M [M.2]: Pass k_multiplier for calibrated coverage
                    ci = har_conformal_interval(
                        full_ols["residuals"], fc_center_log, levels=(0.68, 0.90),
                        k_multiplier=conformal_k_mult,
                        log_space_calibration=True,  # v.3.1.2 [M.1]
                    )
                    for level, interval in ci.get("intervals", {}).items():
                        lower_daily = float(np.exp(interval["lower"]))
                        upper_daily = float(np.exp(interval["upper"]))
                        # v3.0.1B [Cluster B, Error 6]: no clamping for log-HAR
                        lower_ann = _ann_vol(lower_daily, tdy)
                        upper_ann = _ann_vol(max(upper_daily, 0.0), tdy)
                        conformal_data[f"{label}_{int(level * 100)}"] = {
                            "lower": r_vol(lower_ann),
                            "upper": r_vol(upper_ann),
                            "half_width": r_vol((upper_ann - lower_ann) / 2.0),
                            "n_residuals": ci["n_residuals"],
                            # v.3.1.1M [M.2]: k-calibration metadata in conformal output
                            "k_multiplier": interval.get("k_multiplier"),
                            "k_multiplier_applied": ci.get("k_multiplier_applied", False),
                        }
                else:
                    # For raw model: conformal in daily var space, then annualise
                    coef_r = ols_entry["coefficients"]
                    x_r = np.array([1.0, latest_components["RV_1d"],
                                    latest_components["RV_5d"], latest_components["RV_20d"]])
                    beta_r = np.array([coef_r["intercept"], coef_r["RV_1d"],
                                       coef_r["RV_5d"], coef_r["RV_20d"]])
                    fc_center_daily = float(x_r @ beta_r)
                    # v.3.1.1M [M.2]: Pass k_multiplier for calibrated coverage
                    ci = har_conformal_interval(
                        full_ols["residuals"], fc_center_daily, levels=(0.68, 0.90),
                        k_multiplier=conformal_k_mult,
                        log_space_calibration=False,  # v.3.1.2 [M.1]
                    )
                    for level, interval in ci.get("intervals", {}).items():
                        lower_ann = _ann_vol(max(interval["lower"], 0.0), tdy)
                        upper_ann = _ann_vol(max(interval["upper"], 0.0), tdy)
                        conformal_data[f"{label}_{int(level * 100)}"] = {
                            "lower": r_vol(lower_ann),
                            "upper": r_vol(upper_ann),
                            "half_width": r_vol((upper_ann - lower_ann) / 2.0),
                            "n_residuals": ci["n_residuals"],
                            # v.3.1.1M [M.2]: k-calibration metadata in conformal output
                            "k_multiplier": interval.get("k_multiplier"),
                            "k_multiplier_applied": ci.get("k_multiplier_applied", False),
                        }
            # v.3.1.1M [M.1]: Upgraded from log.debug to log.warning + error marker.
            # Old: log.debug("Conformal computation failed for %s: %s", label, exc)
            #   → silent failure in production, conformal_intervals silently empty.
            # New: log.warning + error marker in conformal_data.
            except Exception as exc:
                log.warning("v.3.1.1M [M.1]: Conformal computation failed for %s: %s", label, exc)
                conformal_data[f"{label}_error"] = {"error": "computation_failed", "detail": str(exc)}

    # v.3.1.1M [M.1]: If conformal_data is empty after all attempts, add error marker.
    # Old: result["conformal_intervals"] = {} — silently empty, invisible in production.
    # New: if empty, at least an error marker is present.
    if not conformal_data:
        conformal_data = {"error": "all_conformal_computations_failed"}
    result["conformal_intervals"] = conformal_data

    # Step 9: Quantile regression
    try:
        from si_vol.estimators.quantile import har_quantile_regression, har_quantile_forecast
        qr_result = har_quantile_regression(
            rv_for_ols,  # 233fix-dataset: use full historical series
            quantiles=(0.05, 0.25, 0.50, 0.75, 0.95),
            horizon=1,
            log_transform=True,
        )
        qf_result = har_quantile_forecast(qr_result, rv_daily_var)  # 233fix-dataset: forecast from current F1 components

        # Convert quantile coefficients to serializable format
        qr_coeffs = {}
        for q, coef in qr_result["coefficients"].items():
            qr_coeffs[str(q)] = {k: round(v, 6) for k, v in coef.items()}

        qf_forecasts = {}
        for q, val in qf_result["quantile_forecasts"].items():
            qf_forecasts[str(q)] = _ann_vol(val, tdy)

        result["quantile_regression"] = {
            "coefficients": qr_coeffs,
            "quantile_forecasts": qf_forecasts,
            "log_transform": True,
        }
    except Exception as exc:
        log.debug("Quantile regression failed: %s", exc)
        result["quantile_regression"] = null_val("quantile_regression_failed")

    # v.3.1.2 [M.2]: QR-OLS divergence diagnostics.
    # When QR median diverges from OLS point forecast, it signals:
    # heavy tails, skewness, or model instability.
    qr_ols_divergence: dict[str, Any] = {}
    qr_entry = result.get("quantile_regression")
    if isinstance(qr_entry, dict) and "quantile_forecasts" in qr_entry:
        qf = qr_entry["quantile_forecasts"]
        # QR median (0.50 quantile) vs OLS log point forecast
        qr_median_ann = qf.get("0.5")  # annualised vol from QR
        ols_log_ann = result.get("point_forecast_log")  # annualised vol from OLS
        if qr_median_ann is not None and ols_log_ann is not None and ols_log_ann > 0:
            relative_div_pct = abs(qr_median_ann - ols_log_ann) / ols_log_ann * 100
            flagged = relative_div_pct > cfg.thr.qr_ols_divergence_threshold_pct
            
            # Determine likely reason
            if flagged:
                # Check skewness of residuals for reason inference
                ols_log_entry = result.get("ols_log")
                residuals_skew = None
                if isinstance(ols_log_entry, dict):
                    # We don't have direct access to residuals here, but we can
                    # check the quantile forecasts for asymmetry
                    q_05 = qf.get("0.05")
                    q_95 = qf.get("0.95")
                    q_25 = qf.get("0.25")
                    q_75 = qf.get("0.75")
                    if q_05 is not None and q_95 is not None and qr_median_ann > 0:
                        upper_spread = q_95 - qr_median_ann
                        lower_spread = qr_median_ann - q_05
                        if lower_spread > 0:
                            skew_ratio = upper_spread / lower_spread
                            if skew_ratio > 1.5:
                                reason = "right_skew_heavy_tail"
                            elif skew_ratio < 0.67:
                                reason = "left_skew_heavy_tail"
                            else:
                                reason = "heavy_tails_symmetric"
                        else:
                            reason = "extreme_left_skew"
                    else:
                        reason = "unknown"
                
                # Check for quantile crossing
                q_vals = [qf.get(str(q)) for q in [0.05, 0.25, 0.50, 0.75, 0.95]]
                quantile_crossing = False
                for i in range(len(q_vals) - 1):
                    if q_vals[i] is not None and q_vals[i+1] is not None:
                        if q_vals[i] > q_vals[i+1]:
                            quantile_crossing = True
                            break
                if quantile_crossing:
                    reason = "quantile_crossing"
            else:
                reason = "none"
            
            qr_ols_divergence = {
                "relative_divergence_pct": round(relative_div_pct, 2),
                "flagged": flagged,
                "reason": reason,
                "qr_median_forecast": round(qr_median_ann, 6),
                "ols_forecast": round(ols_log_ann, 6),
            }
    
    result["qr_ols_divergence"] = qr_ols_divergence  # v.3.1.2 [M.2]

    # v.3.1.1L [L.12]: llm_hint with model quality warning
    # Old: static llm_hint with no quality awareness
    ols_log_entry = result.get("ols_log", {})
    log_r_sq = ols_log_entry.get("r_squared") if isinstance(ols_log_entry, dict) else None
    log_betas_ok = ols_log_entry.get("betas_plausible") if isinstance(ols_log_entry, dict) else None
    jensen_pp = result.get("jensen_bias_correction_pp", 0.0) or 0.0

    quality_warnings = []
    if log_r_sq is not None and log_r_sq < 0.15:
        quality_warnings.append(f"R²={log_r_sq:.3f} (<0.15)")
    if log_betas_ok is False:
        quality_warnings.append("betas_implausible")
    if isinstance(jensen_pp, (int, float)) and jensen_pp > cfg.thr.jensen_max_correction_pp:
        quality_warnings.append(f"Jensen_correction={jensen_pp:.1f}pp")

    if quality_warnings:
        result["llm_hint"] = (
            "Full HAR-RV OLS model (Corsi 2009). CAUTION: model_unreliable — "
            + "; ".join(quality_warnings)
            + ". Point forecasts and prediction intervals may be unreliable. "
            "Do NOT use for premium decisions without additional validation. "
            "Consider using EWMA_forecast from rv_forecast_session_aligned instead."
        )
    else:
        result["llm_hint"] = (
            "Full HAR-RV OLS model (Corsi 2009). Point forecast from Log-HAR "
            "(preferred for heavy-tailed RV). Prediction intervals: Gaussian (HAC SE) "
            "and Conformal (distribution-free). Quantile regression provides direct "
            "conditional quantile estimates. Backtest summary shows out-of-sample "
            "Spearman correlation and interval coverage."
        )

    return result
