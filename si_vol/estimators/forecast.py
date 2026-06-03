"""HAR-RV and fractional EWMA volatility forecasts.

v3.0.0: calc_har_rv_forecast (simplified HAR with hardcoded weights) is REMOVED.
The full statistical HAR-RV pipeline now lives in volatility.py (har_rv_ols,
har_prediction_interval, har_backtest, calibrate_k_multiplier, har_conformal_interval)
and quantile.py (har_quantile_regression, har_quantile_forecast, har_quantile_backtest).
Only the EWMA forecast (calc_session_aligned_rv_forecast) remains here. v.3.2"""
from __future__ import annotations
from datetime import datetime
from typing import Any, Optional
import numpy as np
import pandas as pd
from si_vol.config import MoexConfig, get_logger
from si_vol.helpers import r_vol, null_val, calendar_to_trading_days

__all__ = ["calc_session_aligned_rv_forecast"]

log = get_logger(__name__)


# ── REMOVED in v3.0.0: calc_har_rv_forecast ─────────────────────────────
# The simplified HAR with hardcoded horizon-dependent weights has been replaced
# by the full OLS-based HAR-RV pipeline in si_vol.estimators.volatility.
# See: har_rv_ols(), har_rv_components(), har_prediction_interval(),
#       har_backtest(), calibrate_k_multiplier(), har_conformal_interval()
# and: har_quantile_regression(), har_quantile_forecast() in si_vol.estimators.quantile
#
# The old function body is preserved below as commented-out reference.
#
# def calc_har_rv_forecast(
#     rv_1d: pd.Series,
#     rv_5d: pd.Series,
#     rv_20d: pd.Series,
#     horizon_days: float,
#     filter_gaps: bool = False,
#     gap_mask: Optional[pd.Series] = None,
# ) -> dict[str, Any]:
#     """HAR-RV forecast (Corsi 2009) with horizon-adaptive weights."""
#     ...  (hardcoded beta_d/beta_w/beta_m by horizon)
# ── END REMOVED ──────────────────────────────────────────────────────────


def calc_session_aligned_rv_forecast(
    yz_series: pd.Series,
    current_time: datetime,
    target_datetime: datetime,
    cfg: MoexConfig,
    ewma_spans: tuple[int, ...] = (1, 3, 5, 10, 20),
) -> dict[str, Any]:
    """Fractional EWMA RV forecast aligned to trading session.

    Args:
        yz_series: Yang-Zhang volatility series (annualised).
        current_time: current datetime. Must be timezone-aware (ZoneInfo) to match
            target_datetime and avoid naive/aware subtraction TypeError.
        target_datetime: forecast target datetime (e.g. Thursday 18:45 MSK).
            Must be timezone-aware (ZoneInfo) — same timezone as current_time.
        cfg: MoexConfig (session_end_minutes, session_duration_minutes).
        ewma_spans: EWMA span values to compute.
    """
    valid = yz_series.dropna()
    if len(valid) < 10:
        return null_val("insufficient_history_for_fractional_forecast")

    # v3.0.1C [Cluster C, Error 1.1]: Horizon must be in TRADING days, not calendar days.
    # Old: full_days = max(0, (target_datetime.date() - current_time.date()).days)  ← calendar
    # Now: convert calendar full days to trading days, intraday fraction in trading-day units.
    full_days_cal = max(0, (target_datetime.date() - current_time.date()).days)
    full_days_td = calendar_to_trading_days(full_days_cal)  # trading days (integer part)
    end_min = cfg.session_end_minutes
    day_minutes = cfg.session_duration_minutes

    if full_days_cal == 0:
        # Same-day: fraction of remaining trading session
        start_min = current_time.hour * 60 + current_time.minute
        frac = max(0.0, (end_min - start_min) / day_minutes)
    else:
        # Multi-day: fraction of the target day's trading session
        frac = end_min / day_minutes

    # v3.0.1C: horizon in TRADING days.
    # Intraday fraction is the same (fraction of a trading session),
    # but the integer part is now in trading days.
    horizon = full_days_td + frac
    ewma_map = {w: float(valid.ewm(span=w, adjust=False).mean().iloc[-1]) for w in ewma_spans if len(valid) >= w}
    if not ewma_map:
        return null_val("insufficient_ewma_windows")

    if horizon <= 1:
        forecast = ewma_map[1]
    elif horizon <= 3:
        forecast = ewma_map[1] * 0.7 + ewma_map.get(3, ewma_map[1]) * 0.3
    elif horizon <= 5:
        forecast = ewma_map.get(3, ewma_map.get(5, valid.iloc[-1])) * 0.6 + ewma_map.get(5, valid.iloc[-1]) * 0.4
    elif horizon <= 10:
        forecast = ewma_map.get(5, valid.iloc[-1]) * 0.3 + ewma_map.get(10, valid.iloc[-1]) * 0.7
    elif horizon <= 20:
        forecast = ewma_map.get(10, valid.iloc[-1]) * 0.5 + ewma_map.get(20, valid.iloc[-1]) * 0.5
    else:
        long_term_vol = float(valid.mean())
        short_term_vol = ewma_map.get(20, float(valid.iloc[-1]))
        reversion_weight = min(0.5, (horizon - 20) / 100)
        forecast = short_term_vol * (1 - reversion_weight) + long_term_vol * reversion_weight

    return {
        "target_datetime": target_datetime.isoformat(),
        "fractional_trading_days": round(horizon, 2),
        "forecast_RV": r_vol(forecast),
        "method": "fractional_EWMA_interpolated",
        "llm_hint": "Compare with ATM_IV of matching DTE. If IV - Forecast_RV < 1.5pp, premium insufficient for short-vega.",
        "available": True,
    }
