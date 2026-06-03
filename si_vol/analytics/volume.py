"""Volume analysis helpers and historical ratio calculation. v.3.2"""
from __future__ import annotations
from datetime import date
from typing import Any, Optional
import numpy as np
import pandas as pd
from si_vol.config import VolConfig, ContractMeta, get_logger
from si_vol.helpers import null_val, is_null, calendar_to_trading_days

__all__ = [
    "avg_volume_nd", "activity_weight", "f2_reliability_label",
    "calc_historical_volume_ratio_by_dte"
]

log = get_logger(__name__)


def avg_volume_nd(df: pd.DataFrame, n: int, ref: date) -> Optional[float]:
    if df is None or df.empty:
        return None
    try:
        past = df[df["date"].dt.date < ref]
        return float(past["volume"].iloc[-n:].mean()) if len(past) >= n else None
    except Exception:
        return None


def activity_weight(df: pd.DataFrame, lb: int = 20) -> float:
    if df is None or df.empty:
        return 0.0
    tail = df.iloc[-lb:] if len(df) >= lb else df
    return round(float((tail["volume"] > 0).sum()) / len(tail), 4)


def f2_reliability_label(volume_ratio: Optional[float], aw: float) -> str:
    if volume_ratio is None or aw < 0.5:
        return "reduced"
    if volume_ratio < 10:
        return "high"
    if volume_ratio <= 30:
        return "adequate"
    return "reduced"


def calc_historical_volume_ratio_by_dte(
    ohlcv: dict[str, pd.DataFrame], contracts: dict[str, ContractMeta],
    expired_ohlcv: dict[str, pd.DataFrame], today: date,
    tgt_f1: int, tgt_f2: int, vol_cfg: VolConfig,
) -> dict[str, Any]:
    """F2/F1 volume ratio vs historical analogs."""
    lookback = vol_cfg.lookback_candles
    tol = vol_cfg.dte_tolerance

    v1 = avg_volume_nd(ohlcv.get("F1", pd.DataFrame()), lookback, today)
    v2 = avg_volume_nd(ohlcv.get("F2", pd.DataFrame()), lookback, today)

    # ── Explicit current-volume case handling ─────────────────────────────────
    if v1 is None or v2 is None:
        current_ratio_pct: Any = null_val("missing_current_volume")
        current_volume_status = "missing_current_volume"
        current_volume_warning: Any = {
            "code": "CURRENT_VOLUME_MISSING",
            "severity": "warning",
            "message": (
                "One or both of F1/F2 average volumes could not be computed. "
                "This usually means insufficient candle data was loaded for the "
                "lookback window. F2/F1 liquidity ratio is unavailable."
            ),
            "f1_avg_volume": v1,
            "f2_avg_volume": v2,
        }
    elif v1 <= 0:
        current_ratio_pct = null_val("zero_f1_volume")
        current_volume_status = "zero_f1_volume"
        current_volume_warning = {
            "code": "F1_ZERO_VOLUME",
            "severity": "critical",
            "message": (
                "F1 average volume is zero or negative. This is a critical data "
                "quality issue: the front contract shows no trading activity. "
                "All liquidity ratios are undefined. Check data source and "
                "contract roll status."
            ),
            "f1_avg_volume": v1,
            "f2_avg_volume": v2,
        }
    elif v2 == 0:
        current_ratio_pct = 0.0
        current_volume_status = "zero_f2_volume"
        current_volume_warning = {
            "code": "F2_ZERO_VOLUME",
            "severity": "warning",
            "message": (
                "F2 average volume is zero while F1 volume is positive. "
                "This is likely a data loading issue, trading halt, or inactive "
                "next contract. Treat F2/F1 liquidity comparison as suspicious."
            ),
            "f1_avg_volume": v1,
            "f2_avg_volume": v2,
        }
    else:
        current_ratio_pct = round((v2 / v1) * 100, 1)
        current_volume_status = "ok"
        current_volume_warning = None

    # ── Build next-contract role map ──────────────────────────────────────────
    all_sorted = sorted(
        [(contracts[r].expiry, r) for r in contracts if isinstance(contracts[r], ContractMeta)],
        key=lambda x: x[0],
    )
    next_role_map: dict[str, Optional[str]] = {}
    for i, (_, role) in enumerate(all_sorted):
        next_role_map[role] = all_sorted[i + 1][1] if i + 1 < len(all_sorted) else None

    # ── Collect historical analogs ────────────────────────────────────────────
    hist: list[float] = []
    for role, df1 in expired_ohlcv.items():
        if df1 is None or df1.empty or role not in contracts:
            continue
        exp1 = contracts[role].expiry
        nxt = next_role_map.get(role)
        if not nxt or nxt not in contracts:
            continue

        df2 = expired_ohlcv.get(nxt)
        if df2 is None or df2.empty:
            df2 = ohlcv.get(nxt)
        if df2 is None or df2.empty:
            continue
        exp2 = contracts[nxt].expiry

        try:
            d1 = df1.copy()
            d1["date"] = pd.to_datetime(d1["date"], errors="coerce")
            # v3.0.1C [Cluster C, Error 1.1]: DTE in trading days, not calendar days.
            # Old: d1["dte"] = (pd.Timestamp(exp1) - d1["date"]).dt.days  ← calendar
            d1["dte_cal"] = (pd.Timestamp(exp1) - d1["date"]).dt.days
            d1["dte"] = d1["dte_cal"].apply(lambda x: calendar_to_trading_days(x) if pd.notna(x) else np.nan)
            d1["v"] = d1["volume"]

            d2 = df2.copy()
            d2["date"] = pd.to_datetime(d2["date"], errors="coerce")
            # v3.0.1C [Cluster C, Error 1.1]: DTE in trading days, not calendar days.
            # Old: d2["dte"] = (pd.Timestamp(exp2) - d2["date"]).dt.days  ← calendar
            d2["dte_cal"] = (pd.Timestamp(exp2) - d2["date"]).dt.days
            d2["dte"] = d2["dte_cal"].apply(lambda x: calendar_to_trading_days(x) if pd.notna(x) else np.nan)
            d2["v"] = d2["volume"]

            m = pd.merge(
                d1[["date", "dte", "v"]].rename(columns={"dte": "d1", "v": "v1"}),
                d2[["date", "dte", "v"]].rename(columns={"dte": "d2", "v": "v2"}),
                on="date", how="inner",
            )
            mask = (abs(m["d1"] - tgt_f1) <= tol) & (abs(m["d2"] - tgt_f2) <= tol)
            cand = m[mask].sort_values("date").tail(lookback)
            if len(cand) < lookback:
                continue
            avg1, avg2 = cand["v1"].mean(), cand["v2"].mean()
            if avg1 > 0 and pd.notna(avg2):
                hist.append(round((avg2 / avg1) * 100, 1))
        except Exception as exc:
            log.debug("Vol ratio analog error for %s: %s", role, exc)

    # ── No historical analogs ─────────────────────────────────────────────────
    if not hist:
        return {
            "current_ratio_pct": current_ratio_pct,
            "current_volume_status": current_volume_status,
            "current_volume_warning": current_volume_warning,
            "current_avg_volume_F1": v1,
            "current_avg_volume_F2": v2,
            "historical_avg_pct": null_val("no_historical_analogs"),
            "historical_std_pct": null_val("insufficient_history"),
            "z_vs_history": null_val("insufficient_history"),
            "interpretation": "Недостаточно исторических аналогов",
            "note": f"DTE≈{tgt_f1}/{tgt_f2}",
            "llm_hint": "Lack of historical volume context; rely on current activity_weight.",
        }

    # ── Historical analogs found ──────────────────────────────────────────────
    h_mean = round(float(np.mean(hist)), 1)
    h_std = round(float(np.std(hist, ddof=1)), 1) if len(hist) > 1 else 0.0
    z: Any = (
        round((current_ratio_pct - h_mean) / h_std, 2)
        if (h_std > 0 and isinstance(current_ratio_pct, float))
        else null_val("insufficient_std")
    )

    if current_volume_status == "zero_f2_volume":
        interp = (
            "F2 volume is zero — possible data quality issue, trading halt, or "
            "inactive next contract. Do not interpret as normal illiquidity."
        )
    elif is_null(z):
        interp = "соответствует норме"
    elif z < -1.5:
        interp = "аномально неликвиден"
    elif z > 1.5:
        interp = "аномально ликвиден"
    else:
        interp = "в пределах нормы"

    cur_str = f"{current_ratio_pct:.1f}" if isinstance(current_ratio_pct, float) else "N/A"
    z_str = f"{z:.2f}" if isinstance(z, float) else "N/A"

    return {
        "current_ratio_pct": current_ratio_pct,
        "current_volume_status": current_volume_status,
        "current_volume_warning": current_volume_warning,
        "current_avg_volume_F1": v1,
        "current_avg_volume_F2": v2,
        "historical_avg_pct": h_mean,
        "historical_std_pct": h_std,
        "z_vs_history": z,
        "interpretation": f"F2 объём = {cur_str}% от F1 ({interp}, ист.ср={h_mean}%, z={z_str})",
        "note": f"DTE≈{tgt_f1}/{tgt_f2}, окно={lookback}д, допуск±{tol}д",
        "llm_hint": (
            "Use z_vs_history for liquidity context. z<-1.5 implies execution risk "
            "for calendars/BWB."
        ),
    }
