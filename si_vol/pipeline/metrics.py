"""Volatility metrics computation, ROC, regime classification, state labels.

v.3.1.1K v.3.1.1L v.3.1.2

v.3.1.2 [K.6, L.7, L.12]:
- K.6: compute_vol_metrics now calls check_percentile_rank_inversion for F1,
  detecting when YZ_5d < YZ_20d but pct_5d > pct_20d (structural break).
  Returns pct_ranks as 4th element of tuple.
- L.7: build_state_labels now accepts cal_rv_fmb_next for next-horizon FMB,
  outputs per-horizon calendar_rv_direction (_nearest, _next) and raw FMBs.
- L.12: YZ/CC horizon inversion detection — flags when YZ and CC show
  opposite direction trends at the same horizon or across horizons.

v.3.1.1L [L.6, L.7, L.8, L.9, L.11]:
- L.6: confidence_level now considers DQ warnings count. Old: only counted
  "unknown" labels → "high" confidence even with critical DQ warnings.
- L.7: overall_market_state now considers semivar asymmetry. Old: "calm" even
  with strong_downside_bias present. New: downside_asymmetry="present" → "tense".
- L.8: strategy_hint now receives model_reliability parameter. Old: "neutral"
  even with unreliable HAR model. New: unreliable → "cautious"/"avoid".
- L.9: _detect_label_conflicts now checks DQ vs label contradictions:
  high confidence + critical warnings, calm + downside asymmetry.
- L.11: vol_trend now considers 10d ROC spike. Old: roc10d=+30% ignored
  because roc5d=-4%. New: mixed signal → "mixed_cooling_with_recent_spike".
"""
from __future__ import annotations
from typing import Any, Optional
import pandas as pd
from si_vol.config import PipelineConfig, ThresholdConfig, WINDOWS, SEMIVAR_WINDOWS, get_logger
from si_vol.helpers import r_vol, r_ratio, r_pct, r_kurt, null_val, is_null, vscalar
from si_vol.estimators.volatility import (
    yang_zhang_series, cc_vol_series, semivariance_ann,
    realized_skew, realized_kurtosis, vol_of_vol, latest, at_offset
)
from si_vol.analytics.classifiers import classify_semivar_asymmetry, classify_basis_vol

__all__ = ["compute_vol_metrics", "compute_semivar_asymmetry", "compute_roc", "classify_regime", "build_state_labels"]

log = get_logger(__name__)


def compute_vol_metrics(ohlcv: dict[str, pd.DataFrame], days_since_f0: int, cfg: PipelineConfig) -> tuple[dict, dict, dict, dict]:
    """Computes YZ/CC vol, semivariance, VoV, skew, kurtosis for F0/F1/F2.

    v3.1.1K [K.1]: When F0 is expired (days_since_f0 > 0), ALL rolling metrics
    are frozen (is_frozen=True), not just 5d. Old code only marked 5d as stale,
    leaving 20d/60d/250d active — producing zombie data that downstream modules
    incorrectly consumed.

    v.3.1.2 [K.6]: After computing vol_data, calls check_percentile_rank_inversion
    for F1 role to detect when YZ_5d < YZ_20d but pct_5d > pct_20d (or vice versa).
    Adds pct_rank_inversion and pct_ranks to F1 vol_data. Also returns pct_ranks
    as 4th element of the return tuple.

    v.3.1.2 [L.12]: YZ/CC horizon inversion detection — flags when YZ and CC
    show opposite direction trends at the same horizon (vs 60d baseline) or
    across horizons (5d vs 20d term structure disagreement). Adds yz_cc_inversion
    to F1 vol_data.

    Returns:
        (vol_data, vol_series, semi_nobs, pct_ranks)
    """
    tdy = cfg.vol.tdy
    vol_data, vol_series, semi_nobs = {}, {}, {}
    for role in ("F0", "F1", "F2"):
        df = ohlcv.get(role)
        if df is None or len(df) == 0:
            continue
        vd: dict[str, Any] = {}
        vs: dict[str, Any] = {}
        sn: dict[str, Any] = {}
        is_frozen = (role == "F0" and days_since_f0 > 0 and cfg.thr.expired_freeze_all_windows)
        # Old (v3.1): only 5d stale — is_stale = (role == "F0" and days_since_f0 > 0)
        is_stale_5d_only = (role == "F0" and days_since_f0 > 0 and not cfg.thr.expired_freeze_all_windows)

        for w in WINDOWS:
            # v3.1.1K [K.1]: Full freeze policy — ALL windows frozen when expired
            if is_frozen:
                vd[f"YZ_{w}d"] = {"value": None, "available": False,
                                    "reason": "F0_expired_frozen",
                                    "is_frozen": True,
                                    "frozen_window": f"{w}d"}
                vd[f"CC_{w}d"] = {"value": None, "available": False,
                                    "reason": "F0_expired_frozen",
                                    "is_frozen": True,
                                    "frozen_window": f"{w}d"}
                continue
            # Old (v3.1): only 5d stale
            if is_stale_5d_only and w == 5:
                vd[f"YZ_{w}d"] = null_val("F0_expired_5d_stale")
                vd[f"CC_{w}d"] = null_val("F0_expired_5d_stale")
                continue
            if len(df) >= w + 1:
                yz = yang_zhang_series(df, w, tdy)
                cc = cc_vol_series(df, w, tdy)
                vs[f"YZ_{w}d"] = yz
                vs[f"CC_{w}d"] = cc
                vd[f"YZ_{w}d"] = r_vol(latest(yz))
                vd[f"CC_{w}d"] = r_vol(latest(cc))
                if w in (5, 20, 60):
                    vd[f"skew_{w}d"] = r_ratio(realized_skew(df, w))
                    vd[f"kurtosis_{w}d"] = r_kurt(realized_kurtosis(df, w))
                    # v3.1.1K [K.3]: vol_of_vol now takes tdy parameter for annualization
                    vd[f"vol_of_vol_{w}d"] = r_vol(vol_of_vol(yz, w, tdy=tdy))
            else:
                vd[f"YZ_{w}d"] = null_val(f"insufficient_data_need_{w+1}_bars")
                vd[f"CC_{w}d"] = null_val(f"insufficient_data_need_{w+1}_bars")
        for w in SEMIVAR_WINDOWS:
            # v3.1.1K [K.1]: Full freeze policy — semivariance also frozen
            if is_frozen:
                vd[f"semivar_down_{w}d"] = {"value": None, "available": False,
                                            "reason": "F0_expired_frozen",
                                            "is_frozen": True}
                vd[f"semivar_up_{w}d"] = {"value": None, "available": False,
                                          "reason": "F0_expired_frozen",
                                          "is_frozen": True}
                sn[f"n_down_{w}d"] = 0
                sn[f"n_up_{w}d"] = 0
                continue
            if is_stale_5d_only and w == 5:
                vd[f"semivar_down_{w}d"] = null_val("F0_expired_5d_stale")
                vd[f"semivar_up_{w}d"] = null_val("F0_expired_5d_stale")
                sn[f"n_down_{w}d"] = 0
                sn[f"n_up_{w}d"] = 0
                continue
            sd, nd = semivariance_ann(df, w, "down", tdy)
            su, nu = semivariance_ann(df, w, "up", tdy)
            vd[f"semivar_down_{w}d"] = r_vol(sd)
            vd[f"semivar_up_{w}d"] = r_vol(su)
            sn[f"n_down_{w}d"] = nd
            sn[f"n_up_{w}d"] = nu
        # v3.1.1K [K.1]: Mark entire F0 with is_frozen flag at the top level
        if is_frozen:
            vd["is_frozen"] = True
            vd["frozen_reason"] = "expired_contract_all_windows_frozen"
        vol_data[role] = vd
        vol_series[role] = vs
        semi_nobs[role] = sn
    # v.3.1.2 [K.6]: Percentile rank inversion check.
    # When YZ_5d < YZ_20d but pct_5d > pct_20d (or vice versa), flag it.
    # This indicates a structural break in the 250d window.
    from si_vol.estimators.volatility import percentile_rank_250, check_percentile_rank_inversion

    pct_ranks: dict[str, Any] = {}
    pct_inversion: dict[str, Any] = {}
    for role in ("F1",):
        vs = vol_series.get(role, {})
        yz_5d_s = vs.get("YZ_5d")
        yz_20d_s = vs.get("YZ_20d")
        if yz_5d_s is not None and len(yz_5d_s.dropna()) >= 30:
            pct_5d = percentile_rank_250(yz_5d_s)
            pct_ranks[f"{role}_YZ_5d_pct_250d"] = pct_5d
        else:
            pct_5d = None
            pct_ranks[f"{role}_YZ_5d_pct_250d"] = None
        if yz_20d_s is not None and len(yz_20d_s.dropna()) >= 30:
            pct_20d = percentile_rank_250(yz_20d_s)
            pct_ranks[f"{role}_YZ_20d_pct_250d"] = pct_20d
        else:
            pct_20d = None
            pct_ranks[f"{role}_YZ_20d_pct_250d"] = None

        # v.3.1.2 [K.6]: Check for inversion
        val_5d = vol_data.get(role, {}).get("YZ_5d")
        val_20d = vol_data.get(role, {}).get("YZ_20d")
        # Extract float values if wrapped in dict
        if isinstance(val_5d, dict):
            val_5d = val_5d.get("value")
        if isinstance(val_20d, dict):
            val_20d = val_20d.get("value")

        inv_result = check_percentile_rank_inversion(
            val_5d, val_20d, pct_5d, pct_20d, "5d", "20d"
        )
        pct_inversion[f"{role}_5d_vs_20d"] = inv_result

    # Add percentile ranks and inversion to F1 vol_data
    if "F1" in vol_data:
        vol_data["F1"].update({k: v for k, v in pct_ranks.items() if k.startswith("F1_")})
        vol_data["F1"]["pct_rank_inversion"] = pct_inversion.get("F1_5d_vs_20d", {})

    # v.3.1.2 [L.12]: YZ/CC horizon inversion detection.
    # When YZ and CC show opposite direction trends at the same horizon,
    # this signals a structural inconsistency (e.g. overnight vs intraday disagreement).
    yz_cc_inversion: dict[str, Any] = {}
    for role in ("F1",):
        vd = vol_data.get(role, {})
        for w in (5, 20):
            yz_val = vd.get(f"YZ_{w}d")
            cc_val = vd.get(f"CC_{w}d")
            # Extract float values if wrapped
            yz_f = yz_val if isinstance(yz_val, (int, float, type(None))) else (yz_val.get("value") if isinstance(yz_val, dict) else None)
            cc_f = cc_val if isinstance(cc_val, (int, float, type(None))) else (cc_val.get("value") if isinstance(cc_val, dict) else None)

            if yz_f is not None and cc_f is not None and yz_f != 0 and cc_f != 0:
                # Check if YZ and CC are on opposite sides of their 60d counterpart
                yz_60 = vd.get(f"YZ_60d")
                cc_60 = vd.get(f"CC_60d")
                yz_60_f = yz_60 if isinstance(yz_60, (int, float, type(None))) else (yz_60.get("value") if isinstance(yz_60, dict) else None)
                cc_60_f = cc_60 if isinstance(cc_60, (int, float, type(None))) else (cc_60.get("value") if isinstance(cc_60, dict) else None)

                yz_trend = "up" if yz_f > (yz_60_f or yz_f) else "down"
                cc_trend = "up" if cc_f > (cc_60_f or cc_f) else "down"

                same_horizon_inversion = yz_trend != cc_trend

                yz_cc_inversion[f"{role}_{w}d"] = {
                    "same_horizon_inversion": same_horizon_inversion,
                    "yz_direction": yz_trend,
                    "cc_direction": cc_trend,
                    "YZ": yz_f,
                    "CC": cc_f,
                }

    # Check cross-horizon inversion: YZ_5d vs YZ_20d trend differs from CC_5d vs CC_20d trend
    for role in ("F1",):
        vd = vol_data.get(role, {})
        yz_5 = vd.get("YZ_5d")
        yz_20 = vd.get("YZ_20d")
        cc_5 = vd.get("CC_5d")
        cc_20 = vd.get("CC_20d")
        yz_5_f = yz_5 if isinstance(yz_5, (int, float, type(None))) else (yz_5.get("value") if isinstance(yz_5, dict) else None)
        yz_20_f = yz_20 if isinstance(yz_20, (int, float, type(None))) else (yz_20.get("value") if isinstance(yz_20, dict) else None)
        cc_5_f = cc_5 if isinstance(cc_5, (int, float, type(None))) else (cc_5.get("value") if isinstance(cc_5, dict) else None)
        cc_20_f = cc_20 if isinstance(cc_20, (int, float, type(None))) else (cc_20.get("value") if isinstance(cc_20, dict) else None)

        if all(v is not None for v in [yz_5_f, yz_20_f, cc_5_f, cc_20_f]):
            yz_cross = "up" if yz_5_f > yz_20_f else "down"
            cc_cross = "up" if cc_5_f > cc_20_f else "down"
            cross_horizon_inversion = yz_cross != cc_cross
            yz_cc_inversion[f"{role}_cross_horizon"] = {
                "cross_horizon_inversion": cross_horizon_inversion,
                "yz_trend": yz_cross,
                "cc_trend": cc_cross,
            }

    if "F1" in vol_data:
        vol_data["F1"]["yz_cc_inversion"] = yz_cc_inversion

    return vol_data, vol_series, semi_nobs, pct_ranks  # v.3.1.2 [K.6]: added pct_ranks


def compute_semivar_asymmetry(vol_data: dict, semi_nobs: dict, thr: ThresholdConfig) -> dict[str, Any]:
    """Classifies semivariance asymmetry for F1/F2 across 5d and 20d windows."""
    result: dict[str, Any] = {}
    for role in ("F1", "F2"):
        vd = vol_data.get(role, {})
        sn = semi_nobs.get(role, {})
        for w in (5, 20):
            sd_raw = vd.get(f"semivar_down_{w}d")
            su_raw = vd.get(f"semivar_up_{w}d")
            sd = sd_raw if isinstance(sd_raw, float) else (sd_raw.get("value") if isinstance(sd_raw, dict) else None)
            su = su_raw if isinstance(su_raw, float) else (su_raw.get("value") if isinstance(su_raw, dict) else None)
            nd = sn.get(f"n_down_{w}d")
            nu = sn.get(f"n_up_{w}d")
            result[f"{role}_{w}d"] = classify_semivar_asymmetry(sd, su, nd, nu, thr)
    result["note"] = "Ratio >=1.3=asymmetry. semivar_up=0->extreme_downside. Affects put-skew."
    return result


def compute_roc(vol_series: dict) -> dict[str, Any]:
    """Computes rate-of-change for F1 YZ volatility series.

    v.3.1.1L [L.11]: Added 10d ROC spike detection in momentum label.
    Old: momentum_5d_vs_20d only compared roc5d vs roc20d, ignoring roc10d.
    A roc10d spike (e.g. +30%) with roc5d cooling (-4%) is a mixed signal
    that the old code classified as simple "stable_momentum" or "gradual_cooling".
    Now: when roc10d > 15% and roc5d < 0, momentum includes "recent_spike" flag.
    """
    roc: dict[str, Any] = {}
    for w in (5, 20):
        s = vol_series.get("F1", {}).get(f"YZ_{w}d")
        for lb in (5, 10, 20):
            cur = latest(s)
            prev = at_offset(s, lb)
            # BUG-4 FIX: explicit is not None guard (0.0 is valid vol)
            if cur is not None and prev is not None and prev > 0:
                roc[f"F1_YZ_{w}d_roc_{lb}d_pct"] = r_pct((cur - prev) / prev * 100)
            else:
                roc[f"F1_YZ_{w}d_roc_{lb}d_pct"] = null_val(f"insufficient_{lb}d")
    roc5 = roc.get("F1_YZ_5d_roc_5d_pct")
    roc20 = roc.get("F1_YZ_5d_roc_20d_pct")
    # v.3.1.1L [L.11]: Also extract 10d ROC for mixed signal detection
    roc10 = roc.get("F1_YZ_5d_roc_10d_pct")

    if is_null(roc5) or is_null(roc20):
        roc["momentum_5d_vs_20d"] = "unknown"
    else:
        a5 = abs(roc5)
        a20 = abs(roc20)
        # v.3.1.1L [L.11]: Check for 10d ROC spike — mixed signal detection.
        # Old: only compared roc5 vs roc20 magnitudes, ignoring roc10d.
        # A +30% spike over 10d with -4% over 5d means vol was rising
        # until very recently — this is NOT "stable_momentum".
        has_10d_spike = False
        roc10_val = None
        if not is_null(roc10):
            roc10_val = roc10
            # v.3.1.1L: Spike threshold — 15% change over 10d is significant
            if abs(roc10_val) > 15.0:
                has_10d_spike = True

        # Old (v3.1): simple magnitude comparison
        #   if a5 > a20 * 1.5: momentum = "accelerating_cooling/warming"
        #   elif a5 < a20 * 0.5: momentum = "decelerating_cooling/warming"
        #   else: momentum = "stable_momentum"
        if a5 > a20 * 1.5:
            base_momentum = "accelerating_cooling" if roc5 < 0 else "accelerating_warming"
        elif a5 < a20 * 0.5:
            base_momentum = "decelerating_cooling" if roc5 < 0 else "decelerating_warming"
        else:
            base_momentum = "stable_momentum"

        # v.3.1.1L [L.11]: Append mixed signal flag when 10d spike contradicts 5d.
        # Example: roc5d=-4.2%, roc10d=+29.8% — vol was spiking until very
        # recently, now cooling. This is NOT simply "gradual_cooling" or "stable".
        if has_10d_spike and roc10_val is not None:
            if roc5 < 0 and roc10_val > 0:
                # 5d cooling but 10d warming → recent reversal
                roc["momentum_5d_vs_20d"] = f"mixed_cooling_with_recent_spike"
            elif roc5 > 0 and roc10_val < 0:
                # 5d warming but 10d cooling → recent reversal
                roc["momentum_5d_vs_20d"] = f"mixed_warming_with_recent_cooling"
            else:
                roc["momentum_5d_vs_20d"] = base_momentum
        else:
            roc["momentum_5d_vs_20d"] = base_momentum

    return roc


def classify_regime(
    pct_ranks: dict, vol_data: dict, thr: Optional[ThresholdConfig] = None,
    previous_regime: Optional[dict] = None,
) -> dict[str, Any]:
    """Classifies volatility regime level and dynamics.

    v3.0.1D [Cluster D] changes:
    - Error 1.4: Hysteresis via dead zones around level/dynamics boundaries.
      Without hysteresis, a 0.1pp percentile change flips the label.
    - Error 1.7: Accepts previous_regime for state memory / persistence tracking.
      Returns regime_changed and previous_level/previous_dynamics.
    - Error 1.7: Fixes semantically impossible composites:
      crisis_compression → crisis_deescalation, crisis_stable → crisis_sustained,
      low_short_term_spike → low_surge.
    - Error 1.7: Uses YZ_60d for long-term dynamics context when available.

    Args:
        pct_ranks: Percentile rank dict (must contain F1_YZ_20d_pct_250d).
        vol_data: Volatility data dict with F1 sub-dict.
        thr: ThresholdConfig (uses regime_level_dead_zone, regime_dynamics_dead_zone).
        previous_regime: Dict from previous classify_regime call (for hysteresis).
    """
    if thr is None:
        thr = ThresholdConfig()

    p20 = pct_ranks.get("F1_YZ_20d_pct_250d")
    if is_null(p20):
        return {
            "level": "unknown", "dynamics": "unknown", "composite": "unknown",
            "note": "Percentile unavailable.",
            "regime_changed": False, "previous_level": None, "previous_dynamics": None,
        }

    # v3.0.1D [Cluster D, Error 1.4]: Hysteresis for level classification.
    # Old: level = "low" if p20 < 20 else "normal" if p20 < 65 else "elevated" if p20 < 90 else "crisis"
    # Now: if previous level is known, use asymmetric boundaries.
    # Entering a more extreme level requires crossing further into it.
    # Exiting a level requires crossing past the boundary + dead_zone.
    dz = thr.regime_level_dead_zone
    prev_level = previous_regime.get("level") if isinstance(previous_regime, dict) else None

    # v3.0.1D: Hysteresis logic — different thresholds for entering vs leaving a level.
    # If no previous regime, use the simple thresholds (first run).
    if prev_level is None:
        # Old: level = "low" if p20 < 20 else "normal" if p20 < 65 else "elevated" if p20 < 90 else "crisis"
        if p20 < 20:
            level = "low"
        elif p20 < 65:
            level = "normal"
        elif p20 < 90:
            level = "elevated"
        else:
            level = "crisis"
    else:
        # v3.0.1D: Apply hysteresis — harder to leave current level.
        level = prev_level
        # Check transitions with dead zone offset
        if prev_level == "low":
            if p20 >= 20 + dz:  # need to cross well above 20 to leave 'low'
                level = "normal"
        elif prev_level == "normal":
            if p20 < 20 - dz:   # need to drop well below 20 to enter 'low'
                level = "low"
            elif p20 >= 65 + dz:  # need to cross well above 65 to enter 'elevated'
                level = "elevated"
        elif prev_level == "elevated":
            if p20 < 65 - dz:   # need to drop well below 65 to leave 'elevated'
                level = "normal"
            elif p20 >= 90 + dz:  # need to cross well above 90 to enter 'crisis'
                level = "crisis"
        elif prev_level == "crisis":
            if p20 < 90 - dz:   # need to drop well below 90 to leave 'crisis'
                level = "elevated"
        # If none of the transition conditions met, stay in prev_level (hysteresis)

    # v3.0.1D [Cluster D, Error 1.4 + 1.7]: Hysteresis for dynamics classification.
    yz5 = vscalar(vol_data.get("F1", {}), "YZ_5d")
    yz20 = vscalar(vol_data.get("F1", {}), "YZ_20d")
    # v3.0.1D [Cluster D, Error 1.7]: Also check YZ_60d for long-term context.
    yz60 = vscalar(vol_data.get("F1", {}), "YZ_60d")
    dyn = "unknown"
    prev_dyn = previous_regime.get("dynamics") if isinstance(previous_regime, dict) else None
    ddz = thr.regime_dynamics_dead_zone

    # Old: dyn = "compression" if r < 0.75 else ("stable" if r <= 1.1 else "short_term_spike")
    if yz5 is not None and yz20 is not None and yz20 > 0:
        r = yz5 / yz20
        if prev_dyn is None:
            # First run — simple thresholds
            if r < 0.75:
                dyn = "compression"
            elif r <= 1.1:
                dyn = "stable"
            else:
                dyn = "short_term_spike"
        else:
            # v3.0.1D: Hysteresis for dynamics
            dyn = prev_dyn
            if prev_dyn == "compression":
                if r >= 0.75 + ddz:
                    dyn = "stable"
            elif prev_dyn == "stable":
                if r < 0.75 - ddz:
                    dyn = "compression"
                elif r > 1.1 + ddz:
                    dyn = "short_term_spike"
            elif prev_dyn == "short_term_spike":
                if r <= 1.1 - ddz:
                    dyn = "stable"
            elif prev_dyn == "unknown":
                # Fall through to simple classification
                if r < 0.75:
                    dyn = "compression"
                elif r <= 1.1:
                    dyn = "stable"
                else:
                    dyn = "short_term_spike"

        # v3.0.1D [Cluster D, Error 1.7]: YZ_60d long-term dynamics override.
        # If yz5 ≈ yz20 << yz60, that's NOT 'stable' — that's compression from 60d.
        # This catches the case where vol has dropped from a high 60d level
        # but yz5/yz20 ratio is ≈1.0 (so old code says 'stable').
        if dyn == "stable" and yz60 is not None and yz60 > 0:
            ratio_20_to_60 = yz20 / yz60
            if ratio_20_to_60 < 0.85:
                # yz20 significantly below yz60 — vol is compressing from 60d level
                dyn = "compression_from_60d"

    # v3.0.1D [Cluster D, Error 1.7]: Fix semantically impossible composites.
    # crisis_compression → crisis_deescalation (vol is high but falling)
    # crisis_stable → crisis_sustained (vol is high and staying)
    # low_short_term_spike → low_surge (spike at low level is a surge, not a spike)
    composite = f"{level}_{dyn}"
    composite_corrections = {
        "crisis_compression": "crisis_deescalation",
        "crisis_compression_from_60d": "crisis_deescalation",
        "crisis_stable": "crisis_sustained",
        "low_short_term_spike": "low_surge",
    }
    # Old: composite = f"{level}_{dyn}"
    composite = composite_corrections.get(composite, composite)

    # v3.0.1D [Cluster D, Error 1.7]: Track regime transitions.
    regime_changed = False
    if prev_level is not None and level != prev_level:
        regime_changed = True
    if prev_dyn is not None and dyn != prev_dyn and prev_dyn != "unknown":
        regime_changed = True

    return {
        "level": level, "dynamics": dyn, "composite": composite, "note": "",
        "regime_changed": regime_changed,
        "previous_level": prev_level, "previous_dynamics": prev_dyn,
    }


def build_state_labels(
    cross: dict, stress_obj: dict, semivar_asym: dict, f2_rel: str, regime: dict,
    roc: dict, cal_rv_fmb: Optional[float],
    basis_vol_20: Optional[float], thr: ThresholdConfig,
    cal_rv_fmb_next: Optional[float] = None,  # v.3.1.2 [L.7]: FMB for next_thu horizon
    previous_state_labels: Optional[dict] = None,  # v3.0.1D [Cluster D, Error 1.7]
    dq_warnings: Optional[list] = None,  # v.3.1.1L [L.6, L.8, L.9]
    model_reliability: str = "reliable",  # v.3.1.1L [L.8]: "reliable"/"unreliable"/"degraded"
) -> dict[str, Any]:
    """Builds human-readable state label dict for LLM consumption.

    v3.0.1D [Cluster D] changes:
    - Error 1.5: vol_trend now uses momentum_5d_vs_20d from compute_roc(),
      not just roc5. 5 states: accelerating_cooling, gradual_cooling,
      stable, gradual_warming, accelerating_warming.
    - Error 1.5b: roc_neutral_zone dead zone around roc5=0.
      Within ±2pp (default), vol_trend = 'stable' instead of flipping.
    - Error 1.7: Accepts previous_state_labels for regime persistence tracking.
      Returns regime_changed and regime_persistence_days.
    - Error 1.9: Added overall_market_state aggregated label,
      strategy_hint, confidence_level, and label_conflicts detection.

    v.3.1.1L [L.6, L.7, L.8, L.9, L.11]:
    - L.6: confidence_level now considers DQ warnings (critical → "low").
    - L.7: overall_market_state now considers semivar asymmetry.
    - L.8: strategy_hint now receives model_reliability.
    - L.9: _detect_label_conflicts now checks DQ vs label contradictions.
    - L.11: vol_trend handles mixed signals from 10d ROC spike.
    """
    r20 = cross.get("ratio_20d")
    roc5 = roc.get("F1_YZ_5d_roc_5d_pct")
    momentum = roc.get("momentum_5d_vs_20d", "unknown")  # v3.0.1D [Cluster D, Error 1.5]
    asym_20d = semivar_asym.get("F1_20d", {})
    asym_label = asym_20d.get("label", "") if isinstance(asym_20d, dict) else ""
    downside_asym = (
        "present" if asym_label in ("moderate_downside_bias", "strong_downside_bias",
                                     "extreme_downside", "extreme_downside_bias",
                                     "possible_strong_downside_bias",
                                     "possible_extreme_downside_bias",
                                     "possible_moderate_downside_bias")
        else "mild" if asym_label == "mild_downside_bias"
        else "absent" if asym_label == "symmetric"
        else "unknown"
    )
    basis_vol_label = classify_basis_vol(basis_vol_20, thr)

    # v3.0.1D [Cluster D, Error 1.5 + 1.5b]: vol_trend now uses multi-horizon ROC.
    # v.3.1.1L [L.11]: Handles mixed signals from 10d ROC spike.
    nz = thr.roc_neutral_zone  # v3.0.1D [Cluster D, Error 1.5b]

    if is_null(roc5):
        vol_trend = "unknown"
    elif roc5 < thr.roc_fast_cooling and momentum == "accelerating_cooling":
        vol_trend = "accelerating_cooling"
    elif roc5 < thr.roc_fast_cooling:
        vol_trend = "fast_cooling"  # very fast but no momentum signal
    elif roc5 < -nz:
        # v3.0.1D: Below neutral zone → cooling
        if momentum == "accelerating_cooling":
            vol_trend = "accelerating_cooling"
        elif momentum == "decelerating_cooling":
            vol_trend = "decelerating_cooling"
        # v.3.1.1L [L.11]: Mixed signal — 5d cooling but 10d spike
        elif momentum == "mixed_cooling_with_recent_spike":
            vol_trend = "mixed_cooling_with_recent_spike"
        else:
            vol_trend = "gradual_cooling"
    elif roc5 <= nz:
        # v3.0.1D [Cluster D, Error 1.5b]: Within neutral zone → stable
        vol_trend = "stable"
    else:
        # roc5 > nz → warming
        if momentum == "accelerating_warming":
            vol_trend = "accelerating_warming"
        elif momentum == "decelerating_warming":
            vol_trend = "decelerating_warming"
        # v.3.1.1L [L.11]: Mixed signal — 5d warming but 10d cooling
        elif momentum == "mixed_warming_with_recent_cooling":
            vol_trend = "mixed_warming_with_recent_cooling"
        else:
            vol_trend = "gradual_warming"

    # ── v3.0.1D [Cluster D, Error 1.9]: Aggregated market state ──────────
    regime_composite = regime.get("composite", "unknown")
    regime_level = regime.get("level", "unknown")
    stress_label = "unknown" if is_null(stress_obj.get("value")) else stress_obj.get("label", "unknown")

    # v.3.1.1L [L.7]: overall_market_state now considers semivar asymmetry.
    overall_market_state = _compute_overall_market_state(
        regime_level, regime_composite, vol_trend, stress_label, downside_asym
    )

    # v.3.1.1L [L.8]: strategy_hint now receives model_reliability.
    strategy_hint = _compute_strategy_hint(
        regime_level, vol_trend, stress_label, downside_asym,
        model_reliability=model_reliability,
    )

    # ── v3.0.1D [Cluster D, Error 1.9]: Confidence level ────────────────
    base_labels = {
        "front_vs_next_vol": "unknown" if is_null(r20) else ("similar" if r20 < 1.03 else "front_richer"),
        "front_specific_stress": stress_label,
        "downside_asymmetry": downside_asym,
        "f2_reliability": f2_rel,
        "vol_regime": regime_composite,
        "vol_trend": vol_trend,
        # v.3.1.2 [L.7]: calendar_rv_direction now includes per-horizon direction.
        # Old: scalar "backwardation"/"contango"/"flat" without horizon context.
        # Term structure can be in backwardation at 1wk but contango at 2wk.
        "calendar_rv_direction": (
            "backwardation" if cal_rv_fmb is not None and cal_rv_fmb > 0
            else "contango" if cal_rv_fmb is not None and cal_rv_fmb < 0
            else "flat"
        ),
        "calendar_rv_direction_nearest": (  # v.3.1.2 [L.7]
            "backwardation" if cal_rv_fmb is not None and cal_rv_fmb > 0
            else "contango" if cal_rv_fmb is not None and cal_rv_fmb < 0
            else "flat"
        ),
        "calendar_rv_direction_next": (  # v.3.1.2 [L.7]
            "backwardation" if cal_rv_fmb_next is not None and cal_rv_fmb_next > 0
            else "contango" if cal_rv_fmb_next is not None and cal_rv_fmb_next < 0
            else "flat"
        ),
        "calendar_rv_fmb_nearest": cal_rv_fmb,   # v.3.1.2 [L.7]: raw FMB for nearest
        "calendar_rv_fmb_next": cal_rv_fmb_next,  # v.3.1.2 [L.7]: raw FMB for next
        "basis_vol_label": basis_vol_label,
    }
    unknown_count = sum(1 for v in base_labels.values() if v == "unknown" or v is None)
    total_count = len(base_labels)

    # v.3.1.1L [L.6]: confidence_level now considers DQ warnings.
    # Old: only counted unknown labels → "high" confidence even with
    # critical DQ warnings like INSUFFICIENT_DATA, LOW_R_SQUARED.
    # Now: DQ warnings degrade confidence regardless of label completeness.
    n_critical_warnings = 0
    n_total_warnings = 0
    if dq_warnings and isinstance(dq_warnings, list):
        for w in dq_warnings:
            if isinstance(w, dict):
                n_total_warnings += 1
                if w.get("severity") == "critical":
                    n_critical_warnings += 1

    # Old (v3.1):
    #   if unknown_count >= 4: confidence_level = "low"
    #   elif unknown_count >= 2: confidence_level = "medium"
    #   else: confidence_level = "high"
    # v.3.1.1L [L.6]: DQ warnings override label-based confidence.
    if n_critical_warnings >= 1:
        confidence_level = "low"
    elif n_total_warnings >= 2:
        confidence_level = "low"
    elif n_total_warnings >= 1:
        confidence_level = "medium"
    elif unknown_count >= 4:
        confidence_level = "low"
    elif unknown_count >= 2:
        confidence_level = "medium"
    else:
        confidence_level = "high"

    # ── v3.0.1D [Cluster D, Error 1.9]: Semantic invariant checks ───────
    # v.3.1.1L [L.9]: Expanded with DQ vs label contradiction checks.
    label_conflicts = _detect_label_conflicts(
        base_labels,
        confidence_level=confidence_level,
        n_critical_warnings=n_critical_warnings,
        overall_market_state=overall_market_state,
    )

    # ── v3.0.1D [Cluster D, Error 1.7]: Regime persistence ──────────────
    prev_regime_composite = (
        previous_state_labels.get("vol_regime")
        if isinstance(previous_state_labels, dict) else None
    )
    regime_changed = (
        prev_regime_composite is not None
        and regime_composite != prev_regime_composite
    )
    prev_persistence = (
        previous_state_labels.get("regime_persistence_days", 0)
        if isinstance(previous_state_labels, dict) else 0
    )
    regime_persistence_days = 1 if regime_changed else (prev_persistence + 1)

    return {
        **base_labels,
        # v3.0.1D [Cluster D, Error 1.9]: Aggregated state and recommendations
        "overall_market_state": overall_market_state,
        "strategy_hint": strategy_hint,
        "confidence_level": confidence_level,
        "label_conflicts": label_conflicts,
        # v3.0.1D [Cluster D, Error 1.7]: Regime transition tracking
        "regime_changed": regime_changed,
        "regime_persistence_days": regime_persistence_days,
    }


# ── v3.0.1D [Cluster D, Error 1.9]: Helper functions ─────────────────────

def _compute_overall_market_state(
    regime_level: str, regime_composite: str, vol_trend: str,
    stress_label: str,
    downside_asym: str = "absent",  # v.3.1.1L [L.7]: added parameter
) -> str:
    """v3.0.1D [Cluster D, Error 1.9] + v.3.1.1L [L.7]: Compute a single aggregated
    market state from the individual regime/label signals.

    Provides a one-word summary that answers 'what kind of market is it?'
    for LLM consumers who should not need to synthesise 10+ labels.

    v.3.1.1L [L.7]: Now considers semivar asymmetry. Old: "calm" even when
    downside_asymmetry="present" (strong_downside_bias in F1/F2). New:
    downside_asymmetry="present" at normal regime → "tense" (not "calm").

    States:
    - crisis:  regime level = crisis
    - volatile: regime level = elevated, or stressed + warming
    - tense:   regime level = normal but with stress signals OR downside asymmetry
    - calm:    regime level = low or normal_stable with no stress and no asymmetry
    - uncertain: too many unknowns to classify
    """
    if regime_level == "unknown":
        return "uncertain"

    # Crisis dominates everything
    if regime_level == "crisis":
        return "crisis"

    # Elevated vol with any stress → volatile
    if regime_level == "elevated":
        if stress_label in ("elevated", "extreme"):
            return "volatile"
        return "volatile"  # elevated is inherently volatile

    # Normal regime — check for tension signals
    if regime_level == "normal":
        has_stress = stress_label in ("elevated", "extreme")
        warming = vol_trend in ("accelerating_warming", "gradual_warming")
        # v.3.1.1L [L.7]: downside_asymmetry="present" → tense (not calm).
        # Old: strong_downside_bias was completely ignored.
        # If F1/F2 semivar shows strong downside bias, market is NOT calm
        # even if regime is normal_stable — put-skew is elevated.
        has_asymmetry = downside_asym in ("present", "mild")
        if has_stress or warming or has_asymmetry:
            return "tense"
        return "calm"

    # Low regime — generally calm
    if regime_level == "low":
        # But a surge at low level could be tense
        if "surge" in regime_composite or "spike" in regime_composite:
            return "tense"
        # v.3.1.1L [L.7]: downside asymmetry even at low level → tense
        if downside_asym == "present":
            return "tense"
        return "calm"

    return "uncertain"


def _compute_strategy_hint(
    regime_level: str, vol_trend: str,
    stress_label: str, downside_asym: str,
    model_reliability: str = "reliable",  # v.3.1.1L [L.8]
) -> str:
    """v3.0.1D [Cluster D, Error 1.9] + v.3.1.1L [L.8]: Compute a strategy
    recommendation from the current market state.

    v.3.1.1L [L.8]: Now considers model reliability. Old: "neutral" even when
    HAR model was completely unreliable (betas_plausible=False, R²=0.14).
    Now: when model_reliability != "reliable", strategy is at least "cautious".

    Hints:
    - short_vol_favorable: high vol + stressed → selling premium has edge
    - long_vol_favorable: low vol + complacent → buying vol has edge
    - cautious: mixed signals or transitions OR unreliable model
    - neutral: no clear edge with reliable model
    - avoid_vol_strategies: too many unknowns or model unreliable
    """
    if regime_level == "unknown":
        return "avoid_vol_strategies"

    # v.3.1.1L [L.8]: Model reliability gate.
    # When model is unreliable, strategy should be at least "cautious".
    # Old: model reliability was not considered at all.
    is_model_unreliable = model_reliability in ("unreliable", "degraded")

    cooling = vol_trend in ("fast_cooling", "accelerating_cooling", "gradual_cooling",
                            "decelerating_cooling", "mixed_cooling_with_recent_spike")
    warming = vol_trend in ("accelerating_warming", "gradual_warming")

    # Short vol favorable: vol elevated/crisis, stressed, NOT rapidly cooling
    if regime_level in ("elevated", "crisis") and stress_label in ("elevated", "extreme") and not cooling:
        # v.3.1.1L [L.8]: Even short_vol_favorable degrades with unreliable model
        if is_model_unreliable:
            return "cautious"
        return "short_vol_favorable"

    # Long vol favorable: vol low + not warming
    if regime_level == "low" and not warming:
        if is_model_unreliable:
            return "cautious"
        return "long_vol_favorable"

    # Cautious: mixed signals (e.g., elevated but cooling, or normal but stressed)
    if regime_level in ("elevated", "crisis") and cooling:
        return "cautious"
    if regime_level == "normal" and stress_label in ("elevated", "extreme"):
        return "cautious"
    if downside_asym in ("present", "mild") and regime_level in ("elevated", "crisis"):
        return "cautious"

    # v.3.1.1L [L.8]: Unreliable model → "cautious" (not "neutral")
    # Old: unreliable model got "neutral" — misleading confidence in forecasts.
    if is_model_unreliable:
        return "cautious"

    # Neutral: no clear edge
    if regime_level == "normal":
        return "neutral"

    # Low but not complacent — neutral
    if regime_level == "low":
        return "neutral"

    return "neutral"


def _detect_label_conflicts(
    labels: dict[str, Any],
    confidence_level: str = "high",  # v.3.1.1L [L.9]
    n_critical_warnings: int = 0,  # v.3.1.1L [L.9]
    overall_market_state: str = "",  # v.3.1.1L [L.9]
) -> list[str]:
    """v3.0.1D [Cluster D, Error 1.9] + v.3.1.1L [L.9]: Detect semantically
    contradictory label combinations.

    v.3.1.1L [L.9]: Added DQ vs label contradiction checks:
    - confidence_level="high" with critical DQ warnings → conflict
    - overall_market_state="calm" with strong downside asymmetry → conflict

    Returns a list of conflict descriptions (empty if no conflicts).
    LLM consumers need to know when labels are contradictory so they
    don't make decisions based on inconsistent signals.
    """
    conflicts: list[str] = []

    vol_regime = labels.get("vol_regime", "")
    stress = labels.get("front_specific_stress", "")
    vol_trend = labels.get("vol_trend", "")
    downside_asym = labels.get("downside_asymmetry", "absent")

    # Conflict 1: crisis + extreme stress (high vol regime with extreme front stress)
    if vol_regime.startswith("crisis") and stress in ("extreme", "extreme_compressed"):
        conflicts.append(f"vol_regime=crisis + front_stress={stress}: crisis regime with extreme front stress — potential regime acceleration")

    # Conflict 2: low + extreme stress (low vol regime but extreme front stress)
    if vol_regime.startswith("low") and stress in ("extreme", "extreme_compressed"):
        conflicts.append(f"vol_regime=low + front_stress={stress}: low vol regime but extreme front stress")

    # Conflict 3: crisis + stable/complacent trend (crisis should show volatility dynamics)
    if vol_regime.startswith("crisis") and vol_trend == "stable":
        conflicts.append("vol_regime=crisis + vol_trend=stable: crisis regime with stable trend — likely transition point")

    # v.3.1.1L [L.9]: Conflict 6: high confidence + critical DQ warnings.
    # Old: confidence_level="high" with INSUFFICIENT_DATA + LOW_R_SQUARED
    # was not detected as a contradiction.
    if confidence_level == "high" and n_critical_warnings > 0:
        conflicts.append(
            f"confidence_level=high + {n_critical_warnings} critical DQ warning(s): "
            "high confidence contradicts critical data quality issues"
        )

    # v.3.1.1L [L.9]: Conflict 7: calm market state + strong downside asymmetry.
    # Old: overall_market_state="calm" with downside_asymmetry="present"
    # was not detected as a contradiction.
    if overall_market_state == "calm" and downside_asym == "present":
        conflicts.append(
            "overall_market_state=calm + downside_asymmetry=present: "
            "calm state contradicts strong downside asymmetry signal"
        )

    return conflicts
