"""Classification helpers for skew, kurtosis, semivariance asymmetry, and basis vol.

v.3.1.1L [L.10, L.13]: Added semivar_extreme threshold (ratio >= 3.0 → extreme_downside_bias)
and small sample reliability flag (n_down+n_up < semivar_low_sample_n → degraded label).
v.3.2"""
from __future__ import annotations
from typing import Any, Optional
from si_vol.config import ThresholdConfig, get_logger
from si_vol.helpers import r_ratio, null_val

__all__ = [
    "classify_skew", "classify_kurtosis",
    "classify_semivar_asymmetry", "classify_basis_vol"
]

log = get_logger(__name__)

def classify_skew(v: Optional[float], thr: ThresholdConfig) -> str:
    if v is None: return "unknown"
    if v < thr.skew_left: return "left"
    if v > thr.skew_right: return "right"
    return "symmetric"

def classify_kurtosis(v: Optional[float], thr: ThresholdConfig) -> str:
    if v is None: return "unknown"
    if v < thr.kurtosis_platykurtic: return "platykurtic"
    if v > thr.kurtosis_leptokurtic: return "leptokurtic"
    return "normal"

def classify_semivar_asymmetry(
    semivar_down: Optional[float], semivar_up: Optional[float],
    nd: Any, nu: Any, thr: ThresholdConfig,
) -> dict[str, Any]:
    """Classifies semivariance asymmetry. CO46 fix: semivar_up=0 -> extreme_downside.

    v.3.1.1L [L.10]: Added semivar_extreme threshold (default 3.0).
    Ratios >= semivar_extreme (e.g. 5:1 downside) now get "extreme_downside_bias"
    instead of "strong_downside_bias". This distinguishes a 2:1 bias from a 5:1 bias,
    which has qualitatively different implications for put-skew strategies.

    v.3.1.1L [L.13]: Small sample reliability flag.
    When n_down + n_up < semivar_low_sample_n (default 8), the label is degraded:
    "strong_downside_bias" → "possible_downside_bias", "moderate" → "possible",
    "extreme" → "possible_extreme". This prevents statistically invalid claims
    from 2-5 observation samples (e.g. n_down=2, n_up=3 → ratio=1.97, but
    the 95% CI on the ratio spans from ~0.3 to ~8.0 with n=5).
    """
    if semivar_down is None:
        return null_val("semivar_down_unavailable")
    if isinstance(semivar_up, float) and semivar_up == 0.0 and semivar_down > 0.0:
        return {
            "label": "extreme_downside", "down_up_ratio": None,
            "reason": "semivar_up_zero_strongest_realized_bias",
            "semivar_n_down": nd if not isinstance(nd, dict) else None,
            "semivar_n_up": nu if not isinstance(nu, dict) else None,
            # v.3.1.1L [L.13]: reliability flag
            "reliability": _semivar_sample_reliability(nd, nu, thr),
            "available": True
        }
    if semivar_up is None or (isinstance(semivar_up, float) and semivar_up <= 0.0):
        return null_val("semivar_up_zero_or_unavailable")

    ratio = semivar_down / semivar_up

    # v.3.1.1L [L.13]: Determine sample reliability before label assignment
    sample_reliability = _semivar_sample_reliability(nd, nu, thr)
    is_low_sample = sample_reliability == "low_sample"

    # v.3.1.1L [L.10]: Four-tier classification with semivar_extreme.
    # Old: ratio >= semivar_moderate (1.7) → "strong_downside_bias" — no distinction
    #      between ratio=1.97 and ratio=4.86.
    # New: ratio >= semivar_extreme (3.0) → "extreme_downside_bias"
    #      ratio >= semivar_moderate (1.7) → "strong_downside_bias"
    # Old (v3.1):
    #   if ratio >= thr.semivar_moderate: label = "strong_downside_bias"
    #   elif ratio >= thr.semivar_mild: label = "moderate_downside_bias"
    #   elif ratio >= thr.semivar_absent: label = "mild_downside_bias"
    #   else: label = "symmetric"
    if ratio >= thr.semivar_extreme:
        label = "extreme_downside_bias"
    elif ratio >= thr.semivar_moderate:
        label = "strong_downside_bias"
    elif ratio >= thr.semivar_mild:
        label = "moderate_downside_bias"
    elif ratio >= thr.semivar_absent:
        label = "mild_downside_bias"
    else:
        label = "symmetric"

    # v.3.1.1L [L.13]: Degrade label when sample size is too small.
    # With n_down=2, n_up=3, a ratio of 1.97 is NOT statistically significant —
    # the confidence interval on the ratio is extremely wide.
    # Degrade: "strong_downside_bias" → "possible_downside_bias",
    #          "extreme_downside_bias" → "possible_extreme_downside_bias",
    #          "moderate_downside_bias" → "possible_moderate_downside_bias"
    # But keep "mild_downside_bias" and "symmetric" as-is (they are already mild).
    if is_low_sample and label in ("strong_downside_bias", "extreme_downside_bias",
                                    "moderate_downside_bias"):
        # Old: label kept as-is regardless of sample size
        label = f"possible_{label}"

    return {
        "label": label, "down_up_ratio": r_ratio(ratio),
        "semivar_n_down": nd if not isinstance(nd, dict) else None,
        "semivar_n_up": nu if not isinstance(nu, dict) else None,
        # v.3.1.1L [L.13]: reliability field
        "reliability": sample_reliability,
        "available": True
    }


def _semivar_sample_reliability(nd: Any, nu: Any, thr: ThresholdConfig) -> str:
    """v.3.1.1L [L.13]: Compute sample reliability for semivariance asymmetry.

    Returns:
        "adequate" if n_down + n_up >= semivar_low_sample_n (default 8)
        "low_sample" otherwise
    """
    try:
        n_down = int(nd) if isinstance(nd, (int, float)) else 0
        n_up = int(nu) if isinstance(nu, (int, float)) else 0
        total = n_down + n_up
        if total < thr.semivar_low_sample_n:
            return "low_sample"
        return "adequate"
    except (TypeError, ValueError):
        return "unknown"


def classify_basis_vol(v: Optional[float], thr: ThresholdConfig) -> str:
    if v is None: return "unknown"
    if v < thr.basis_vol_low: return "low"
    if v < thr.basis_vol_elevated: return "elevated"
    return "high"
