"""Gap statistics: overnight gap analysis with sigma-binning, clustering, and directional bias. v.3.2"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from si_vol.config import PipelineConfig, get_logger
from si_vol.helpers import r_vol, r_pct, null_val

__all__ = ["gap_statistics"]

log = get_logger(__name__)


def gap_statistics(df: pd.DataFrame, window: int, cfg: PipelineConfig) -> dict[str, Any]:
    """Overnight gap analysis with sigma-distribution + percentile rank + clustering + directional bias."""
    if len(df) < window + 1:
        return null_val(f"insufficient_data_need_{window+1}_bars")

    lr = np.log(df["close"] / df["close"].shift(1))
    gaps_abs = np.abs(np.log(df["open"] / df["close"].shift(1)))
    gaps_signed = np.log(df["open"] / df["close"].shift(1))
    rolling_std = lr.rolling(window).std(ddof=1)

    valid_mask = gaps_abs.notna() & rolling_std.notna() & (rolling_std > 0)
    valid_gaps = gaps_abs[valid_mask]
    valid_gaps_signed = gaps_signed[valid_mask]
    std_vals   = rolling_std[valid_mask]

    if len(valid_gaps) == 0:
        return null_val("no_valid_gap_data")

    normalized = valid_gaps / std_vals
    sigma_bins   = cfg.gap_sigma_bins
    sigma_labels = cfg.gap_sigma_labels

    distribution: dict[str, Any] = {}
    for i, (lo, hi) in enumerate(zip(sigma_bins[:-1], sigma_bins[1:])):
        mask  = (normalized >= lo) & (normalized < hi)
        count = int(mask.sum())
        item: dict[str, Any] = {"count": count, "frequency_pct": r_pct(count / len(normalized) * 100)}
        if count > 0:
            bg = valid_gaps[mask]
            item.update({
                "amplitude_avg": r_vol(float(bg.mean())),
                "amplitude_max": r_vol(float(bg.max())),
                "amplitude_p90": r_vol(float(np.percentile(bg, 90))),
            })
        distribution[sigma_labels[i]] = item

    sig_mask = normalized >= 1.0
    n_sig    = int(sig_mask.sum())

    base = {
        "gap_sigma_distribution": distribution,
        "rolling_std_mean": r_vol(float(std_vals.mean())),
        "available": True
    }

    # NOTE [CO46 §03]: up_gap_frequency_pct / down_gap_frequency_pct use len(valid_gaps) as
    # denominator (not n_sig). This intentionally measures "fraction of all days with
    # significant directional gap", not "fraction of significant gaps in a direction".
    # The directional_bias label uses the up/down RATIO and is mathematically unaffected.
    up_gaps = (valid_gaps_signed[sig_mask] > 0).sum() if n_sig > 0 else 0
    down_gaps = (valid_gaps_signed[sig_mask] < 0).sum() if n_sig > 0 else 0

    up_gap_freq = r_pct(up_gaps / len(valid_gaps) * 100) if len(valid_gaps) > 0 else 0.0
    down_gap_freq = r_pct(down_gaps / len(valid_gaps) * 100) if len(valid_gaps) > 0 else 0.0

    # Share among significant gaps only (unambiguous directional split).
    up_gap_share_of_significant_pct   = r_pct(up_gaps   / n_sig * 100) if n_sig > 0 else 0.0
    down_gap_share_of_significant_pct = r_pct(down_gaps / n_sig * 100) if n_sig > 0 else 0.0

    directional_bias = (
        "strong_upside_bias" if up_gaps > 0 and up_gaps / max(down_gaps, 1) >= 2.0 else
        "strong_downside_bias" if down_gaps > 0 and down_gaps / max(up_gaps, 1) >= 2.0 else
        "moderate_upside_bias" if up_gaps > down_gaps and up_gaps / max(down_gaps, 1) >= 1.5 else
        "moderate_downside_bias" if down_gaps > up_gaps and down_gaps / max(up_gaps, 1) >= 1.5 else
        "symmetric"
    )

    gap_binary = (normalized >= 1.0).astype(int)
    if len(gap_binary) >= 2:
        gap_series = pd.Series(gap_binary)
        if gap_series.std(ddof=1) > 0:
            gap_autocorr = float(gap_series.autocorr(lag=1))
            gap_autocorr = gap_autocorr if not np.isnan(gap_autocorr) else 0.0
        else:
            gap_autocorr = 0.0
    else:
        gap_autocorr = 0.0

    clustering_interpretation = (
        "high_clustering" if gap_autocorr >= 0.3 else
        "moderate_clustering" if gap_autocorr >= 0.15 else
        "low_clustering" if gap_autocorr >= 0.0 else
        "negative_clustering"
    )

    enhanced_metrics = {
        "gap_clustering": {
            "autocorr_lag1": round(gap_autocorr, 3),
            "interpretation": clustering_interpretation,
            "llm_hint": (
                "Gaps cluster in series: after gap, expect another gap " if gap_autocorr >= 0.3 else
                "Moderate gap clustering: weak serial correlation " if gap_autocorr >= 0.15 else
                "Gaps are independent: no serial pattern "
            )
        },
        "directional_bias": {
            "up_gap_frequency_pct": up_gap_freq,
            "down_gap_frequency_pct": down_gap_freq,
            "up_gap_count": int(up_gaps),
            "down_gap_count": int(down_gaps),
            "up_gap_share_of_significant_pct": up_gap_share_of_significant_pct,
            "down_gap_share_of_significant_pct": down_gap_share_of_significant_pct,
            "bias_label": directional_bias,
            "llm_hint": (
                f"Strong upside gap bias: up={up_gap_share_of_significant_pct}% of significant gaps. Prefer put-side strategies "
                if "upside" in directional_bias and "strong" in directional_bias else
                f"Strong downside gap bias: down={down_gap_share_of_significant_pct}% of significant gaps. Prefer call-side strategies "
                if "downside" in directional_bias and "strong" in directional_bias else
                f"Symmetric gaps: up={up_gap_share_of_significant_pct}%, down={down_gap_share_of_significant_pct}% of significant gaps. No directional preference "
            )
        }
    }

    if n_sig == 0:
        return {
            "frequency_pct": 0.0,
            "amplitude_avg": 0.0,
            "amplitude_max": 0.0,
            "gap_quantiles": {f"p{q}": 0.0 for q in (10, 25, 50, 75, 90, 95)},
            "n_gaps": 0,
            **base,
            **enhanced_metrics
        }

    qualifying = valid_gaps[sig_mask]
    quantiles = {f"p{q}": r_vol(float(np.percentile(qualifying, q))) for q in (10, 25, 50, 75, 90, 95)}

    return {
        "frequency_pct": r_pct(n_sig / len(valid_gaps) * 100),
        "amplitude_avg": r_vol(float(qualifying.mean())),
        "amplitude_max": r_vol(float(qualifying.max())),
        "gap_quantiles": quantiles,
        "n_gaps": n_sig,
        **base,
        **enhanced_metrics
    }
