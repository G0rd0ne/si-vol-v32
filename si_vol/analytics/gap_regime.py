"""Three-window cascade gap regime detection (5d/20d/60d). v.3.1.2"""
from __future__ import annotations
from typing import Any
from si_vol.config import ThresholdConfig, get_logger
from si_vol.helpers import null_val

__all__ = ["detect_emerging_gap_regime", "build_enhanced_analysis"]

log = get_logger(__name__)


def build_enhanced_analysis(gap_regime_result: dict[str, Any]) -> dict[str, str]:
    """Assembles enhanced_analysis text block from detect_emerging_gap_regime metrics.

    Derives three text interpretations from the metrics sub-dict already present
    in the gap_regime_result dict — no recomputation, only formatting.

    Args:
        gap_regime_result: dict returned by detect_emerging_gap_regime(...).
                          Must contain "metrics" sub-dict (always present in output).

    Returns:
        dict with three keys: clustering, amplitude, directional_bias.
        Each value is a human-readable string.
    """
    metrics = gap_regime_result.get("metrics", {}) if isinstance(gap_regime_result, dict) else {}

    # Clustering interpretation from autocorr_lag1
    autocorr = metrics.get("gap_clustering_autocorr")
    if autocorr is not None and autocorr >= 0.3:
        clustering = "High clustering: gaps tend to occur in series."
    elif autocorr is not None and autocorr >= 0.15:
        clustering = "Moderate gap clustering: weak serial correlation."
    else:
        clustering = "Low clustering: gaps are independent events."

    # Amplitude interpretation from amplitude_ratio_5d_60d
    amp_ratio = metrics.get("amplitude_ratio_5d_60d")
    if amp_ratio is not None and amp_ratio >= 1.3:
        amplitude = f"Gap amplitude increased {amp_ratio:.1f}x vs 60d baseline: larger gaps = higher execution risk."
    elif amp_ratio is not None and amp_ratio <= 0.7:
        amplitude = f"Gap amplitude decreased {amp_ratio:.1f}x vs 60d baseline: smaller gaps = lower immediate risk."
    else:
        amplitude = "Gap amplitude stable vs 60d baseline."

    # Directional bias interpretation from bias_label
    bias = metrics.get("directional_bias_label", "unknown")
    if "upside" in bias and "strong" in bias:
        directional_bias = "Strong upside gap bias: prefer put calendars/spreads. Avoid short calls."
    elif "downside" in bias and "strong" in bias:
        directional_bias = "Strong downside gap bias: prefer call calendars/spreads. Avoid short puts."
    elif "upside" in bias:
        directional_bias = "Moderate upside gap bias: slight preference for put-side strategies."
    elif "downside" in bias:
        directional_bias = "Moderate downside gap bias: slight preference for call-side strategies."
    else:
        directional_bias = "Symmetric gaps: no directional preference."

    return {
        "clustering": clustering,
        "amplitude": amplitude,
        "directional_bias": directional_bias,
    }


def _analyze_regime_transition(gap_data: dict) -> dict[str, Any]:
    """Analyzes gradient regime transition between short-term and long-term gap behavior.

    Compares 5d vs 60d windows across frequency, amplitude, and directional bias
    to detect meaningful shifts in gap regime. The 20d window is used as optional
    confirmation. All inputs are accessed defensively to avoid NoneType errors.

    Args:
        gap_data: dict containing "F1_current" sub-dict with 5d/20d/60d window data.

    Returns:
        dict with transition detection result, strength score, gap character,
        from/to/intermediate window snapshots, and strategic implications.
        All values are JSON-serializable native Python types.
    """
    f1 = gap_data.get("F1_current", {})

    # Defensive extraction
    d5 = f1.get("5d") or {}
    d20 = f1.get("20d") or {}
    d60 = f1.get("60d") or {}

    freq_5d = float(d5.get("frequency_pct", 0.0))
    freq_20d = float(d20.get("frequency_pct", 0.0))
    freq_60d = float(d60.get("frequency_pct", 0.0))

    amp_5d = float(d5.get("amplitude_avg", 0.0))
    amp_60d = float(d60.get("amplitude_avg", 0.0))

    bias_5d = (d5.get("directional_bias") or {}).get("bias_label", "symmetric")
    bias_20d = (d20.get("directional_bias") or {}).get("bias_label", "symmetric")
    bias_60d = (d60.get("directional_bias") or {}).get("bias_label", "symmetric")

    # Core logic
    freq_ratio = freq_5d / max(freq_60d, 0.1)
    bias_shift = (bias_60d != "symmetric") and (bias_5d == "symmetric")
    freq_escalation = freq_ratio > 1.5
    amp_ratio = amp_5d / max(amp_60d, 0.001) if amp_60d > 0 else 0.0
    amp_change = abs(amp_ratio - 1.0) > 0.2 if amp_60d > 0 else False

    transition_detected = bias_shift and freq_escalation
    strength = min(
        (freq_ratio / 2.0) * 0.5
        + (0.3 if bias_shift else 0.0)
        + (0.2 if amp_change else 0.0),
        1.0,
    )

    # Gap characterization
    if amp_5d == 0.0 and amp_60d == 0.0:
        gap_char = "no_gaps"
    elif transition_detected:
        if amp_ratio < 0.8:
            gap_char = "frequent_small"
        elif amp_ratio > 1.2:
            gap_char = "frequent_large"
        else:
            gap_char = "frequent_similar"
    else:
        gap_char = "stable"

    # 20d confirmation (optional, for higher confidence)
    transition_confirmed = transition_detected and (
        bias_20d == bias_5d or freq_20d > freq_60d * 1.2
    )

    implications = {
        "short_gamma_risk": (
            "elevated" if gap_char in ["frequent_large", "frequent_similar"] else "moderate"
        ),
        "strike_adjustment": (
            "widen_put" if bias_60d == "strong_downside_bias" else "symmetric"
        ),
        "theta_decay_assumption": (
            "favorable" if gap_char == "frequent_small" else "neutral"
        ),
        "transition_confirmed_20d": transition_confirmed,
    }

    return {
        "detected": transition_detected,
        "strength": float(round(strength, 2)),
        "gap_character": gap_char,
        "from": {"period": "60d", "bias": bias_60d, "freq": freq_60d, "amplitude": amp_60d},
        "to": {"period": "5d", "bias": bias_5d, "freq": freq_5d, "amplitude": amp_5d},
        "intermediate": {"period": "20d", "bias": bias_20d, "freq": freq_20d},
        "strategic_implications": implications,
    }


def detect_emerging_gap_regime(gap_analysis: dict, thr: ThresholdConfig) -> dict[str, Any]:
    """Detects emerging gap regime via 5d/20d/60d cascade gradient."""
    f1_gap = gap_analysis.get("F1_current", {})
    g5 = f1_gap.get("5d", {}) if isinstance(f1_gap, dict) else {}
    g20 = f1_gap.get("20d", {}) if isinstance(f1_gap, dict) else {}
    g60 = f1_gap.get("60d", {}) if isinstance(f1_gap, dict) else {}

    freq_5 = g5.get("frequency_pct") if isinstance(g5, dict) else None
    freq_20 = g20.get("frequency_pct") if isinstance(g20, dict) else None
    freq_60 = g60.get("frequency_pct") if isinstance(g60, dict) else None

    # v.3.1.2 [L.11]: Initialize F2 gap analysis; populated later if data available.
    f2_gap_analysis: dict[str, Any] = {}

    if freq_5 is None or freq_20 is None or freq_60 is None:
        result = {
            "emerging": False, "regime_type": "none", "confidence": "low",
            "severity": None, "persistence_estimate": "N/A", "metrics": {},
            "reason": "insufficient_data",
            "llm_hint": "Cannot assess gap regime: missing frequency data.",
            "F2_gap_analysis": f2_gap_analysis,
        }
        result["regime_transition"] = _analyze_regime_transition(gap_analysis)
        return result

    cond_high_freq = freq_5 >= 10.0
    cond_calm_background = freq_60 < 6.0
    if freq_60 > 0:
        acceleration_vs_60d = freq_5 / freq_60
        cond_acceleration = acceleration_vs_60d >= 2.0
    else:
        acceleration_vs_60d = 999.0
        cond_acceleration = freq_5 >= 10.0

    ratio_5d_to_20d = freq_5 / freq_20 if freq_20 > 0 else 999.0
    ratio_20d_to_60d = freq_20 / freq_60 if freq_60 > 0 else 999.0

    regime_type = "none"
    confidence = "low"
    persistence_weeks = "N/A"

    if ratio_5d_to_20d < 1.2 and ratio_20d_to_60d >= 2.0:
        regime_type, confidence, persistence_weeks = "established", "high", "2-4 weeks"
    elif ratio_5d_to_20d >= 1.4 and ratio_20d_to_60d >= 1.5:
        regime_type, confidence, persistence_weeks = "recent_spike", "medium", "1-2 weeks"
    elif 1.2 <= ratio_5d_to_20d < 1.4 and 1.5 <= ratio_20d_to_60d < 2.0:
        regime_type, confidence, persistence_weeks = "gradual_buildup", "low-medium", "uncertain, monitor next 5-10 days"
    else:
        regime_type, confidence, persistence_weeks = "ambiguous", "low", "N/A"

    percentile_rank_5d = min(100.0, (freq_5 / freq_60) * 50.0) if freq_60 > 0 else (100.0 if freq_5 > 0 else 50.0)
    amp_5d = g5.get("amplitude_avg") if isinstance(g5, dict) else None
    amp_60d = g60.get("amplitude_avg") if isinstance(g60, dict) else None
    amplitude_ratio_5d_60d = (amp_5d / amp_60d) if (amp_5d is not None and amp_60d is not None and amp_60d > 0) else None

    clustering_5d = g5.get("gap_clustering", {}) if isinstance(g5, dict) else {}
    autocorr_5d = clustering_5d.get("autocorr_lag1") if isinstance(clustering_5d, dict) else None
    clustering_label = clustering_5d.get("interpretation") if isinstance(clustering_5d, dict) else "unknown"

    directional_5d = g5.get("directional_bias", {}) if isinstance(g5, dict) else {}
    bias_label = directional_5d.get("bias_label") if isinstance(directional_5d, dict) else "unknown"
    up_gap_freq = directional_5d.get("up_gap_frequency_pct") if isinstance(directional_5d, dict) else None
    down_gap_freq = directional_5d.get("down_gap_frequency_pct") if isinstance(directional_5d, dict) else None

    emerging = cond_high_freq and cond_calm_background and cond_acceleration

    # v.3.1.1L [L.5]: Compute regime_transition BEFORE the not-emerging early return
    # so we can check for contradiction. Old: transition computed after early return
    # → emerging=False but regime_transition.detected=True in same JSON block.
    # If transition is detected, emerging MUST be True — otherwise the JSON contains
    # a direct contradiction (emerging=False, transition.detected=True).
    regime_transition = _analyze_regime_transition(gap_analysis)

    # v.3.1.2 [L.11]: F2 gap data analysis — was completely ignored before.
    # F2 is the next liquid contract; its gap regime often leads F1 by 1-3 sessions.
    f2_gap = gap_analysis.get("F2_next", {})
    if isinstance(f2_gap, dict) and f2_gap:
        f2_g5 = f2_gap.get("5d", {}) if isinstance(f2_gap.get("5d"), dict) else {}
        f2_g20 = f2_gap.get("20d", {}) if isinstance(f2_gap.get("20d"), dict) else {}
        f2_g60 = f2_gap.get("60d", {}) if isinstance(f2_gap.get("60d"), dict) else {}

        f2_freq_5 = f2_g5.get("frequency_pct")
        f2_freq_20 = f2_g20.get("frequency_pct")
        f2_freq_60 = f2_g60.get("frequency_pct")

        f2_clustering_5d = f2_g5.get("gap_clustering", {}) if isinstance(f2_g5, dict) else {}
        f2_autocorr_5d = f2_clustering_5d.get("autocorr_lag1") if isinstance(f2_clustering_5d, dict) else None
        f2_clustering_label = f2_clustering_5d.get("interpretation") if isinstance(f2_clustering_5d, dict) else "unknown"

        f2_directional_5d = f2_g5.get("directional_bias", {}) if isinstance(f2_g5, dict) else {}
        f2_bias_label = f2_directional_5d.get("bias_label") if isinstance(f2_directional_5d, dict) else "unknown"
        f2_up_gap_freq = f2_directional_5d.get("up_gap_frequency_pct") if isinstance(f2_directional_5d, dict) else None
        f2_down_gap_freq = f2_directional_5d.get("down_gap_frequency_pct") if isinstance(f2_directional_5d, dict) else None

        f2_gap_analysis = {
            "frequency_pct_5d": f2_freq_5,
            "frequency_pct_20d": f2_freq_20,
            "frequency_pct_60d": f2_freq_60,
            "clustering_autocorr_5d": f2_autocorr_5d,
            "clustering_label_5d": f2_clustering_label,
            "directional_bias_label_5d": f2_bias_label,
            "up_gap_freq_5d": f2_up_gap_freq,
            "down_gap_freq_5d": f2_down_gap_freq,
        }

        # v.3.1.2 [L.11]: Cross-contract divergence detection.
        # When F2 shows stronger gap signal than F1, it's a leading indicator.
        f2_leading_signal = False
        if f2_freq_5 is not None and freq_5 is not None and f2_freq_5 > freq_5 * 1.5:
            f2_leading_signal = True
        if f2_autocorr_5d is not None and autocorr_5d is not None and f2_autocorr_5d > autocorr_5d + 0.15:
            f2_leading_signal = True

        f2_gap_analysis["F2_leading_signal"] = f2_leading_signal
        if f2_leading_signal:
            f2_gap_analysis["cross_contract_divergence"] = (
                f"F2 gap frequency ({f2_freq_5}%) > F1 ({freq_5}%) — "
                "F2 leading signal: regime transition may propagate to F1"
            )

    # Old (v3.1): emerging was determined solely by the 3 conditions above.
    # If transition detected but conditions not met, override emerging=True.
    # This prevents the "emerging=false + transition.detected=true" contradiction.
    if not emerging and regime_transition.get("detected", False):
        emerging = True
        # v.3.1.1L: Set regime_type based on transition character, not "none"
        gap_char = regime_transition.get("gap_character", "stable")
        if gap_char in ("frequent_large", "frequent_similar"):
            regime_type = "recent_spike"  # transition-driven detection
            confidence = "low"
            persistence_weeks = "uncertain, transition-detected"
        elif gap_char == "frequent_small":
            regime_type = "gradual_buildup"
            confidence = "low"
            persistence_weeks = "uncertain, transition-detected"
        else:
            regime_type = "ambiguous"
            confidence = "low"
            persistence_weeks = "N/A"

    # v.3.1.2 [L.5]: frequency_pct fields now window-qualified
    # Old: "gap_5d": freq_5 — consumer couldn't tell this is frequency_pct
    base_metrics = {
        "frequency_pct_5d": freq_5,    # v.3.1.2 [L.5]: was "gap_5d"
        "frequency_pct_20d": freq_20,  # v.3.1.2 [L.5]: was "gap_20d"
        "frequency_pct_60d": freq_60,  # v.3.1.2 [L.5]: was "gap_60d"
        "gap_5d": freq_5,              # v.3.1.2 [L.5]: backward compat
        "gap_20d": freq_20,            # v.3.1.2 [L.5]: backward compat
        "gap_60d": freq_60,            # v.3.1.2 [L.5]: backward compat
        "ratio_5d_to_20d": round(ratio_5d_to_20d, 2), "ratio_20d_to_60d": round(ratio_20d_to_60d, 2),
        "acceleration_vs_60d": round(acceleration_vs_60d, 2), "percentile_rank_5d_vs_60d": round(percentile_rank_5d, 1),
        "amplitude_avg_5d": amp_5d, "amplitude_avg_60d": amp_60d,
        "amplitude_ratio_5d_60d": round(amplitude_ratio_5d_60d, 2) if amplitude_ratio_5d_60d else None,
        "gap_clustering_autocorr": autocorr_5d, "gap_clustering_label": clustering_label,
        "directional_bias_label": bias_label, "up_gap_freq_5d": up_gap_freq, "down_gap_freq_5d": down_gap_freq
    }

    if not emerging:
        result = {
            "emerging": False, "regime_type": "none", "confidence": "low", "severity": None,
            "persistence_estimate": "N/A", "metrics": base_metrics, "reason": "conditions_not_met",
            "llm_hint": f"No emerging gap regime: 5d={freq_5}%, 20d={freq_20}%, 60d={freq_60}%"
        }
        # v.3.1.1L [L.5]: Already computed regime_transition above.
        # Old: result["regime_transition"] = _analyze_regime_transition(gap_analysis)
        # When emerging=False, regime_transition.detected should also be False
        # to avoid contradiction. Override: if transition was detected, we already
        # set emerging=True above, so this path only executes when transition NOT detected.
        result["regime_transition"] = regime_transition
        result["F2_gap_analysis"] = f2_gap_analysis
        return result

    if regime_type == "established":
        severity = "high" if freq_5 >= 12.0 else "moderate"
    elif regime_type == "recent_spike":
        severity = "moderate" if freq_5 >= 12.0 else "low-moderate"
    elif regime_type == "gradual_buildup":
        severity = "low-moderate" if freq_5 >= 12.0 else "low"
    else:
        severity = "low"

    interpretation_map = {
        "established": f"Устойчивый gap-режим (5d≈20d>>60d): частота ~{freq_5:.1f}% последние 2-4 недели.",
        "recent_spike": f"Недавний всплеск (5d>>20d>60d): краткосрочная частота {freq_5:.1f}%. Режим свежий.",
        "gradual_buildup": f"Постепенное нарастание (5d>20d>60d): плавный градиент {freq_5:.1f}%→{freq_20:.1f}%→{freq_60:.1f}%.",
        "ambiguous": f"Неоднозначный паттерн: 5d={freq_5:.1f}%, 20d={freq_20:.1f}%, 60d={freq_60:.1f}%."
    }

    result = {
        "emerging": True, "regime_type": regime_type, "confidence": confidence, "severity": severity,
        "persistence_estimate": persistence_weeks, "metrics": base_metrics,
        "reason": f"gap_5d={freq_5}% vs gap_20d={freq_20}% vs gap_60d={freq_60}% (accel={acceleration_vs_60d:.1f}x)",
        "interpretation": interpretation_map.get(regime_type, ""),
        "affected_strategies": ["Iron Condor", "Short Straddle", "BWB"],
        "recommendation": "Reduce wing width or avoid short vega" if severity in ("high", "moderate") else "Monitor position sizing",
        "llm_hint": f"Emerging gap regime: type='{regime_type}', conf={confidence}, sev={severity}. Pctl={percentile_rank_5d:.0f}th."
    }
    # v.3.1.1L [L.5]: Already computed regime_transition above.
    # Old: result["regime_transition"] = _analyze_regime_transition(gap_analysis)
    result["regime_transition"] = regime_transition
    result["F2_gap_analysis"] = f2_gap_analysis
    return result
