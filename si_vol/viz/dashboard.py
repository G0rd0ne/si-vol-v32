"""6-panel analytics dashboard (Vol Term Structure, Gap Quantiles, placeholders). v.3.2"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from si_vol.config import PipelineConfig, get_logger
from si_vol.helpers import vscalar

__all__ = ["plot_analytics_dashboard"]

log = get_logger(__name__)


def plot_analytics_dashboard(
    output: dict[str, Any],
    vol_data: dict[str, Any],
    roc: dict[str, Any],
    cfg: PipelineConfig,
    schema_version: str,
) -> None:
    """Renders 6-panel dashboard PNG to cfg.chart_dir.

    Panels 1-2 implemented; panels 3-6 are placeholders for Phase 2 expansion.
    """
    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]
    ax1, ax2, ax3, ax4, ax5, ax6 = axes
    wins = [5, 20, 60, 250]

    # Panel 1: Vol Term Structure (F1 vs F2)
    f1v = [vscalar(vol_data.get("F1", {}), f"YZ_{w}d") or 0 for w in wins]
    f2v = [vscalar(vol_data.get("F2", {}), f"YZ_{w}d") or 0 for w in wins]
    ax1.bar([w - 0.2 for w in wins], f1v, 1.5, color="#1f77b4", label="F1")
    ax1.bar([w + 0.2 for w in wins], f2v, 1.5, color="#ff7f0e", label="F2")
    ax1.set_xticks(wins)
    ax1.set_xticklabels([f"{w}d" for w in wins])
    ax1.set_ylabel("Ann. Volatility")
    ax1.set_title("Vol Term Structure (F1 vs F2)")
    ax1.legend()
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

    # Panel 2: F1 20d Gap Quantiles
    f1_gap_20 = output.get("gap_analysis", {}).get("F1_current", {}).get("20d", {})
    gq = f1_gap_20.get("gap_quantiles", {}) if isinstance(f1_gap_20, dict) else {}
    if gq and all(v is not None for v in gq.values()):
        qs = [int(k[1:]) for k in gq.keys()]
        vals = list(gq.values())
        ax2.plot(qs, vals, marker="o", color="#d62728", lw=2)
        ax2.fill_between(qs, vals, alpha=0.2, color="#d62728")
        ax2.set_xticks([10, 25, 50, 75, 90, 95])
        ax2.set_title("F1 20d Gap Amplitude Quantiles")
        ax2.set_ylabel("Log-Amplitude")
    else:
        ax2.text(0.5, 0.5, "Insufficient gap data",
                 ha="center", va="center", transform=ax2.transAxes)

    # Panels 3-6: placeholders. TODO Phase 2 — Volume, Term Structure, Momentum, Stress
    ax3.text(0.5, 0.5, "Volume Ratio", ha="center", va="center", transform=ax3.transAxes)
    ax4.text(0.5, 0.5, "Term Structure Detail", ha="center", va="center", transform=ax4.transAxes)
    ax5.text(0.5, 0.5, "Momentum ROC", ha="center", va="center", transform=ax5.transAxes)
    ax6.text(0.5, 0.5, "Stress Components", ha="center", va="center", transform=ax6.transAxes)

    fig.suptitle(
        f"Si Volatility Analytics Dashboard v{schema_version}",
        fontsize=14, fontweight="bold",
    )
    cfg.makedirs()
    dash_path = cfg.chart_dir / f"analytics_dashboard_{schema_version}.png"
    fig.savefig(dash_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    log.info("Dashboard saved: %s", dash_path)
