"""Precision rounding helpers and null-value markers. v.3.2"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

__all__ = [
    "r_vol", "r_ratio", "r_z", "r_pct", "r_kurt",
    "null_val", "is_null", "vscalar",
    "calendar_to_trading_days", "trading_to_calendar_days",
    "PipelineFileLogger", "TRACE",
]

# ── Custom TRACE level (below DEBUG=10) for ultra-detailed file logging ──
TRACE = 5
logging.addLevelName(TRACE, "TRACE")

def _finite(v: Any) -> bool:
    return isinstance(v, (int, float, np.floating)) and np.isfinite(float(v))

def _round(v: Any, d: int) -> Optional[float]:
    return round(float(v), d) if _finite(v) else None

def r_vol(v: Any) -> Optional[float]:   return _round(v, 6)
def r_ratio(v: Any) -> Optional[float]: return _round(v, 4)
def r_z(v: Any) -> Optional[float]:     return _round(v, 2)
def r_pct(v: Any) -> Optional[float]:   return _round(v, 1)
def r_kurt(v: Any) -> Optional[float]:  return _round(v, 3)

def null_val(reason: str) -> dict[str, Any]:
    """Standard null-marker. Downstream: check with is_null()."""
    return {"value": None, "available": False, "reason": reason}

def is_null(v: Any) -> bool:
    """True for None, null_val dicts, or dicts with available=False/error key.
    Explicitly treats 0.0 as NOT null (fixes CO46-BUG-4 truthiness)."""
    if v is None:
        return True
    if isinstance(v, dict):
        return not v.get("available", True) or "reason" in v or "error" in v
    return False

# v3.0.1C [Cluster C, Error 1.1]: Calendar ↔ Trading day conversion utilities.
# MOEX Si trades Mon-Fri. Approximation: 5 trading days per 7 calendar days.
# For precise conversion, a MOEX trading calendar would be needed,
# but the 5/7 ratio is the standard approximation used in literature.

def calendar_to_trading_days(calendar_days: int | float) -> int:
    """Convert calendar days to approximate trading days (MOEX: Mon-Fri).

    v3.0.1C [Cluster C, Error 1.1]: DTE and forecast horizons must be in
    trading-day units, not calendar-day units.

    Uses the standard 5/7 ratio: trading_days = floor(calendar_days * 5 / 7).
    Minimum return is 0 (never negative).

    Examples:
        calendar_to_trading_days(7)  → 5   (one full week)
        calendar_to_trading_days(23) → 16  (typical F1 DTE)
        calendar_to_trading_days(1)  → 0   (less than 1 trading day)
        calendar_to_trading_days(3)  → 2   (Fri→Mon: 3 cal = 1 trading, but 3*5/7=2.1→2)
    """
    if calendar_days <= 0:
        return 0
    return max(0, int(calendar_days * 5 / 7))


def trading_to_calendar_days(trading_days: int | float) -> float:
    """Convert trading days to approximate calendar days (inverse of 5/7).

    v3.0.1C [Cluster C, Error 1.1]: Used for horizon computation where
    the time delta is naturally in calendar days but we need to express
    it in trading-day units.

    calendar_days = trading_days * 7 / 5
    """
    if trading_days <= 0:
        return 0.0
    return trading_days * 7.0 / 5.0


def vscalar(d: dict[str, Any], key: str) -> Optional[float]:
    """Extract float scalar from dict — supports plain float and null_val."""
    v = d.get(key)
    if v is None:
        return None
    if isinstance(v, dict):
        inner = v.get("value")
        return float(inner) if _finite(inner) else None
    return float(v) if _finite(v) else None


# ══════════════════════════════════════════════════════════════════════════════
# PipelineFileLogger — structured step-by-step file logger for si_vol pipeline
# ══════════════════════════════════════════════════════════════════════════════

class PipelineFileLogger:
    """Structured file logger that traces every pipeline step with timing.

    Usage::
        plog = PipelineFileLogger(Path("si_vol_log_20260529_103045.log"), "3.2.0")
        plog.header(version="3.2.0", query_date="2026-05-29", config_summary="tdy=252")
        plog.step_start(1, "Contract Identification")
        plog.step_detail("F1: SiM6 DTE=15td")
        plog.step_result("14 contracts found")
        ...
        plog.pipeline_summary(output)
        plog.footer(duration_sec=16.2, json_path="si_vol_analytics_320_...json")
    """

    TOTAL_STEPS = 32

    def __init__(self, log_path: Path, schema_version: str = "3.2.0"):
        self.log_path = log_path
        self.schema_version = schema_version
        self._step_count = 0
        self._current_step_name = ""
        self._step_start_time: float = 0.0
        self._pipeline_start_time: float = 0.0
        self._warnings_seen: int = 0
        self._errors_seen: int = 0
        self._fh: Any = None  # file handle

    # ── Internal write helpers ──

    def _open(self) -> None:
        if self._fh is None:
            self._fh = open(self.log_path, "a", encoding="utf-8")

    def _write(self, text: str) -> None:
        self._open()
        self._fh.write(text + "\n")
        self._fh.flush()

    def _timestamp(self) -> str:
        return time.strftime("%H:%M:%S")

    def _ts_ms(self) -> str:
        return f"{time.strftime('%H:%M:%S')}.{int(time.time() * 1000) % 1000:03d}"

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    # ── Public API ──

    def header(self, version: str, query_date: str, config_summary: str = "") -> None:
        """Write the log file header."""
        self._pipeline_start_time = time.time()
        sep = "=" * 70
        self._write(f"{sep}")
        self._write(f"  Si Vol Pipeline v{version} — Execution Log")
        self._write(f"  Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        self._write(f"  Query date: {query_date}")
        if config_summary:
            self._write(f"  Config: {config_summary}")
        self._write(f"{sep}")

    def step_start(self, step_id: int, name: str, params: dict | None = None) -> None:
        """Mark the beginning of a pipeline step."""
        self._step_count = step_id
        self._current_step_name = name
        self._step_start_time = time.time()
        sep = "─" * 60
        self._write(f"")
        self._write(f"─── STEP {step_id}/{self.TOTAL_STEPS}: {name} {sep}")
        if params:
            for k, v in params.items():
                self._write(f"  [{self._ts_ms()}] → {k} = {v}")
        else:
            self._write(f"  [{self._ts_ms()}] → Starting {name}")

    def step_detail(self, message: str) -> None:
        """Log an intermediate detail within a step."""
        self._write(f"  [{self._ts_ms()}]   {message}")

    def step_result(self, summary: str, data: dict | None = None) -> None:
        """Mark the end of a pipeline step with a result summary."""
        elapsed = time.time() - self._step_start_time
        self._write(f"  [{self._ts_ms()}] ← {summary} ({elapsed:.3f}s)")
        if data:
            for k, v in data.items():
                v_str = str(v)
                if len(v_str) > 120:
                    v_str = v_str[:117] + "..."
                self._write(f"           {k}: {v_str}")

    def step_metric(self, key: str, value: Any) -> None:
        """Log a key metric within a step."""
        self._write(f"  [{self._ts_ms()}]   METRIC {key} = {value}")

    def step_warning(self, message: str) -> None:
        """Log a warning within a step."""
        self._warnings_seen += 1
        self._write(f"  [{self._ts_ms()}]   ⚠ {message}")

    def pipeline_summary(self, output: dict[str, Any]) -> None:
        """Write the PIPELINE SUMMARY section from the final output dict."""
        sep = "=" * 70
        self._write(f"")
        self._write(f"{sep}")
        self._write(f"  PIPELINE SUMMARY")
        self._write(f"{sep}")

        # ── Contracts ──
        contracts = output.get("contracts", {})
        f0 = contracts.get("F0_expired", {})
        f1 = contracts.get("F1_current", {})
        f2 = contracts.get("F2_next", {})
        self._write(f"  Contracts:")
        f0_tag = f"expired(frozen)" if f0.get("is_frozen") else f"expired"
        self._write(f"    F0: {f0.get('ticker','?')} [{f0_tag}]")
        self._write(f"    F1: {f1.get('ticker','?')} DTE={f1.get('days_to_expiry','?')}td")
        self._write(f"    F2: {f2.get('ticker','?')} DTE={f2.get('days_to_expiry','?')}td")

        # ── Volatility (F1) ──
        vol_f1 = output.get("volatility", {}).get("F1_current", {})
        self._write(f"  Volatility (F1):")
        for est in ("YZ", "CC"):
            vals = []
            for w in (5, 20, 60, 250):
                v = vol_f1.get(f"{est}_{w}d")
                if v is not None and not isinstance(v, dict):
                    vals.append(f"{w}d={float(v)*100:.2f}%")
                else:
                    vals.append(f"{w}d=N/A")
            self._write(f"    {est}: {', '.join(vals)}")

        # Semivar
        semivar = output.get("semivar_asymmetry", {})
        self._write(f"    Semivar: {semivar.get('label', 'N/A')} (ratio={semivar.get('ratio', 'N/A')})")

        # Skew
        dc = output.get("distribution_classification", {})
        self._write(f"    Skew: 5d={dc.get('F1_skew_5d','?')}, 20d={dc.get('F1_skew_20d','?')}")

        # ── Forecast ──
        rv = output.get("rv_forecast_session_aligned", {})
        for horizon_key, label in [("to_nearest_thu_1845", "nearest_thu"), ("to_next_thu_1845", "next_thu")]:
            h = rv.get(horizon_key, {})
            har = h.get("HAR_forecast", {})
            ewma = h.get("EWMA_forecast", {})
            har_rv = har.get("forecast_RV")
            ewma_rv = ewma.get("forecast_RV")
            selected = h.get("forecast_RV")
            reason = h.get("forecast_selection_reason", "N/A")
            consensus = h.get("forecast_consensus", "N/A")
            target = h.get("target_datetime", "N/A")

            har_rv_str = f"{float(har_rv)*100:.2f}%" if har_rv is not None else "N/A"
            ewma_rv_str = f"{float(ewma_rv)*100:.2f}%" if ewma_rv is not None else "N/A"
            sel_str = f"{float(selected)*100:.2f}%" if selected is not None else "N/A"

            self._write(f"  Forecast ({label} {target}):")
            self._write(f"    HAR_log: {har_rv_str}" + (f" [unreliable]" if not har.get("betas_plausible", True) else ""))
            self._write(f"    EWMA:    {ewma_rv_str}")
            self._write(f"    Selected: {sel_str} ({reason})")
            self._write(f"    Consensus: {consensus}")

        # ── HAR Model ──
        ha = output.get("har_analysis", {})
        k_mult = ha.get("k_multiplier", {})
        self._write(f"  HAR Model:")
        # R² from point forecasts
        for label_str in ("raw", "log"):
            ols = ha.get(f"ols_{label_str}", {})
            r2 = ols.get("r_squared")
            betas = ols.get("coefficients", {})
            bp = ols.get("betas_plausible")
            if r2 is not None:
                self._write(f"    {label_str}: R²={float(r2):.4f}, betas_plausible={bp}")
                if betas:
                    beta_str = ", ".join(f"β_{k.replace('RV_','')}={v:.3f}" for k, v in betas.items() if k != "intercept")
                    self._write(f"      {beta_str}")

        # QR-OLS divergence
        qr_ols = ha.get("qr_ols_divergence", {})
        if qr_ols:
            flagged = "FLAGGED" if qr_ols.get("flagged") else "ok"
            self._write(f"    QR-OLS divergence: {qr_ols.get('relative_divergence_pct', 'N/A')}% [{flagged}]")
            if qr_ols.get("reason"):
                self._write(f"      reason: {qr_ols['reason']}")

        # k_multiplier
        if k_mult:
            km_parts = [f"{k}={v:.4f}" for k, v in k_mult.items()]
            self._write(f"    k_multiplier: {', '.join(km_parts)}")

        # Jensen bias
        for horizon_key in ("to_nearest_thu_1845", "to_next_thu_1845"):
            h = rv.get(horizon_key, {})
            har = h.get("HAR_forecast", {})
            jb = har.get("jensen_bias_correction_pp")
            jf = har.get("jensen_bias_flagged")
            if jb is not None:
                self._write(f"    Jensen bias ({horizon_key.split('_')[1]}): {jb:.2f}pp" +
                            (f" [FLAGGED]" if jf else ""))

        # ── Data Quality ──
        dq = output.get("data_quality", {})
        warnings = dq.get("warnings", [])
        n_crit = sum(1 for w in warnings if w.get("severity") == "critical")
        n_warn = sum(1 for w in warnings if w.get("severity") == "warning")
        n_info = sum(1 for w in warnings if w.get("severity") == "info")
        self._write(f"  Data Quality:")
        self._write(f"    Warnings: {len(warnings)} ({n_crit} critical, {n_warn} warning, {n_info} info)")
        for w in warnings:
            self._write(f"      {w.get('code','?')}: {w.get('severity','?')}")

        # ── State Labels ──
        sl = output.get("state_labels", {})
        self._write(f"  State Labels:")
        for key in ("vol_regime", "overall_market_state", "strategy_hint", "confidence_level"):
            if key in sl:
                self._write(f"    {key}: {sl[key]}")
        for key in ("calendar_rv_direction_nearest", "calendar_rv_direction_next"):
            if key in sl:
                self._write(f"    {key}: {sl[key]}")

        # ── Anomalies ──
        self._write(f"  Anomalies:")
        # pct_rank_inversion
        inv = vol_f1.get("pct_rank_inversion", {})
        if inv:
            self._write(f"    pct_rank_inversion: {inv.get('pct_rank_inversion', 'N/A')}")

        # yz_cc_inversion
        yz_cc = vol_f1.get("yz_cc_inversion", {})
        if yz_cc:
            parts = []
            for hk, hv in yz_cc.items():
                if isinstance(hv, dict) and hv.get("same_horizon_inversion"):
                    parts.append(hk)
            if parts:
                self._write(f"    yz_cc_inversion: {', '.join(parts)}")
            else:
                self._write(f"    yz_cc_inversion: none")

        # ewma_yz20d_identity
        ey_id = rv.get("ewma_yz20d_identity", {})
        if ey_id:
            for hk, hv in ey_id.items():
                if isinstance(hv, dict) and hv.get("structural_identity"):
                    self._write(f"    ewma_yz20d_identity.{hk}: true (rel_diff={hv.get('relative_difference', 'N/A')})")

        # calendar_rv_fmb_next
        if sl.get("calendar_rv_fmb_next") is None:
            self._write(f"    calendar_rv_fmb_next: null")

    def footer(self, duration_sec: float, json_path: str) -> None:
        """Write the log file footer."""
        sep = "=" * 70
        self._write(f"")
        self._write(f"{sep}")
        self._write(f"  Duration: {duration_sec:.1f} seconds")
        self._write(f"  Steps completed: {self._step_count}/{self.TOTAL_STEPS}")
        self._write(f"  Warnings seen: {self._warnings_seen}")
        self._write(f"  Output: {json_path}")
        self._write(f"{sep}")
        self.close()
