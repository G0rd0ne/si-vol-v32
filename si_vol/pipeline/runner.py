"""Main pipeline orchestrator: collects all components into final JSON output.

v3.0.0: Full HAR-RV OLS analysis replaces simplified HAR forecast.
New top-level key `har_analysis` in JSON output contains:
- OLS coefficients (raw + log), R², latest components
- Prediction intervals (Gaussian HAC) and Conformal intervals
- Walk-forward backtest summary (Spearman ρ, coverage)
- k-Multiplier calibration
- Quantile regression coefficients and forecasts

The simplified HAR (hardcoded weights) is removed; HAR_forecast in
rv_forecast_session_aligned now uses OLS-estimated coefficients.

Applies CO46-BUG-3 (cal_rv_fmb None guard) and CO46-BUG-4 finalization
(explicit is-not-None checks on all vscalar() arithmetic in cross_contract_metrics).

NC-9: propagates explicit `now` parameter to compute_rv_forecasts for prod-correctness
(cron 19:00 MSK on expiry Thursday) and test determinism.

R6: assembles gap_regime_analysis.enhanced_analysis block in runner (recovered from
lost feature in Chunk 5 migration). build_enhanced_analysis is imported from
si_vol.analytics.gap_regime (single source of truth) rather than defined locally.

Dashboard import is intentionally deferred (lazy) to avoid matplotlib side effects
on any import of this module. See si_vol/viz/dashboard.py for details.
"""
from __future__ import annotations

# v.3.1.1

import json
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import typer

from si_vol import SCHEMA_VERSION, ENGINE_VERSION
from si_vol.config import PipelineConfig, get_logger, WINDOWS, GAP_WINDOWS
from si_vol.helpers import r_vol, r_ratio, r_pct, null_val, vscalar, calendar_to_trading_days, PipelineFileLogger
from si_vol.moex.client import MoexClient
from si_vol.moex.contracts import identify_contracts
from si_vol.data.loader import load_all_candles, load_historical_dataset, build_near_contract_ohlcv  # 233fix-dataset
from si_vol.estimators.volatility import percentile_rank_250, rogers_satchell_daily_var
from si_vol.estimators.gaps import gap_statistics
from si_vol.analytics.classifiers import classify_skew, classify_kurtosis
from si_vol.analytics.volume import (
    avg_volume_nd, activity_weight, f2_reliability_label,
    calc_historical_volume_ratio_by_dte,
)
from si_vol.analytics.gap_regime import detect_emerging_gap_regime, build_enhanced_analysis
from si_vol.analytics.warnings import build_data_quality_warnings
from si_vol.pipeline.metrics import (
    compute_vol_metrics, compute_semivar_asymmetry, compute_roc,
    classify_regime, build_state_labels,
)
from si_vol.pipeline.forecasts import compute_rv_forecasts, compute_har_analysis, assess_har_model_quality  # v.3.1.1L [L.8]
from si_vol.pipeline.self_tests import run_self_tests

# NOTE: si_vol.viz.dashboard is intentionally NOT imported here at module level.
# It is imported lazily inside run_pipeline's try/except block so that importing
# this module does not trigger matplotlib backend initialisation as a side effect.

__all__ = ["run_pipeline", "build_enhanced_analysis", "app", "main"]

log = get_logger(__name__)


# v3.0.1D [Cluster D, Error 1.7]: Helper to load previous day's regime/state
# for hysteresis and persistence tracking. Returns (previous_regime, previous_state_labels).
# If no previous output found, returns (None, None) → first-run behavior (no hysteresis).
def _load_previous_state(out_dir: Path) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Load previous day's regime_classification and state_labels from most recent JSON.

    v3.0.1D [Cluster D, Error 1.7]: The pipeline needs yesterday's regime to
    implement hysteresis (dead zones around level/dynamics boundaries) and
    regime persistence tracking (regime_changed, regime_persistence_days).

    Without this, every run starts from scratch and the regime classifier
    can flip labels on a 0.1pp percentile change — which is exactly Error 1.4.
    """
    try:
        json_files = sorted(out_dir.glob("si_vol_analytics_*.json"))
        if not json_files:
            return None, None
        # Take the most recent file (sorted by name = sorted by timestamp in filename)
        latest_file = json_files[-1]
        with open(latest_file, "r", encoding="utf-8") as f:
            prev = json.load(f)
        prev_regime = prev.get("regime_classification")
        prev_state = prev.get("state_labels")
        if isinstance(prev_regime, dict):
            log.info("Loaded previous regime: level=%s, dynamics=%s",
                     prev_regime.get("level"), prev_regime.get("dynamics"))
        return prev_regime, prev_state
    except Exception as exc:
        log.debug("Could not load previous state for hysteresis: %s", exc)
        return None, None


def run_pipeline(
    cfg: Optional[PipelineConfig] = None,
    now: Optional[datetime] = None,
    plog: Optional[PipelineFileLogger] = None,
) -> dict[str, Any]:
    """Main pipeline orchestrator. Testable: accepts injected cfg and now.

    Args:
        cfg: PipelineConfig. If None, uses defaults.
        now: current datetime (timezone-aware). If None, uses datetime.now(ZoneInfo(cfg.timezone)).
             NC-9: explicit propagation to compute_rv_forecasts ensures determinism.
        plog: PipelineFileLogger for detailed step-by-step file logging. v.3.2

    Returns:
        dict with 18 top-level keys matching v3.0.0 structure.
        (17 original + new `har_analysis` key)
    """
    if cfg is None:
        cfg = PipelineConfig()
    if now is None:
        now = datetime.now(ZoneInfo(cfg.timezone))

    pipeline_start = time.time() if plog else 0.0  # v.3.2: for footer timing
    cfg.makedirs()
    today = now.date()

    log.info("=== Si Dual-Contract Vol State %s ===", SCHEMA_VERSION)
    log.info("=== Engine %s | Query date: %s ===", ENGINE_VERSION, today)

    if plog:
        plog.header(version=SCHEMA_VERSION, query_date=str(today),
                     config_summary=f"tdy={cfg.vol.tdy}, timezone={cfg.timezone}")

    with MoexClient(cfg.moex) as client:
        # ── STEP 1/32: Contract identification ──
        if plog: plog.step_start(1, "Contract Identification")
        log.info("-- Contract identification --")
        contracts = identify_contracts(client, cfg.moex, today)
        for role in sorted(contracts, key=lambda x: contracts[x].expiry):
            c = contracts[role]
            tag = "EXPIRED" if c.expiry < today else f"DTE={calendar_to_trading_days((c.expiry - today).days)}td/{(c.expiry - today).days}cd"
            log.info("  %s: %s exp=%s [%s]", role.rjust(4), c.ticker, c.expiry, tag)
            if plog: plog.step_detail(f"{role}: {c.ticker} exp={c.expiry} [{tag}]")
        if plog: plog.step_result(f"{len(contracts)} contracts found")

        # ── STEP 2/32: DTE calculation ──
        if plog: plog.step_start(2, "DTE Calculation")
        dte_f1_cal = (contracts["F1"].expiry - today).days
        dte_f2_cal = (contracts["F2"].expiry - today).days
        days_since_f0_cal = (today - contracts["F0"].expiry).days
        dte_f1 = calendar_to_trading_days(dte_f1_cal)
        dte_f2 = calendar_to_trading_days(dte_f2_cal)
        days_since_f0 = calendar_to_trading_days(days_since_f0_cal)
        if plog:
            plog.step_detail(f"F1: DTE={dte_f1}td/{dte_f1_cal}cd")
            plog.step_detail(f"F2: DTE={dte_f2}td/{dte_f2_cal}cd")
            plog.step_detail(f"F0: expired {days_since_f0}td/{days_since_f0_cal}cd ago")
            plog.step_result("DTE calculated")

        # ── STEP 3/32: Download OHLCV ──
        if plog: plog.step_start(3, "Download OHLCV")
        log.info("-- Downloading OHLCV --")
        ohlcv, expired_ohlcv = load_all_candles(contracts, today, client, cfg.moex, cfg.vol)
        if plog:
            for rk, df in ohlcv.items():
                if isinstance(df, pd.DataFrame) and len(df) > 0:
                    plog.step_detail(f"{rk}: {len(df)} bars")
            plog.step_result(f"OHLCV downloaded: {len(ohlcv)} contracts")

        # ── STEP 3b/32: 233fix-dataset: Load historical parquet for HAR calibration ──
        if plog: plog.step_start(3, "Load Historical Dataset")
        historical_rv_daily_var: Optional[pd.Series] = None  # 233fix-dataset
        try:
            hist_df = load_historical_dataset()
            if not hist_df.empty:
                hist_ohlcv = build_near_contract_ohlcv(hist_df)
                if len(hist_ohlcv) >= 100:
                    from si_vol.estimators.volatility import rogers_satchell_daily_var as _rsdv
                    historical_rv_daily_var = _rsdv(hist_ohlcv).dropna()
                    log.info(
                        "233fix-dataset: Historical RS daily variance: %d observations",
                        len(historical_rv_daily_var),
                    )
        except Exception as exc:
            log.warning("233fix-dataset: Failed to load historical data: %s", exc)
            historical_rv_daily_var = None
        if plog:
            if historical_rv_daily_var is not None:
                plog.step_detail(f"historical_rv_daily_var: {len(historical_rv_daily_var)} observations")
            else:
                plog.step_detail("historical dataset not available, using F1 only")
            plog.step_result("historical dataset loaded" if historical_rv_daily_var is not None else "no historical dataset")

        # ── STEP 4/32: Volatility metrics ──
        if plog: plog.step_start(4, "Volatility Metrics")
        log.info("-- Computing volatility metrics --")
        vol_data, vol_series, semi_nobs, pct_ranks_from_metrics = compute_vol_metrics(ohlcv, days_since_f0, cfg)
        if plog:
            for rk in ("F1", "F2"):
                vd = vol_data.get(rk, {})
                for est in ("YZ", "CC"):
                    for w in (5, 20, 60):
                        v = vd.get(f"{est}_{w}d")
                        if v is not None and not isinstance(v, dict):
                            plog.step_detail(f"{rk}.{est}_{w}d = {float(v)*100:.2f}%")
            plog.step_result("vol_data computed", {"contracts": list(vol_data.keys())})

        # ── STEP 5/32: Semivar asymmetry ──
        if plog: plog.step_start(5, "Semivar Asymmetry")
        semivar_asym = compute_semivar_asymmetry(vol_data, semi_nobs, cfg.thr)
        if plog:
            plog.step_detail(f"label={semivar_asym.get('label')}, ratio={semivar_asym.get('ratio')}")
            plog.step_result("semivar_asymmetry computed")

        # ── STEP 6/32: Percentile ranks ──
        if plog: plog.step_start(6, "Percentile Ranks")
        pct_ranks: dict[str, Any] = pct_ranks_from_metrics
        if not pct_ranks or all(v is None for v in pct_ranks.values()):
            for w in (5, 20, 60):
                s = vol_series.get("F1", {}).get(f"YZ_{w}d")
                pval = percentile_rank_250(s) if s is not None else None
                pct_ranks[f"F1_YZ_{w}d_pct_250d"] = r_pct(pval) if pval is not None else null_val("insufficient_history")
        if plog:
            for k, v in pct_ranks.items():
                v_repr = f"{float(v):.1f}" if isinstance(v, (int, float)) else str(v)[:80]
                plog.step_detail(f"{k} = {v_repr}")
            # Log inversion info if present
            inv = vol_data.get("F1", {}).get("pct_rank_inversion", {})
            if inv:
                plog.step_detail(f"pct_rank_inversion: {inv}")
            plog.step_result("percentile_ranks computed")

        # ── STEP 7/32: Rate of change ──
        if plog: plog.step_start(7, "Rate of Change")
        roc = compute_roc(vol_series)
        if plog:
            for k, v in roc.items():
                v_repr = f"{float(v):.2f}" if isinstance(v, (int, float)) else str(v)[:80]
                plog.step_detail(f"{k} = {v_repr}")
            plog.step_result("rate_of_change computed")

        # ── STEP 8/32: Load previous state ──
        if plog: plog.step_start(8, "Load Previous State")
        previous_regime, previous_state_labels = _load_previous_state(cfg.out_dir)
        if plog:
            if previous_regime:
                plog.step_detail(f"regime: level={previous_regime.get('level')}, dynamics={previous_regime.get('dynamics')}")
            else:
                plog.step_detail("no previous state found (first run)")
            plog.step_result("previous state loaded" if previous_regime else "no previous state")

        # ── STEP 9/32: Regime classification ──
        if plog: plog.step_start(9, "Regime Classification")
        regime = classify_regime(pct_ranks, vol_data, cfg.thr, previous_regime=previous_regime)
        if plog:
            plog.step_detail(f"level={regime.get('level')}, dynamics={regime.get('dynamics')}")
            plog.step_result("regime classified")

        # ── STEP 10/32: Rogers-Satchell daily variance ──
        if plog: plog.step_start(10, "Rogers-Satchell Daily Variance")
        f1_df = ohlcv.get("F1", pd.DataFrame())
        if len(f1_df) >= 25:
            rs_daily_var_f1 = rogers_satchell_daily_var(f1_df)
            vol_series.setdefault("F1", {})["_rs_daily_var"] = rs_daily_var_f1
        else:
            vol_series.setdefault("F1", {})["_rs_daily_var"] = None
        if plog:
            rs = vol_series.get("F1", {}).get("_rs_daily_var")
            plog.step_detail(f"RS daily var = {type(rs).__name__}, len={len(rs) if hasattr(rs, '__len__') else 'N/A'}")
            plog.step_result("RS computed" if rs is not None else "RS skipped (insufficient data)")

        # ── STEP 11/32: Cross-contract spreads/ratios ──
        if plog: plog.step_start(11, "Cross-Contract Spreads/Ratios")
        f0_vol_data = vol_data.get("F0", {})
        f0_frozen = f0_vol_data.get("is_frozen", False)

        cross: dict[str, Any] = {}
        for w in WINDOWS:
            yz1 = vscalar(vol_data.get("F1", {}), f"YZ_{w}d")
            yz2 = vscalar(vol_data.get("F2", {}), f"YZ_{w}d")
            cross[f"spread_{w}d"] = (
                r_ratio(yz1 - yz2) if (yz1 is not None and yz2 is not None)
                else null_val("requires_YZ")
            )
            cross[f"ratio_{w}d"] = (
                r_ratio(yz1 / yz2) if (yz1 is not None and yz2 is not None and yz2 > 0)
                else null_val("F2_YZ_zero_or_missing")
            )
            if plog: plog.step_detail(f"spread_{w}d={cross[f'spread_{w}d']}, ratio_{w}d={cross[f'ratio_{w}d']}")
        cross["spread_change_5d"] = null_val("requires_series")
        cross["ratio_zscore_250d"] = null_val("placeholder")
        if plog: plog.step_result("cross-contract metrics computed")

        # ── STEP 12/32: Basis calculation ──
        if plog: plog.step_start(12, "Basis Calculation")
        basis_level = basis_log = basis_vol_5 = basis_vol_20 = None
        aligned_bars = 0
        f2_df = ohlcv.get("F2", pd.DataFrame())
        if len(f1_df) > 0 and len(f2_df) > 0:
            aligned = pd.merge(
                f1_df[["date", "close", "volume"]].rename(columns={"close": "c1", "volume": "v1"}),
                f2_df[["date", "close", "volume"]].rename(columns={"close": "c2", "volume": "v2"}),
                on="date", how="inner",
            ).sort_values("date").reset_index(drop=True)
            if len(aligned) >= 2:
                aligned["b"] = aligned["c2"] - aligned["c1"]
                aligned["bl"] = np.log(aligned["c2"] / aligned["c1"])
                aligned["bc"] = aligned["bl"].diff()
                _ = r_ratio(float(aligned["b"].iloc[-1]))
                _ = r_vol(float(aligned["bl"].iloc[-1]))
                if len(aligned) >= 6:
                    basis_vol_5 = r_vol(float(aligned["bc"].iloc[-5:].std(ddof=1) * math.sqrt(cfg.vol.tdy)))
                if len(aligned) >= 21:
                    basis_vol_20 = r_vol(float(aligned["bc"].iloc[-20:].std(ddof=1) * math.sqrt(cfg.vol.tdy)))
                aligned_bars = len(aligned)
        if plog:
            plog.step_detail(f"aligned_bars={aligned_bars}, basis_vol_5={basis_vol_5}, basis_vol_20={basis_vol_20}")
            plog.step_result("basis computed")

        # ── STEP 13/32: Volume analysis ──
        if plog: plog.step_start(13, "Volume Analysis")
        vol5_f1 = avg_volume_nd(ohlcv.get("F1", pd.DataFrame()), cfg.vol.lookback_candles, today)
        vol5_f2 = avg_volume_nd(ohlcv.get("F2", pd.DataFrame()), cfg.vol.lookback_candles, today)
        volume_ratio = (
            r_ratio(vol5_f1 / vol5_f2)
            if (vol5_f1 is not None and vol5_f2 is not None and vol5_f2 > 0)
            else None
        )
        aw_f1 = activity_weight(ohlcv.get("F1", pd.DataFrame()))
        aw_f2 = activity_weight(ohlcv.get("F2", pd.DataFrame()))
        f2_rel = f2_reliability_label(volume_ratio, aw_f2)
        if plog:
            plog.step_detail(f"vol5_F1={vol5_f1}, vol5_F2={vol5_f2}, ratio={volume_ratio}")
            plog.step_detail(f"f2_reliability={f2_rel}")
            plog.step_result("volume analysis computed")

        # ── STEP 14/32: cal_rv_fmb ──
        if plog: plog.step_start(14, "Calendar RV FMB")
        yz20_f1 = vscalar(vol_data.get("F1", {}), "YZ_20d")
        yz20_f2 = vscalar(vol_data.get("F2", {}), "YZ_20d")
        cal_rv_fmb = (
            r_ratio(yz20_f1 - yz20_f2)
            if (yz20_f1 is not None and yz20_f2 is not None)
            else None
        )
        if plog:
            plog.step_detail(f"YZ_20d_F1={yz20_f1}, YZ_20d_F2={yz20_f2}, FMB={cal_rv_fmb}")
            plog.step_result("cal_rv_fmb computed")

        # ── STEP 15/32: Front-specific stress ──
        if plog: plog.step_start(15, "Front-Specific Stress")
        yz_5d_f1 = vscalar(vol_data.get("F1", {}), "YZ_5d")
        yz_5d_f2 = vscalar(vol_data.get("F2", {}), "YZ_5d")
        stress_val = None
        stress_label = "unknown"
        if (yz_5d_f1 is not None and yz_5d_f2 is not None
                and basis_vol_20 is not None and basis_vol_20 > 0
                and cal_rv_fmb is not None):
            spread_5d = yz_5d_f1 - yz_5d_f2
            z_stress = (spread_5d - cal_rv_fmb) / basis_vol_20
            stress_val = r_ratio(z_stress)
            if abs(z_stress) < 1.0:
                stress_label = "normal"
            elif abs(z_stress) < 2.0:
                stress_label = "elevated" if z_stress > 0 else "compressed"
            else:
                stress_label = "extreme" if z_stress > 0 else "extreme_compressed"
        stress_obj = {
            "value": stress_val if stress_val is not None else null_val("insufficient_data"),
            "label": stress_label,
        }
        if plog:
            plog.step_detail(f"stress_val={stress_val}, label={stress_label}")
            plog.step_result("stress computed")

        # ── STEP 16/32: Gap analysis ──
        if plog: plog.step_start(16, "Gap Analysis")
        all_ohlcv = {**ohlcv, **{k: v for k, v in expired_ohlcv.items() if k not in ohlcv}}
        gap_analysis: dict[str, Any] = {}

        f0_stale_windows: set[int] = set()
        f0_is_frozen = (days_since_f0 > 0 and cfg.thr.expired_freeze_all_windows)
        if days_since_f0 > 0 and not f0_is_frozen:
            f0_stale_windows.add(5)
        elif f0_is_frozen:
            f0_stale_windows.update(GAP_WINDOWS)

        for jk, rk in (("F0_expired", "F0"), ("F1_current", "F1"), ("F2_next", "F2")):
            if rk in all_ohlcv:
                gap_analysis[jk] = {}
                for w in GAP_WINDOWS:
                    if rk == "F0" and w in f0_stale_windows:
                        gap_analysis[jk][f"{w}d"] = null_val("F0_expired_stale_window")
                    else:
                        gap_analysis[jk][f"{w}d"] = gap_statistics(all_ohlcv[rk], w, cfg)
        if plog:
            for jk in gap_analysis:
                windows_found = list(gap_analysis[jk].keys())
                plog.step_detail(f"{jk}: {windows_found}")
            plog.step_result("gap analysis computed")

        # ── STEP 17/32: HAR-RV analysis ──
        if plog: plog.step_start(17, "HAR-RV Analysis")
        log.info("-- Computing HAR-RV analysis (OLS, PI, Conformal, QR) --")
        har_analysis = compute_har_analysis(f1_df, cfg, historical_rv_daily_var=historical_rv_daily_var)  # 233fix-dataset
        if plog:
            for label_str in ("raw", "log"):
                ols = har_analysis.get(f"ols_{label_str}", {})
                r2 = ols.get("r_squared")
                bp = ols.get("betas_plausible")
                if r2 is not None:
                    plog.step_detail(f"OLS {label_str}: R²={float(r2):.4f}, betas_plausible={bp}")
                # 233fix [P1+P4]: log VIF_max and approximation flag
                vif_max_val = ols.get("vif_max")  # 233fix [P1]
                log_approx = ols.get("log_horizon_approximation")  # 233fix [P4]
                if vif_max_val is not None:
                    plog.step_detail(f"OLS {label_str}: VIF_max={vif_max_val:.1f}")
                if log_approx:
                    plog.step_detail(f"OLS {label_str}: log_horizon_approximation=True")
            qr_ols = har_analysis.get("qr_ols_divergence", {})
            if qr_ols:
                plog.step_detail(f"QR-OLS divergence: {qr_ols.get('relative_divergence_pct')}% [flagged={qr_ols.get('flagged')}]")
            plog.step_result("har_analysis computed")

        # ── STEP 18/32: RV forecasts ──
        if plog: plog.step_start(18, "RV Forecasts")
        rv_forecast_session = compute_rv_forecasts(vol_series, gap_analysis, today, cfg, now=now, historical_rv_daily_var=historical_rv_daily_var)  # 233fix-dataset
        if plog:
            for hk in ("to_nearest_thu_1845", "to_next_thu_1845"):
                h = rv_forecast_session.get(hk, {})
                har = h.get("HAR_forecast", {})
                ewma = h.get("EWMA_forecast", {})
                plog.step_detail(f"{hk}: HAR={har.get('forecast_RV')}, EWMA={ewma.get('forecast_RV')}")
                plog.step_detail(f"  consensus={h.get('forecast_consensus')}, selected={h.get('forecast_selection_reason')}")
            ey_id = rv_forecast_session.get("ewma_yz20d_identity", {})
            if ey_id:
                for hk, hv in ey_id.items():
                    if isinstance(hv, dict):
                        plog.step_detail(f"ewma_yz20d_identity.{hk}: {hv.get('structural_identity')} (rel_diff={hv.get('relative_difference')})")
            plog.step_result("rv_forecasts computed")

        # ── STEP 19/32: Volume ratio historical ──
        if plog: plog.step_start(19, "Volume Ratio Historical")
        volume_ratio_hist = calc_historical_volume_ratio_by_dte(
            ohlcv, contracts, expired_ohlcv, today, dte_f1, dte_f2, cfg.vol,
        )
        if plog:
            plog.step_detail(f"z_vs_history={volume_ratio_hist.get('z_vs_history')}")
            plog.step_result("volume_ratio_historical computed")

        # ── STEP 20/32: Gap regime analysis ──
        if plog: plog.step_start(20, "Gap Regime Analysis")
        gap_regime_analysis = detect_emerging_gap_regime(gap_analysis, cfg.thr)
        gap_regime_analysis["enhanced_analysis"] = build_enhanced_analysis(gap_regime_analysis)
        if plog:
            plog.step_detail(f"emerging={gap_regime_analysis.get('emerging')}, regime_type={gap_regime_analysis.get('regime_type')}")
            f2_gap = gap_regime_analysis.get("F2_gap_analysis", {})
            if f2_gap:
                plog.step_detail(f"F2_gap: freq_5d={f2_gap.get('frequency_pct_5d')}, leading_signal={f2_gap.get('F2_leading_signal')}")
            plog.step_result("gap_regime_analysis computed")

        # ── STEP 21/32: HAR model quality ──
        if plog: plog.step_start(21, "HAR Model Quality")
        f1_trading_days = len(f1_df)

        har_quality = assess_har_model_quality(
            rv_forecast_session.get("to_nearest_thu_1845", {}).get("HAR_forecast"),
            thr=cfg.thr,
        )
        model_reliability = "reliable" if har_quality["is_reliable"] else "unreliable"
        if plog:
            plog.step_detail(f"model_reliability={model_reliability}, is_reliable={har_quality.get('is_reliable')}")
            plog.step_result("HAR model quality assessed")

        # ── STEP 22/32: State labels (preliminary) ──
        if plog: plog.step_start(22, "State Labels (Preliminary)")
        state_labels_prelim = build_state_labels(
            cross, stress_obj, semivar_asym, f2_rel, regime,
            roc, cal_rv_fmb, basis_vol_20, cfg.thr,
            previous_state_labels=previous_state_labels,
        )
        if plog:
            plog.step_detail(f"regime={state_labels_prelim.get('vol_regime')}, market={state_labels_prelim.get('overall_market_state')}")
            plog.step_result("state_labels (preliminary) computed")

        # ── STEP 23/32: Data quality warnings ──
        if plog: plog.step_start(23, "Data Quality Warnings")
        dq_warnings = build_data_quality_warnings(
            vol_data, rv_forecast_session, basis_vol_20, f2_rel, gap_analysis, cfg.thr,
            f1_trading_days=f1_trading_days,
            har_analysis=har_analysis,
            dte_f1=dte_f1,
            state_labels=state_labels_prelim,
        )
        if plog:
            for warning in dq_warnings:
                plog.step_detail(f"{warning.get('code')}: {warning.get('severity')}")
            plog.step_result(f"{len(dq_warnings)} DQ warnings")

        # ── STEP 24/32: State labels (final) ──
        if plog: plog.step_start(24, "State Labels (Final)")
        state_labels = build_state_labels(
            cross, stress_obj, semivar_asym, f2_rel, regime,
            roc, cal_rv_fmb, basis_vol_20, cfg.thr,
            previous_state_labels=previous_state_labels,
            dq_warnings=dq_warnings,
            model_reliability=model_reliability,
        )
        if plog:
            plog.step_detail(f"regime={state_labels.get('vol_regime')}, strategy={state_labels.get('strategy_hint')}")
            plog.step_detail(f"confidence={state_labels.get('confidence_level')}, market={state_labels.get('overall_market_state')}")
            plog.step_result("state_labels (final) computed")

        # ── STEP 25/32: Distribution classification ──
        if plog: plog.step_start(25, "Distribution Classification")
        dist_classification = {
            "F1_skew_5d": classify_skew(vscalar(vol_data.get("F1", {}), "skew_5d"), cfg.thr),
            "F1_skew_20d": classify_skew(vscalar(vol_data.get("F1", {}), "skew_20d"), cfg.thr),
            "F1_kurtosis_5d": classify_kurtosis(vscalar(vol_data.get("F1", {}), "kurtosis_5d"), cfg.thr),
            "F1_kurtosis_20d": classify_kurtosis(vscalar(vol_data.get("F1", {}), "kurtosis_20d"), cfg.thr),
        }
        if plog:
            plog.step_detail(f"skew_5d={dist_classification['F1_skew_5d']}, skew_20d={dist_classification['F1_skew_20d']}")
            plog.step_result("distribution_classification computed")

        # ── STEP 26/32: Cross-contract block ──
        if plog: plog.step_start(26, "Cross-Contract Block Assembly")
        cross_contract_block: dict[str, Any] = {
            "spread_f1_f2_YZ_20d": (
                r_ratio(yz20_f1 - yz20_f2)
                if (yz20_f1 is not None and yz20_f2 is not None)
                else null_val("missing")
            ),
            "ratio_f1_f2_YZ_20d": (
                r_ratio(yz20_f1 / yz20_f2)
                if (yz20_f1 is not None and yz20_f2 is not None and yz20_f2 > 0)
                else null_val("missing")
            ),
            "spread_f1_f2_YZ_5d": (
                r_ratio(yz_5d_f1 - yz_5d_f2)
                if (yz_5d_f1 is not None and yz_5d_f2 is not None)
                else null_val("missing")
            ),
            "basis_vol_5d": basis_vol_5 if basis_vol_5 is not None else null_val("insufficient_aligned_bars"),
            "basis_vol_20d": basis_vol_20 if basis_vol_20 is not None else null_val("insufficient_aligned_bars"),
            "term_structure_direction": (
                "backwardation" if cal_rv_fmb is not None and cal_rv_fmb > 0
                else ("contango" if cal_rv_fmb is not None and cal_rv_fmb < 0 else "flat")
            ),
            "front_specific_stress": stress_obj,
            "llm_hint": (
                "Cross-contract volatility metrics for term structure and calendar strategy analysis. "
                "Spread = F1 - F2, positive = backwardation."
            ),
        }
        if plog:
            plog.step_detail(f"term_structure={cross_contract_block['term_structure_direction']}")
            plog.step_result("cross_contract_metrics assembled")

        # ── STEP 27/32: Session timing ──
        if plog: plog.step_start(27, "Session Timing")
        now_utc = datetime.now(timezone.utc)
        now_msk = now_utc.astimezone(ZoneInfo("Europe/Moscow"))
        session_close_msk = now_msk.replace(hour=18, minute=45, second=0, microsecond=0)
        session_close_iso = session_close_msk.isoformat()
        minutes_until_close = int((session_close_msk - now_msk).total_seconds() / 60)

        if minutes_until_close > 0:
            session_status = "intraday"
            session_hint = (
                f"Data generated at {now_msk.strftime('%H:%M')} MSK. "
                f"Session closes at 18:45 MSK — {minutes_until_close} minutes remaining. "
                f"Last bar is intraday (partial day). Treat daily metrics as preliminary."
            )
        else:
            session_status = "closed"
            minutes_until_close = 0
            session_hint = (
                f"Data generated at {now_msk.strftime('%H:%M')} MSK, "
                f"after session close (18:45 MSK). Last daily bar is complete."
            )
        if plog:
            plog.step_detail(f"session_status={session_status}, minutes_until_close={minutes_until_close}")
            plog.step_result("session timing computed")

        # ── STEP 28/32: Assemble output dict ──
        if plog: plog.step_start(28, "Assemble Output Dict")
        calc_id = f"dualvol_si_{today.isoformat()}_v{uuid.uuid4().hex[:6]}"
        output: dict[str, Any] = {
            "meta": {
                "schema_version": SCHEMA_VERSION,
                "engine_version": ENGINE_VERSION,
                "calculation_id": calc_id,
                "timezone": cfg.timezone,
                "query_date": today.isoformat(),
                "f1_trading_days": f1_trading_days,  # v3.0.1A [Cluster A, Error 8]
                "generated_at": now_utc.isoformat(),
                "generated_at_msk": now_msk.isoformat(),
                "session_status": session_status,
                "session_close_time": session_close_iso,  # v3.1.1K [K.7]: ISO 8601 format
                # Old (v3.1): "session_close_time": "18:45 MSK"  ← not machine-parseable
                "minutes_until_close": minutes_until_close,
                "llm_hint": session_hint,
                "yz_cc_relation_hint": (
                    # v3.1.1K [K.7]: Fixed typo in llm_hint ("YZ_as _primary" → "YZ_as_primary")
                    "YZ_vs_CC: YZ_can_be_less_or_greater_than_CC. "
                    "Cause: [low_overnight_variance_on_Si] + [short_window_k_weighting]. "
                    "Status: mathematically_valid_estimator_property. "
                    "Action: use_YZ_as_primary_efficient_vol; CC_as_reference_benchmark. "
                    "Do_not_flag_as_calculation_error."
                ),
            },
            "contracts": {
                # v3.0.1C [Cluster C, Error 1.1]: days_to_expiry in TRADING days.
                # Also provide calendar_days for reference.
                "F0_expired": {
                    "ticker": contracts["F0"].ticker,
                    "expiry": contracts["F0"].expiry.isoformat(),
                    "days_since_expiry": days_since_f0,
                    "days_since_expiry_calendar": days_since_f0_cal,  # v3.0.1C
                    "is_frozen": f0_frozen,  # v3.1.1K [K.1]
                    "frozen_reason": "expired_contract_all_windows_frozen" if f0_frozen else None,  # v3.1.1K [K.1]
                },
                "F1_current": {
                    "ticker": contracts["F1"].ticker,
                    "expiry": contracts["F1"].expiry.isoformat(),
                    "days_to_expiry": dte_f1,
                    "days_to_expiry_calendar": dte_f1_cal,  # v3.0.1C
                },
                "F2_next": {
                    "ticker": contracts["F2"].ticker,
                    "expiry": contracts["F2"].expiry.isoformat(),
                    "days_to_expiry": dte_f2,
                    "days_to_expiry_calendar": dte_f2_cal,  # v3.0.1C
                },
            },
            "volume_analysis": {
                "avg_volume_5d_F1": r_ratio(vol5_f1) if vol5_f1 is not None else null_val("insufficient"),
                "volume_ratio_f1_f2": volume_ratio if volume_ratio is not None else null_val("missing"),
                # v3.1.1K [K.7]: Removed activity_weight_F1 — undefined field with no business logic.
                # Old (v3.1): "activity_weight_F1": aw_f1,  ← always 1.0, never used downstream
                "f2_reliability_label": f2_rel,
            },
            "gap_regime_analysis": gap_regime_analysis,
            "data_quality": {"warnings": dq_warnings, "aligned_bars_f1_f2": aligned_bars},
            "volatility": {
                rk: vol_data.get(r, {})
                for r, rk in (("F0", "F0_expired"), ("F1", "F1_current"), ("F2", "F2_next"))
            },
            "rv_forecast_session_aligned": rv_forecast_session,
            "volume_ratio_historical": volume_ratio_hist,
            "regime_classification": regime,
            "semivar_asymmetry": semivar_asym,
            "rate_of_change": roc,
            "state_labels": state_labels,
            "distribution_classification": dist_classification,
            "gap_analysis": gap_analysis,
            "percentile_ranks": pct_ranks,
            "cross_contract_metrics": cross_contract_block,
            # ── v3.0.0 NEW: Full HAR-RV Analysis ──────────────────────
            "har_analysis": har_analysis,
        }

        if plog:
            plog.step_detail(f"output dict keys: {len(output)}")
            plog.step_result("output dict assembled")

        # ── STEP 29/32: Save JSON ──
        if plog: plog.step_start(29, "Save JSON")
        # Save JSON
        timestamp = now.strftime("%Y%m%d_%H%M%S")
        schema_flat = SCHEMA_VERSION.replace(".", "")
        json_path = cfg.out_dir / f"si_vol_analytics_{schema_flat}_{timestamp}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2, default=str)
        log.info("JSON saved: %s", json_path)
        json_size_kb = json_path.stat().st_size / 1024
        if plog:
            plog.step_detail(f"path={json_path.name}, size={json_size_kb:.1f} KB")
            plog.step_result("JSON saved")

        # ── STEP 30/32: Self-tests ──
        if plog: plog.step_start(30, "Self-Tests")
        # Self-tests (warnings only, do not fail pipeline)
        errs = run_self_tests(output, rv_forecast_session)
        if errs:
            log.warning("%d self-test failures:", len(errs))
            for e in errs:
                log.warning("  FAIL: %s", e)
        else:
            log.info("All self-tests passed.")
        if plog:
            if errs:
                for e in errs:
                    plog.step_warning(f"FAIL: {e}")
                plog.step_result(f"{len(errs)} self-test failures")
            else:
                plog.step_result("All self-tests PASSED")

        # ── STEP 31/32: Dashboard ──
        if plog: plog.step_start(31, "Dashboard")
        # Dashboard: lazy import
        try:
            from si_vol.viz.dashboard import plot_analytics_dashboard
            vol_data_for_viz = {
                "F1": vol_data.get("F1", {}),
                "F2": vol_data.get("F2", {}),
            }
            plot_analytics_dashboard(output, vol_data_for_viz, roc, cfg, SCHEMA_VERSION)
            if plog: plog.step_result("dashboard saved")
        except Exception as exc:
            log.warning("Dashboard failed (non-critical): %s", exc)
            if plog:
                plog.step_warning(f"Dashboard failed: {exc}")
                plog.step_result("dashboard skipped (error)")

        # ── STEP 32/32: Final ──
        if plog: plog.step_start(32, "Final")
        log.info("Pipeline %s complete. Artifacts: %s/", SCHEMA_VERSION, cfg.out_dir)
        if plog:
            plog.step_detail("Pipeline complete")

        # ── v.3.2: Write PIPELINE SUMMARY and footer to log file ──
        if plog:
            plog.pipeline_summary(output)
            duration = time.time() - pipeline_start
            plog.footer(duration_sec=duration, json_path=str(json_path))

        return output


# === CLI ===
app = typer.Typer(
    name="si-vol",
    help="Si Volatility Analytics Pipeline — daily RV forecast for Si futures",
    add_completion=False,
)


@app.command()
def run(
    out_dir: str = typer.Option(
        "./data/output",
        "--out-dir",
        "-o",
        help="Output directory for JSON report and dashboard PNG",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        "-l",
        help="Logging level: DEBUG, INFO, WARNING, ERROR",
    ),
    log_file: bool = typer.Option(
        False,
        "--log-file",
        help="Enable detailed file logging for this run (v.3.2)",
    ),
    log_level_file: str = typer.Option(
        "TRACE",
        "--log-level-file",
        help="File log level: TRACE, DEBUG, INFO (v.3.2)",
    ),
) -> None:
    """Run the daily si-vol (Si Volatility) analytics pipeline."""
    from datetime import date as _date
    from si_vol.config import setup_logging
    from si_vol.helpers import PipelineFileLogger

    cfg = PipelineConfig()
    cfg.out_dir = Path(out_dir)
    cfg.makedirs()

    # v.3.2: File logging
    plog = None
    if log_file:
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = cfg.out_dir / f"si_vol_log_{timestamp_str}.log"
        setup_logging(log_level, log_file_path=log_path, file_level=log_level_file)
        plog = PipelineFileLogger(log_path, SCHEMA_VERSION)
    else:
        setup_logging(log_level)

    run_pipeline(cfg=cfg, plog=plog)


def main() -> None:
    """Entry point for CLI script (called by pyproject.toml [project.scripts])."""
    app()


if __name__ == "__main__":
    main()
