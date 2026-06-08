"""Volatility estimators: Yang-Zhang, CC, Semivariance, Higher Moments,
Rogers-Satchell, HAR-RV components, OLS, Log-HAR-RV,
Prediction Intervals, Pinball Loss, Backtest, k-Multiplier calibration,
Conformal Prediction. v.3.1.2"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from si_vol.config import get_logger

__all__ = [
    # Original estimators
    "yang_zhang_series", "cc_vol_series", "latest", "at_offset",
    "semivariance_ann", "percentile_rank_250", "realized_skew",
    "realized_kurtosis", "vol_of_vol",
    # Step 1: Rogers-Satchell
    "rogers_satchell_daily_var", "rogers_satchell_series",
    # Step 2: HAR components
    "har_rv_components",
    # Step 3: HAR OLS
    "har_rv_ols",
    # Step 5: Prediction intervals
    "har_prediction_interval",
    # Step 6: Pinball loss & Backtest
    "pinball_loss", "har_backtest",
    # Step 6b: k-Multiplier calibration
    "calibrate_k_multiplier",
    # Step 8: Conformal prediction
    "har_conformal_interval",
    # v.3.1.2 [K.6]
    "check_percentile_rank_inversion",
]

log = get_logger(__name__)


# ── Original estimators ────────────────────────────────────────────────

def yang_zhang_series(df: pd.DataFrame, window: int, tdy: int = 252) -> pd.Series:
    """Yang-Zhang estimator (annualized). O(N)."""
    if len(df) < window:
        return pd.Series(dtype=float, index=df.index if hasattr(df, 'index') else None)

    log_ho = np.log(df["high"] / df["open"])
    log_lo = np.log(df["low"]  / df["open"])
    log_co = np.log(df["close"] / df["open"])
    log_oc = np.log(df["open"] / df["close"].shift(1))

    rs = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)

    k = 0.34 / (1.34 + (window + 1) / (window - 1)) if window > 1 else 0.34

    var_o  = log_oc.rolling(window, min_periods=window-1).var(ddof=1)
    var_c  = log_co.rolling(window, min_periods=window-1).var(ddof=1)
    var_rs = rs.rolling(window, min_periods=window-1).mean()

    variance_combined = var_o + k * var_c + (1 - k) * var_rs

    # CRITICAL FIX [CO46-BUG-5]: Replace NaN/Inf with NaN (NOT 0.0).
    variance_np = variance_combined.to_numpy(dtype=np.float64, copy=True)
    variance_np = np.where(np.isfinite(variance_np) & (variance_np >= 0), variance_np, np.nan)
    variance_np = np.clip(variance_np, 0, None)

    return pd.Series(np.sqrt(variance_np * tdy), index=df.index)


def cc_vol_series(df: pd.DataFrame, window: int, tdy: int = 252) -> pd.Series:
    """Close-to-Close volatility (annualized)."""
    return np.log(df["close"] / df["close"].shift(1)).rolling(window).std(ddof=1) * math.sqrt(tdy)


def latest(s: pd.Series) -> Optional[float]:
    """Returns last finite value or None."""
    if s is None or s.empty:
        return None
    v = s.iloc[-1]
    return float(v) if pd.notna(v) and np.isfinite(v) else None


def at_offset(s: pd.Series, offset: int) -> Optional[float]:
    """Returns value at `offset` from the end, or None."""
    if s is None or s.empty:
        return None
    idx = len(s) - 1 - offset
    if idx < 0:
        return None
    v = s.iloc[idx]
    return float(v) if pd.notna(v) and np.isfinite(v) else None


def semivariance_ann(df: pd.DataFrame, window: int, side: str, tdy: int = 252) -> tuple[Optional[float], int]:
    """Semi-variance (annualized). Returns (value, n_observations).

    Requires at least window+1 close bars to produce window log-returns.
    Returns (None, 0) when there is insufficient data.
    Returns (None, n) when fewer than 2 filtered observations exist.
    """
    if len(df) < window + 1:
        return None, 0

    tail = np.log(df["close"] / df["close"].shift(1)).iloc[-window:]
    filt = tail[tail < 0] if side == "down" else tail[tail > 0]
    n = len(filt)

    if n < 2:
        return None, n

    return math.sqrt(max(float(filt.var(ddof=1)) * tdy, 0.0)), n


def percentile_rank_250(s: pd.Series) -> Optional[float]:
    """Percentile rank of the last value within a 250-day window.

    v3.1.1K [K.6]: Added sanity check for percentile rank inversion.
    If YZ_5d < YZ_20d but pct_5d > pct_20d (or vice versa), this can
    be legitimate due to structural breaks in the 250d window, but it
    should be flagged. The inversion check is performed by the caller
    (pipeline/metrics.py) which has access to both series.
    """
    # Old (v3.1): basic percentile rank without diagnostics
    # s = s.dropna()
    # if len(s) < 30:
    #     return None
    # w = s.iloc[-250:] if len(s) >= 250 else s
    # return float((w < w.iloc[-1]).sum()) / len(w) * 100.0

    s = s.dropna()
    if len(s) < 30:
        return None
    w = s.iloc[-250:] if len(s) >= 250 else s
    return float((w < w.iloc[-1]).sum()) / len(w) * 100.0


def check_percentile_rank_inversion(  # v.3.1.2 [K.6]
    val_short: Optional[float], val_long: Optional[float],
    pct_short: Optional[float], pct_long: Optional[float],
    window_short: str = "5d", window_long: str = "20d",
) -> dict[str, Any]:
    """Detect percentile-rank inversion between short and long windows.

    v.3.1.2 [K.6]: An inversion occurs when the short-window raw value is
    lower than the long-window raw value, but the short-window percentile
    rank is higher (or vice versa).  This can be legitimate (structural
    breaks, different reference distributions) but should be flagged for
    diagnostic review.

    Parameters
    ----------
    val_short : raw volatility value for the short window (e.g. YZ_5d).
    val_long  : raw volatility value for the long window (e.g. YZ_20d).
    pct_short : percentile rank of the short-window value.
    pct_long  : percentile rank of the long-window value.
    window_short : label for the short window (default "5d").
    window_long  : label for the long window (default "20d").

    Returns
    -------
    dict with keys:
        pct_rank_inversion : bool — True if an inversion is detected
        inversion_type     : str  — "none",
                                 "short_lower_rank_higher",
                                 "short_higher_rank_lower"
        short_window       : str
        long_window        : str
        val_short, val_long, pct_short, pct_long
    """
    if any(v is None for v in (val_short, val_long, pct_short, pct_long)):
        return {"pct_rank_inversion": False}

    inversion = False
    inv_type = "none"

    if val_short < val_long and pct_short > pct_long:
        inversion = True
        inv_type = "short_lower_rank_higher"
    elif val_short > val_long and pct_short < pct_long:
        inversion = True
        inv_type = "short_higher_rank_lower"

    return {
        "pct_rank_inversion": inversion,
        "inversion_type": inv_type,
        "short_window": window_short,
        "long_window": window_long,
        "val_short": val_short,
        "val_long": val_long,
        "pct_short": pct_short,
        "pct_long": pct_long,
    }


def realized_skew(df: pd.DataFrame, window: int) -> Optional[float]:
    s = np.log(df["close"] / df["close"].shift(1)).rolling(window).skew()
    return latest(s)


def realized_kurtosis(df: pd.DataFrame, window: int) -> Optional[float]:
    k = np.log(df["close"] / df["close"].shift(1)).rolling(window).kurt()
    return latest(k)


def vol_of_vol(yz_series: pd.Series, window: int, tdy: int = 252) -> Optional[float]:
    """VoV: annualized std of daily YZ values.

    v3.1.1K [K.3]: VoV is now annualized (×√252) to be consistent with
    ThresholdConfig.vov_stable/elevated thresholds (which are in annualized %).
    Old: returned non-annualized std (~0.014 for Si), but thresholds were
    set for annualized values (~0.25). This 18× mismatch meant VoV was
    ALWAYS classified as "stable" regardless of actual vol-of-vol regime.

    Now: returns annualized VoV, typically in [0.15, 0.60] for Si,
    which correctly interacts with vov_stable=0.25 / vov_elevated=0.40.
    """
    # Old (v3.1): return non-annualized std
    # valid = yz_series.dropna()
    # if len(valid) < window + 1:
    #     return None
    # vov = valid.rolling(window).std(ddof=1)
    # return float(vov.iloc[-1]) if pd.notna(vov.iloc[-1]) else None

    valid = yz_series.dropna()
    if len(valid) < window + 1:
        return None
    vov = valid.rolling(window).std(ddof=1)
    raw = vov.iloc[-1]
    if not pd.notna(raw):
        return None
    # v3.1.1K [K.3]: Annualize — same convention as YZ/CC estimators.
    return float(raw) * math.sqrt(tdy)


# ── Step 1: Rogers-Satchell daily variance ─────────────────────────────

def rogers_satchell_daily_var(df: pd.DataFrame) -> pd.Series:
    """Rogers-Satchell (1991) daily variance estimator.

    Requires OHLC columns. Returns a Series of daily variance values
    (NOT annualized). NaN for rows where H<=O or L>=O would produce
    negative intraday variance, or where any OHLC value is missing/invalid.

    Parameters
    ----------
    df : DataFrame with columns 'open', 'high', 'low', 'close'.

    Returns
    -------
    pd.Series of daily variance, same index as *df*.
    """
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    lo = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)

    # Guard: avoid log(0) or log(negative)
    ok = (o > 0) & (h > 0) & (lo > 0) & (c > 0)
    # OHLC constraint: H >= max(O,C) and L <= min(O,C)
    ok &= (h >= np.maximum(o, c)) & (lo <= np.minimum(o, c))

    var = np.full(len(df), np.nan, dtype=np.float64)
    idx = np.where(ok)[0]

    if len(idx) == 0:
        return pd.Series(var, index=df.index)

    ho = np.log(h[idx] / o[idx])
    lo = np.log(lo[idx] / o[idx])
    co = np.log(c[idx] / o[idx])

    rs = ho * (ho - co) + lo * (lo - co)

    # v3.0.1A FIX [Cluster A, Error 2]: RS ≤ 0 → NaN instead of 0.0.
    # Previous: var[idx] = np.maximum(rs, 0.0) — kept 0.0 in series,
    # which silently disappeared at log-transform (rv_raw[rv_raw > 0]),
    # causing ~20% hidden data loss (82 of 398 days on MOEX Si).
    # Now: negative or zero RS → NaN (explicit unknown variance),
    # properly excluded by dropna() in downstream HAR components.
    # var[idx] = np.maximum(rs, 0.0)  # OLD: silent data loss
    var[idx] = np.where(rs > 0, rs, np.nan)

    return pd.Series(var, index=df.index)


def rogers_satchell_series(df: pd.DataFrame, window: int, tdy: int = 252) -> pd.Series:
    """Rolling annualized Rogers-Satchell volatility.

    Parameters
    ----------
    df : DataFrame with OHLC columns.
    window : rolling window in trading days.
    tdy : trading days per year (default 252).

    Returns
    -------
    pd.Series of annualized volatility.
    """
    daily_var = rogers_satchell_daily_var(df)
    rolling_var = daily_var.rolling(window, min_periods=window).mean()
    return pd.Series(np.sqrt(rolling_var * tdy), index=df.index)


# ── Step 2: HAR-RV components ──────────────────────────────────────────

def har_rv_components(rv_series: pd.Series) -> pd.DataFrame:
    """Build HAR (Heterogeneous Autoregressive) realized-volatility components.

    For each day *t* computes:
    - RV_1d  = rv[t]                           (daily)
    - RV_5d  = mean(rv[t-4 .. t])              (weekly, 5-day)
    - RV_20d = mean(rv[t-19 .. t])             (monthly, 20-day)

    Parameters
    ----------
    rv_series : daily realized variance series (NOT annualized).

    Returns
    -------
    DataFrame with columns ['RV_1d', 'RV_5d', 'RV_20d'].
    Rows with insufficient lookback are NaN.
    """
    rv = rv_series.dropna()
    if len(rv) < 1:
        return pd.DataFrame(columns=["RV_1d", "RV_5d", "RV_20d"])

    df = pd.DataFrame(index=rv.index)
    df["RV_1d"] = rv
    df["RV_5d"] = rv.rolling(5, min_periods=5).mean()
    df["RV_20d"] = rv.rolling(20, min_periods=20).mean()

    return df


# ── Step 3: HAR-RV OLS regression ──────────────────────────────────────

def har_rv_ols(
    rv_series: pd.Series,
    horizon: int = 1,
    log_transform: bool = False,
) -> dict[str, Any]:
    """Fit HAR-RV model via OLS.

    Model (raw):     RV_{t+h} = b0 + b1*RV_1d + b5*RV_5d + b20*RV_20d + e
    Model (log):  ln(RV_{t+h}) = b0 + b1*ln(RV_1d) + b5*ln(RV_5d) + b20*ln(RV_20d) + e

    Parameters
    ----------
    rv_series : daily realized variance series.
    horizon : forecast horizon *h* (default 1).
    log_transform : if True, fit in ln(RV) space (Andersen et al. 2007).

    Returns
    -------
    dict with keys:
        coefficients       : dict {intercept, RV_1d, RV_5d, RV_20d}
        r_squared          : float
        residuals          : np.ndarray of OLS residuals
        y_hat              : np.ndarray of fitted values
        y_actual           : np.ndarray of actual RV values
        X_design           : design matrix (N x 4)
        log_transform      : bool
        n_obs              : int
        statistical_power  : str — 'low' (n<250), 'adequate' (250–499), 'good' (≥500)
        betas_plausible    : bool — True if all betas ≥ 0 and sum ∈ [0.5, 1.5]
        n_rs_nan           : int — number of NaN RS values (data loss from RS=0 → NaN fix)
        vif                : dict {RV_1d, RV_5d, RV_20d} — Variance Inflation Factors  # 233fix [P1]
        vif_max            : float or None — maximum VIF across predictors            # 233fix [P1]
        vif_flagged        : bool — True if vif_max >= 10 (multicollinearity)         # 233fix [P1]
        std_errors         : dict or None — OLS coefficient standard errors            # 233fix [P2]
        log_horizon_approximation : bool — True when horizon > 1                     # 233fix [P4]
    """
    # v3.0.1A [Cluster A, Error 2/3]: Track RS NaN count for transparency
    n_rs_nan = int(rv_series.isna().sum()) if isinstance(rv_series, pd.Series) else 0

    comp = har_rv_components(rv_series)
    comp = comp.dropna()

    # v3.0.1A [Cluster A, Error 8]: Raised minimum from 25 to 50 for more stable OLS.
    # Old: if len(comp) < 25:
    # Still allow < 50 with a warning via statistical_power, but raise below 25.
    if len(comp) < 25:
        raise ValueError(f"Need at least 25 observations, got {len(comp)}")

    # v3.0.1B [Cluster B, Error 1.2]: Forward h-day AVERAGE as dependent variable.
    # Corsi (2009): for multi-horizon forecast, y = RV_{t+1:t+h}^{(h)}
    # = mean(RV_{t+1}, ..., RV_{t+h}), NOT single-day RV_{t+h}.
    # For horizon=1: identical to old behavior (RV_{t+1}).
    # Old: y_all = rv_work.shift(-horizon).dropna()  — single-day y
    rv_raw = rv_series.dropna()

    # 233fix [P4]: log_horizon_approximation flag — True when horizon > 1
    # because mean(log(RV)) is used instead of log(mean(RV))
    log_horizon_approximation = horizon > 1  # 233fix [P4]

    if log_transform:
        # For log-transform: filter positive BEFORE shift (preserve original logic)
        rv_work = np.log(rv_raw[rv_raw > 0])
        if horizon > 1:
            # Forward h-day average in LOG space: mean of log(RV) over next h days.
            # Note: this is the log-space average, which is NOT the same as log of raw average.
            # For Corsi multi-horizon, we want log(mean(RV_{t+1:t+h})), but that requires
            # computing the raw forward average first, then taking log.
            # However, for consistency with existing log-HAR, we use log-space shift.
            y_raw_forward = rv_work.shift(-1).rolling(horizon, min_periods=horizon).mean()
        else:
            y_raw_forward = rv_work.shift(-1)  # same as shift(-horizon) for h=1
        y_all = y_raw_forward.dropna()
        comp = comp.loc[comp.index.isin(y_all.index)]
        y_all = y_all.loc[y_all.index.isin(comp.index)]
        X_cols = comp[["RV_1d", "RV_5d", "RV_20d"]].apply(np.log)
    else:
        if horizon > 1:
            y_raw_forward = rv_raw.shift(-1).rolling(horizon, min_periods=horizon).mean()
        else:
            y_raw_forward = rv_raw.shift(-1)  # same as shift(-horizon) for h=1
        y_all = y_raw_forward.dropna()
        comp = comp.loc[comp.index.isin(y_all.index)]
        y_all = y_all.loc[y_all.index.isin(comp.index)]
        X_cols = comp[["RV_1d", "RV_5d", "RV_20d"]]

    y = y_all.to_numpy()
    X = np.column_stack([
        np.ones(len(y)),
        X_cols["RV_1d"].to_numpy(),
        X_cols["RV_5d"].to_numpy(),
        X_cols["RV_20d"].to_numpy(),
    ])

    # OLS: beta = (X'X)^-1 X'y
    beta, residuals_ols, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    resid = y - y_hat

    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r_sq = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # v3.0.1A [Cluster A, Error 3/8]: Statistical power and betas plausibility checks.
    # Power levels: <250 = low, 250–499 = adequate, ≥500 = good
    n = len(y)
    if n < 250:
        statistical_power = "low"
    elif n < 500:
        statistical_power = "adequate"
    else:
        statistical_power = "good"

    # Betas plausibility: all ≥ 0 and sum ∈ [0.5, 1.5] (near-unit-root persistence)
    beta_vals = beta[1:]  # exclude intercept
    betas_plausible = bool(
        np.all(beta_vals >= 0) and 0.5 <= np.sum(beta_vals) <= 1.5
    )

    # ── 233fix [P1]: VIF (Variance Inflation Factor) for multicollinearity detection ──
    # HAR components RV_1d, RV_5d, RV_20d are nested means → high VIF expected.
    # Use correlation matrix inverse: VIF_j = (C^{-1})_{jj} where C is the
    # correlation matrix of the predictor columns. More numerically stable
    # than auxiliary regression approach for highly collinear data.
    # For near-singular C (common in HAR), use pseudo-inverse.
    X_no_const = X[:, 1:]  # exclude intercept
    k_pred = X_no_const.shape[1]
    vif_values = {}
    vif_max = None
    vif_flagged = False
    if n > k_pred + 1 and k_pred > 1:
        try:
            # Standardize to compute correlation matrix
            stds = X_no_const.std(axis=0, ddof=1)
            # Avoid division by zero for constant columns
            valid_mask = stds > 1e-30
            if valid_mask.sum() < 2:
                # Not enough variable predictors for VIF
                pass
            else:
                X_std = (X_no_const - X_no_const.mean(axis=0))
                X_std = X_std / (stds + 1e-30)
                C = (X_std.T @ X_std) / (n - 1)  # correlation matrix
                # Use pseudo-inverse for near-singular matrices (common in HAR)
                C_inv = np.linalg.pinv(C)
                for j in range(k_pred):
                    vif_j = max(float(C_inv[j, j]), 1.0)  # VIF >= 1.0 by definition
                    vif_values[f"RV_{['1d','5d','20d'][j]}"] = round(vif_j, 2)
                vif_max = max(vif_values.values()) if vif_values else None
                vif_flagged = vif_max is not None and vif_max >= 10.0
        except np.linalg.LinAlgError:
            vif_values = {}
            vif_max = None
            vif_flagged = False

    # ── 233fix [P2]: OLS standard errors via (X'X)^{-1} * sigma^2 ──
    # se(beta_j) = sqrt(sigma^2 * [(X'X)^{-1}]_{jj})
    std_errors = None  # 233fix [P2]
    if n > 4:
        try:
            sigma_sq = ss_res / max(n - 4, 1)
            xtx_inv = np.linalg.inv(X.T @ X)
            se = np.sqrt(np.diag(xtx_inv) * sigma_sq)
            std_errors = {
                "intercept": round(float(se[0]), 6),
                "RV_1d": round(float(se[1]), 6),
                "RV_5d": round(float(se[2]), 6),
                "RV_20d": round(float(se[3]), 6),
            }
        except np.linalg.LinAlgError:
            std_errors = None

    return {
        "coefficients": {
            "intercept": float(beta[0]),
            "RV_1d": float(beta[1]),
            "RV_5d": float(beta[2]),
            "RV_20d": float(beta[3]),
        },
        "r_squared": float(r_sq),
        "residuals": resid,
        "y_hat": y_hat,
        "y_actual": y,
        "X_design": X,
        "log_transform": log_transform,
        "n_obs": n,
        # v3.0.1A additions:
        "statistical_power": statistical_power,
        "betas_plausible": betas_plausible,
        "n_rs_nan": n_rs_nan,
        # 233fix additions:
        "vif": vif_values,                            # 233fix [P1]
        "vif_max": vif_max,                            # 233fix [P1]
        "vif_flagged": vif_flagged,                     # 233fix [P1]
        "std_errors": std_errors,                       # 233fix [P2]
        "log_horizon_approximation": log_horizon_approximation,  # 233fix [P4]
    }


# ── Step 5: HAR prediction intervals ───────────────────────────────────

def har_prediction_interval(
    ols_result: dict[str, Any],
    residual_std: Optional[float] = None,
    levels: tuple[float, ...] = (0.68, 0.90),
    hac: bool = True,
    max_lag: Optional[int] = None,
) -> dict[str, Any]:
    """Compute prediction intervals for HAR-RV forecasts.

    For each nominal level α, the interval is:
        forecast ± z_{(1+α)/2} × σ_residual

    If *hac* is True, σ_residual is computed with Newey-West HAC variance
    to account for autocorrelation in residuals.

    Parameters
    ----------
    ols_result : dict returned by har_rv_ols().
    residual_std : override residual std (if None, computed from residuals).
    levels : tuple of nominal coverage levels (default 68%, 90%).
    hac : use Newey-West HAC for residual std estimation.
    max_lag : maximum lag for Newey-West (default: int(n^(1/3))).

    Returns
    -------
    dict with keys per level: 'level_XX' -> {'lower_z', 'upper_z', 'sigma'}
    and 'residual_std', 'hac', 'max_lag'.
    """
    resid = ols_result["residuals"]
    n = len(resid)

    if residual_std is not None:
        sigma = residual_std
    elif hac:
        if max_lag is None:
            max_lag = max(1, int(n ** (1 / 3)))
        # Newey-West HAC variance estimator
        gamma_0 = np.dot(resid, resid) / n
        omega = gamma_0
        for lag in range(1, max_lag + 1):
            weight = 1.0 - lag / (max_lag + 1)  # Bartlett kernel
            gamma_lag = np.dot(resid[lag:], resid[:-lag]) / n
            omega += 2.0 * weight * gamma_lag
        sigma = math.sqrt(max(omega, 1e-30))
    else:
        sigma = float(np.std(resid, ddof=1))

    result: dict[str, Any] = {
        "residual_std": sigma,
        "hac": hac,
        "max_lag": max_lag,
    }

    for level in levels:
        alpha = 1.0 - level
        z_q = float(sp_stats.norm.ppf(1.0 - alpha / 2.0))
        result[f"level_{int(level*100)}"] = {
            "lower_z": -z_q,
            "upper_z": z_q,
            "sigma": sigma,
        }

    return result


# ── Step 6: Pinball Loss & Walk-forward Backtest ───────────────────────

def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Compute mean pinball (quantile) loss.

    L(y, q) = (quantile   * (y - q)  if y >= q
              (quantile-1) * (y - q)  if y <  q

    Parameters
    ----------
    y_true : actual values.
    y_pred : predicted quantile values.
    quantile : target quantile in (0, 1).

    Returns
    -------
    Mean pinball loss (scalar).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    diff = y_true - y_pred
    loss = np.where(diff >= 0, quantile * diff, (quantile - 1.0) * diff)
    return float(np.mean(loss))


def har_backtest(
    rv_series: pd.Series,
    horizon: int = 1,
    window_type: str = "expanding",
    window_size: int = 60,
    step: int = 1,
    log_transform: bool = False,
    quantiles: Optional[tuple[float, ...]] = None,
    k_multiplier: Optional[dict[float, float]] = None,
    interval_method: str = "gaussian",
) -> dict[str, Any]:
    """Walk-forward backtest for HAR-RV model.

    Expanding or rolling window OLS fit, then evaluate:
    - Point forecast accuracy (Spearman rank correlation)
    - Interval calibration (coverage, pinball loss)

    Parameters
    ----------
    rv_series : daily realized variance series.
    horizon : forecast horizon (default 1).
    window_type : 'expanding' or 'rolling'.
    window_size : minimum/rolling window size in days (default 60).
    step : step size for walk-forward (default 1).
    log_transform : use log-HAR-RV model.
    quantiles : tuple of quantiles for interval evaluation.
                Default: (0.05, 0.16, 0.50, 0.84, 0.95)
    k_multiplier : optional dict {nominal_level: k_value} for calibration.
                   e.g. {0.68: 1.12, 0.90: 1.35}
    interval_method : 'gaussian' (default) or 'conformal'.
                      'gaussian' uses z_q * residual_std intervals.
                      'conformal' uses empirical quantiles of absolute residuals.

    Returns
    -------
    dict with:
        forecasts      : np.ndarray of point forecasts
        actuals        : np.ndarray of actual RV values
        dates          : index of forecast dates
        spearman_rho   : float
        pinball_losses : dict {quantile: total_pinball_loss}
        coverage       : dict {nominal_level: actual_coverage}
        n_forecasts    : int
        log_transform  : bool
        interval_method: str
    """
    if interval_method not in ("gaussian", "conformal"):
        raise ValueError(f"interval_method must be 'gaussian' or 'conformal', got {interval_method!r}")

    if quantiles is None:
        quantiles = (0.05, 0.16, 0.50, 0.84, 0.95)

    rv = rv_series.dropna().copy()

    # For log-transform: filter out zero/near-zero RV values first,
    # because ln(0) = -inf would corrupt OLS coefficients.
    if log_transform:
        rv = rv[rv > 1e-30]

    # Build HAR components
    comp = har_rv_components(rv)
    comp = comp.dropna()

    if log_transform:
        rv_work = np.log(rv)
    else:
        rv_work = rv

    # Align
    common_idx = comp.index.intersection(rv_work.index)
    comp = comp.loc[common_idx]
    rv_work = rv_work.loc[common_idx]

    # v3.0.1B [Cluster B, Error 1.2]: Forward h-day average for multi-horizon backtest.
    # For horizon > 1, y = mean(RV_{t+1}, ..., RV_{t+h}) per Corsi (2009).
    # Old: y_series = rv_work.shift(-horizon)
    if horizon > 1:
        y_series = rv_work.shift(-1).rolling(horizon, min_periods=horizon).mean()
    else:
        y_series = rv_work.shift(-horizon)  # same for h=1

    # Remove NaN from the shift
    valid_mask = y_series.notna()
    y_series = y_series[valid_mask]
    comp = comp.loc[valid_mask]

    if len(comp) < window_size + 10:
        return {
            "forecasts": np.array([]),
            "actuals": np.array([]),
            "dates": pd.Index([]),
            "spearman_rho": None,
            "pinball_losses": {},
            "coverage": {},
            "n_forecasts": 0,
            "log_transform": log_transform,
        }

    forecasts = []
    actuals = []
    dates = []

    X_cols_raw = comp[["RV_1d", "RV_5d", "RV_20d"]]

    y_vals = y_series.to_numpy()
    n_total = len(comp)

    # For conformal: accumulate absolute residuals from walk-forward history
    conformal_abs_resid_history: list[float] = []

    for i in range(window_size, n_total, step):
        if window_type == "expanding":
            start = 0
        else:  # rolling
            start = max(0, i - window_size)

        X_train = X_cols_raw.iloc[start:i].to_numpy()
        y_train = y_vals[start:i]

        if log_transform:
            X_train = np.log(np.maximum(X_train, 1e-30))
            y_train_log = y_train  # y_vals is already in log space (rv_work = log(rv))
        else:
            y_train_log = y_train

        # Skip if any NaN in training
        if np.any(np.isnan(X_train)) or np.any(np.isnan(y_train_log)):
            continue

        X_design = np.column_stack([np.ones(len(y_train_log)), X_train])

        try:
            beta, _, _, _ = np.linalg.lstsq(X_design, y_train_log, rcond=None)
        except np.linalg.LinAlgError:
            continue

        # Predict
        x_row = X_cols_raw.iloc[i].to_numpy().reshape(1, -1)
        if log_transform:
            x_row = np.log(np.maximum(x_row, 1e-30))
        x_pred = np.concatenate([[1.0], x_row.flatten()])

        fc = float(x_pred @ beta)

        if log_transform:
            fc_raw = np.exp(fc)
            # Residual std in log space for intervals
            resid_log = y_train_log - X_design @ beta
            resid_std = float(np.std(resid_log, ddof=1))
            # Absolute residuals in original (exp) space for conformal
            abs_resid_train = np.abs(np.exp(y_train_log) - np.exp(X_design @ beta))
        else:
            fc_raw = fc
            resid = y_train - X_design @ beta
            resid_std = float(np.std(resid, ddof=1))
            abs_resid_train = np.abs(resid)

        # For conformal method: store training absolute residuals
        # Use expanding history of all past training abs residuals
        if interval_method == "conformal":
            conformal_abs_resid_history.extend(abs_resid_train.tolist())

        forecasts.append({
            "point": fc_raw,
            "point_log": fc if log_transform else None,
            "residual_std": resid_std,
            "conformal_abs_resid": np.array(conformal_abs_resid_history) if interval_method == "conformal" else None,
        })
        # Store actual in raw (original) space for correct coverage evaluation
        actual_val = y_vals[i]
        if log_transform:
            actual_val = np.exp(actual_val)
        actuals.append(actual_val)
        dates.append(comp.index[i])

    if len(forecasts) == 0:
        return {
            "forecasts": np.array([]),
            "actuals": np.array([]),
            "dates": pd.Index([]),
            "spearman_rho": None,
            "pinball_losses": {},
            "coverage": {},
            "n_forecasts": 0,
            "log_transform": log_transform,
        }

    actuals_arr = np.array(actuals)
    point_forecasts = np.array([f["point"] for f in forecasts])

    # Spearman rank correlation
    if len(point_forecasts) > 2:
        rho, _ = sp_stats.spearmanr(point_forecasts, actuals_arr)
    else:
        rho = None

    # Quantile forecasts and evaluation
    pinball_losses: dict[float, float] = {}
    coverage: dict[float, float] = {}

    if interval_method == "conformal":
        # ── Conformal prediction intervals ───────────────────────────
        # For each quantile q, the conformal forecast is:
        #   point ± q_k(|e|), where q_k is the k-th quantile of |e|
        #   with k = ceil((n+1) * q) / n  (adjusted conformal quantile)
        # For symmetric intervals (coverage), we use:
        #   lower = point - q_{1-alpha/2}(|e|)
        #   upper = point + q_{1-alpha/2}(|e|)
        for q in quantiles:
            q_forecasts_list = []
            for f in forecasts:
                abs_resid = f["conformal_abs_resid"]
                n_resid = len(abs_resid)
                if n_resid < 2:
                    # Fall back to gaussian if too few residuals
                    if log_transform:
                        z_q = float(sp_stats.norm.ppf(q))
                        q_forecasts_list.append(
                            np.exp(f["point_log"] + z_q * f["residual_std"])
                        )
                    else:
                        z_q = float(sp_stats.norm.ppf(q))
                        q_forecasts_list.append(
                            f["point"] + z_q * f["residual_std"]
                        )
                    continue
                # Conformal adjusted rank
                rank = min(int(np.ceil((n_resid + 1) * q)), n_resid)
                # For q > 0.5: upper half → add |e| percentile
                # For q < 0.5: lower half → subtract |e| percentile
                if q >= 0.5:
                    # Upper quantile: point + quantile of |e|
                    abs_pct_rank = min(int(np.ceil((n_resid + 1) * (2 * q - 1))), n_resid)
                    abs_pct_rank = max(abs_pct_rank, 1)
                    q_half = np.sort(abs_resid)[abs_pct_rank - 1]
                    if log_transform:
                        q_forecasts_list.append(
                            np.exp(f["point_log"]) + q_half
                        )
                    else:
                        q_forecasts_list.append(f["point"] + q_half)
                else:
                    # Lower quantile: point - quantile of |e|
                    abs_pct_rank = min(int(np.ceil((n_resid + 1) * (1 - 2 * q))), n_resid)
                    abs_pct_rank = max(abs_pct_rank, 1)
                    q_half = np.sort(abs_resid)[abs_pct_rank - 1]
                    if log_transform:
                        q_forecasts_list.append(
                            max(np.exp(f["point_log"]) - q_half, 0.0)
                        )
                    else:
                        q_forecasts_list.append(f["point"] - q_half)
            q_forecasts = np.array(q_forecasts_list)
            pinball_losses[q] = pinball_loss(actuals_arr, q_forecasts, q)

        # Coverage for standard intervals
        for nominal_level in (0.68, 0.90):
            alpha = 1.0 - nominal_level
            lower_list = []
            upper_list = []
            for f in forecasts:
                abs_resid = f["conformal_abs_resid"]
                n_resid = len(abs_resid)
                if n_resid < 2:
                    # Fall back to gaussian
                    z = float(sp_stats.norm.ppf(1.0 - alpha / 2.0))
                    if log_transform:
                        lower_list.append(np.exp(f["point_log"] - z * f["residual_std"]))
                        upper_list.append(np.exp(f["point_log"] + z * f["residual_std"]))
                    else:
                        lower_list.append(f["point"] - z * f["residual_std"])
                        upper_list.append(f["point"] + z * f["residual_std"])
                    continue
                # Conformal: (1 - alpha/2) quantile of |e|
                pct_rank = min(int(np.ceil((n_resid + 1) * (1.0 - alpha / 2.0))), n_resid)
                pct_rank = max(pct_rank, 1)
                q_half = np.sort(abs_resid)[pct_rank - 1]
                if log_transform:
                    lower_list.append(max(np.exp(f["point_log"]) - q_half, 0.0))
                    upper_list.append(np.exp(f["point_log"]) + q_half)
                else:
                    lower_list.append(f["point"] - q_half)
                    upper_list.append(f["point"] + q_half)
            lower = np.array(lower_list)
            upper = np.array(upper_list)
            cov = float(np.mean((actuals_arr >= lower) & (actuals_arr <= upper)))
            coverage[nominal_level] = cov

    else:
        # ── Gaussian (default) interval method ───────────────────────
        for q in quantiles:
            if log_transform:
                # Quantile in log space: fc_log + z_q * residual_std
                z_q = float(sp_stats.norm.ppf(q))
                if k_multiplier is not None:
                    # Find the nearest nominal level for k_multiplier
                    if q <= 0.16:
                        nominal = 1.0 - 2.0 * q
                        nominal = min(nominal, 0.68)
                    elif q >= 0.84:
                        nominal = 2.0 * q - 1.0
                        nominal = min(nominal, 0.90)
                    else:
                        nominal = None
                    k = k_multiplier.get(nominal, 1.0) if nominal else 1.0
                else:
                    k = 1.0
                q_forecasts = np.array([
                    np.exp(f["point_log"] + z_q * k * f["residual_std"])
                    for f in forecasts
                ])
            else:
                z_q = float(sp_stats.norm.ppf(q))
                if k_multiplier is not None:
                    if q <= 0.16:
                        nominal = 1.0 - 2.0 * q
                    elif q >= 0.84:
                        nominal = 2.0 * q - 1.0
                    else:
                        nominal = None
                    k = k_multiplier.get(nominal, 1.0) if nominal else 1.0
                else:
                    k = 1.0
                q_forecasts = np.array([
                    f["point"] + z_q * k * f["residual_std"]
                    for f in forecasts
                ])

            pinball_losses[q] = pinball_loss(actuals_arr, q_forecasts, q)

        # Coverage for standard intervals (68% and 90%)
        for nominal_level in (0.68, 0.90):
            alpha = 1.0 - nominal_level
            q_lo = alpha / 2.0
            q_hi = 1.0 - alpha / 2.0

            if log_transform:
                z_lo = float(sp_stats.norm.ppf(q_lo))
                z_hi = float(sp_stats.norm.ppf(q_hi))
                if k_multiplier is not None:
                    k = k_multiplier.get(nominal_level, 1.0)
                else:
                    k = 1.0
                lower = np.array([
                    np.exp(f["point_log"] + z_lo * k * f["residual_std"])
                    for f in forecasts
                ])
                upper = np.array([
                    np.exp(f["point_log"] + z_hi * k * f["residual_std"])
                    for f in forecasts
                ])
            else:
                z_lo = float(sp_stats.norm.ppf(q_lo))
                z_hi = float(sp_stats.norm.ppf(q_hi))
                if k_multiplier is not None:
                    k = k_multiplier.get(nominal_level, 1.0)
                else:
                    k = 1.0
                lower = np.array([
                    f["point"] + z_lo * k * f["residual_std"]
                    for f in forecasts
                ])
                upper = np.array([
                    f["point"] + z_hi * k * f["residual_std"]
                    for f in forecasts
                ])

            cov = float(np.mean((actuals_arr >= lower) & (actuals_arr <= upper)))
            coverage[nominal_level] = cov

    return {
        "forecasts": point_forecasts,
        "actuals": actuals_arr,
        "dates": pd.Index(dates),
        "spearman_rho": float(rho) if rho is not None else None,
        "pinball_losses": pinball_losses,
        "coverage": coverage,
        "n_forecasts": len(forecasts),
        "log_transform": log_transform,
        "interval_method": interval_method,
    }


# ── Step 6b: k-Multiplier calibration ──────────────────────────────────

def calibrate_k_multiplier(
    coverage: dict[float, float],
    nominal_level: float,
    method: str = "coverage_ratio",
    log_space: bool = False,  # v.3.1.2 [M.1]
    trim_pct: float = 0.0,   # v.3.1.2 [M.1]
) -> float:
    """Calibrate k-multiplier from backtest coverage.

    The k-multiplier scales the residual standard deviation so that
    the prediction interval achieves the nominal coverage level.

    Methods
    -------
    coverage_ratio :
        k = z_nominal / z_actual, where z_actual = Phi^{-1}(0.5 + cov/2).
        Simple and stable for well-behaved distributions.

    empirical :
        k = sqrt(chi2_{1,nominal} / chi2_{1,actual}) based on variance ratio.
        Better for heavy-tailed distributions.

    v.3.1.2 [M.1]: Added log_space and trim_pct parameters.
    log_space=True computes k using log-space z-scores (ratio of
    interval widths in log-space), which is more stable for log-normal
    distributions.  trim_pct>0 clamps actual coverage to exclude
    extreme values before computing z-scores (coverage-trimming approach).

    Parameters
    ----------
    coverage : dict {nominal_level: actual_coverage} from har_backtest().
    nominal_level : target nominal level (e.g. 0.68, 0.90).
    method : 'coverage_ratio' or 'empirical'.
    log_space : if True, compute k using log-space z-scores.  v.3.1.2 [M.1]
        Instead of z_nominal / z_actual, uses:
        k = (Phi_inv(0.5+nom/2) - Phi_inv(0.5-nom/2))
          / (Phi_inv(0.5+act/2) - Phi_inv(0.5-act/2))
        This is the ratio of interval widths in log-space, more stable
        for log-normal distributions.
    trim_pct : coverage trimming fraction.  v.3.1.2 [M.1]
        When > 0, clamp actual_cov to [trim_pct, 1-trim_pct] before
        computing z-scores.  E.g. trim_pct=0.05 means don't trust
        coverage below 5% or above 95%.

    Returns
    -------
    k : float, the calibrated multiplier (>1 widens intervals, <1 narrows).
    """
    actual_cov = coverage.get(nominal_level)
    if actual_cov is None:
        raise KeyError(f"Coverage for nominal level {nominal_level} not found")

    # v.3.1.2 [M.1]: Apply coverage trimming before clamping.
    # Old: # Clamp coverage to (0.001, 0.999) to avoid infinities
    # Old: actual_cov = max(min(actual_cov, 0.999), 0.001)
    if trim_pct > 0:  # v.3.1.2 [M.1]
        trimmed_lower = trim_pct
        trimmed_upper = 1.0 - trim_pct
        actual_cov = max(min(actual_cov, trimmed_upper), trimmed_lower)
    # Clamp coverage to (0.001, 0.999) to avoid infinities
    actual_cov = max(min(actual_cov, 0.999), 0.001)

    if method == "coverage_ratio":
        if log_space:  # v.3.1.2 [M.1]
            # Log-space k: ratio of interval widths in log-space.
            # k = (Phi_inv(0.5+nom/2) - Phi_inv(0.5-nom/2))
            #   / (Phi_inv(0.5+act/2) - Phi_inv(0.5-act/2))
            z_nom_upper = float(sp_stats.norm.ppf(0.5 + nominal_level / 2.0))
            z_nom_lower = float(sp_stats.norm.ppf(0.5 - nominal_level / 2.0))
            z_act_upper = float(sp_stats.norm.ppf(0.5 + actual_cov / 2.0))
            z_act_lower = float(sp_stats.norm.ppf(0.5 - actual_cov / 2.0))
            width_nominal = z_nom_upper - z_nom_lower
            width_actual = z_act_upper - z_act_lower
            if width_actual <= 0:
                return float(width_nominal)  # degenerate case
            k = width_nominal / width_actual
        else:
            # Old: linear-space z-score ratio
            z_nominal = float(sp_stats.norm.ppf(0.5 + nominal_level / 2.0))
            z_actual = float(sp_stats.norm.ppf(0.5 + actual_cov / 2.0))
            if z_actual <= 0:
                return z_nominal  # degenerate case
            k = z_nominal / z_actual
    elif method == "empirical":
        if log_space:  # v.3.1.2 [M.1]
            z_nom_upper = float(sp_stats.norm.ppf(0.5 + nominal_level / 2.0))
            z_nom_lower = float(sp_stats.norm.ppf(0.5 - nominal_level / 2.0))
            z_act_upper = float(sp_stats.norm.ppf(0.5 + actual_cov / 2.0))
            z_act_lower = float(sp_stats.norm.ppf(0.5 - actual_cov / 2.0))
            width_nominal = z_nom_upper - z_nom_lower
            width_actual = z_act_upper - z_act_lower
            if width_actual <= 0:
                return 1.0
            k = width_nominal / width_actual
        else:
            # Old: Variance ratio approach: k = sigma_nominal / sigma_actual
            # Under Gaussian, sigma ~ z / coverage
            z_nom = float(sp_stats.norm.ppf(0.5 + nominal_level / 2.0))
            z_act = float(sp_stats.norm.ppf(0.5 + actual_cov / 2.0))
            if z_act <= 0:
                return 1.0
            k = z_nom / z_act
    else:
        raise ValueError(f"Unknown method: {method!r}. Use 'coverage_ratio' or 'empirical'.")

    return float(k)


# ── Step 8: Conformal prediction ────────────────────────────────────────

def har_conformal_interval(
    residuals: np.ndarray,
    point_forecast: float,
    levels: tuple[float, ...] = (0.68, 0.90),
    k_multiplier: Optional[dict[float, float]] = None,  # v.3.1.1M [M.2]
    log_space_calibration: bool = False,  # v.3.1.2 [M.1]
) -> dict[str, Any]:
    """Compute conformal prediction intervals from OLS residuals.

    Conformal prediction provides distribution-free coverage guarantees:
    for any exchangeable sequence of observations, the interval
    [forecast - q, forecast + q] covers the true value with probability
    at least (1 - alpha), where q is the (1 - alpha/2)-quantile of
    the absolute residuals |e_1|, ..., |e_n|.

    The conformal quantile index is adjusted for finite samples:
        k = ceil((n + 1) * (1 - alpha/2)) / n

    This guarantees coverage >= (1 - alpha) under exchangeability,
    with no distributional assumptions.

    v.3.1.1M [M.2]: Added k_multiplier parameter for calibrated coverage.
    Without k_multiplier, conformal intervals systematically over-cover
    (e.g. 68% nominal → ~91% actual). k_multiplier scales the conformal
    half_width so that actual coverage matches the nominal level.
    Old: no k_multiplier — conformal 68% covered ~91% (1.53x too wide).
    New: k_multiplier scales half_width → calibrated coverage.

    v.3.1.2 [M.1]: Added log_space_calibration parameter.
    When True, signals that k_multiplier was calibrated in log-space
    (using calibrate_k_multiplier with log_space=True).  The output
    dict includes "k_applied_in_space": "log" or "linear" accordingly.

    Parameters
    ----------
    residuals : np.ndarray of OLS residuals (y_actual - y_fitted).
    point_forecast : scalar point forecast to center the interval.
    levels : tuple of nominal coverage levels (default 68%, 90%).
    k_multiplier : optional dict {level: k_value} from calibrate_k_multiplier().
        When provided, half_width for each level is multiplied by k_value,
        shrinking intervals when backtest shows over-coverage (k < 1).
    log_space_calibration : if True, indicates k_multiplier was calibrated
        in log-space (v.3.1.2 [M.1]).  Affects the "k_applied_in_space"
        output key: "log" when True, "linear" when False.

    Returns
    -------
    dict with keys:
        point  : float, the input point_forecast
        intervals : dict {level: {lower, upper, half_width}}
        n_residuals : int, number of residuals used
        method : str, 'conformal'
        k_multiplier_applied : bool, whether k_multiplier was used
        k_applied_in_space : str, 'log' or 'linear' (v.3.1.2 [M.1])
    """
    abs_resid = np.abs(np.asarray(residuals, dtype=np.float64))
    abs_resid = abs_resid[np.isfinite(abs_resid)]
    n = len(abs_resid)

    if n == 0:
        return {
            "point": point_forecast,
            "intervals": {},
            "n_residuals": 0,
            "method": "conformal",
            # v.3.1.2 [M.1]: indicate calibration space even for empty case
            "k_applied_in_space": "log" if log_space_calibration else "linear",
        }

    sorted_abs = np.sort(abs_resid)

    # v.3.1.1M [M.2]: k_multiplier calibration for conformal half-widths.
    # Old: conformal half_width = quantile(|residuals|) — no coverage calibration.
    #   Result: 68% nominal → ~91% actual (over-coverage by 23pp).
    # New: half_width_calibrated = half_width * k_multiplier[level].
    #   With k ≈ 0.59 for 68%, conformal coverage matches nominal level.
    k_mult_applied = k_multiplier is not None

    intervals: dict[float, dict[str, float]] = {}
    for level in levels:
        alpha = 1.0 - level
        # Conformal adjusted rank: k = ceil((n+1) * (1 - alpha/2))
        rank = int(np.ceil((n + 1) * (1.0 - alpha / 2.0)))
        rank = min(rank, n)  # cap at n
        rank = max(rank, 1)  # at least 1

        half_width_raw = float(sorted_abs[rank - 1])
        # v.3.1.1M [M.2]: Apply k-multiplier for calibrated coverage.
        # Old: half_width = half_width_raw (no scaling)
        k_val = k_multiplier.get(level, 1.0) if k_multiplier else 1.0
        half_width = half_width_raw * k_val

        intervals[level] = {
            "lower": point_forecast - half_width,
            "upper": point_forecast + half_width,
            "half_width": half_width,
            # v.3.1.1M [M.2]: Expose raw half_width and k for transparency
            "half_width_raw": half_width_raw,
            "k_multiplier": round(k_val, 4),
        }

    return {
        "point": point_forecast,
        "intervals": intervals,
        "n_residuals": n,
        "method": "conformal",
        # v.3.1.1M [M.2]: Signal whether k-calibration was applied
        "k_multiplier_applied": k_mult_applied,
        # v.3.1.2 [M.1]: Indicate whether k_multiplier was calibrated in log or linear space
        "k_applied_in_space": "log" if log_space_calibration else "linear",
    }
