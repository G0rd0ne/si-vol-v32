"""Quantile Regression for HAR-RV model: direct conditional quantile estimation.

Implements the quantile regression framework for the HAR (Heterogeneous
Autoregressive) realized-volatility model, following Koenker & Bassett (1978)
and the HAR-QR approach of Baur & Dimpfl (2018).

Model:
    Q_q(RV_{t+h}) = b0(q) + b1(q)*RV_1d + b5(q)*RV_5d + b20(q)*RV_20d

Each quantile q gets its own set of coefficients, estimated by minimising
the pinball (check) loss — no distributional assumptions required.

Key advantage over OLS + Gaussian PI: quantile regression directly models
the conditional quantiles, capturing asymmetry and heavy tails in the
RV distribution without assuming normality.

Functions
---------
har_quantile_regression : fit HAR-QR for one or more quantiles
har_quantile_forecast   : produce quantile forecasts from latest RV components
har_quantile_backtest   : walk-forward backtest with coverage & pinball loss
"""
from __future__ import annotations

"""v.3.2"""

from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.optimize import minimize

from si_vol.config import get_logger
from si_vol.estimators.volatility import har_rv_components, pinball_loss

__all__ = [
    "har_quantile_regression",
    "har_quantile_forecast",
    "har_quantile_backtest",
]

log = get_logger(__name__)


# ── Internal helpers ───────────────────────────────────────────────────

def _pinball_objective(beta: np.ndarray, X: np.ndarray, y: np.ndarray,
                       quantile: float) -> float:
    """Total pinball loss for coefficient vector *beta*.

    Parameters
    ----------
    beta : (k,) coefficient vector (intercept first).
    X : (n, k) design matrix.
    y : (n,) response vector.
    quantile : target quantile in (0, 1).

    Returns
    -------
    Total pinball loss (scalar).
    """
    q_pred = X @ beta
    diff = y - q_pred
    loss = np.where(diff >= 0, quantile * diff, (quantile - 1.0) * diff)
    return float(np.sum(loss))


def _pinball_gradient(beta: np.ndarray, X: np.ndarray, y: np.ndarray,
                      quantile: float) -> np.ndarray:
    """Gradient of total pinball loss w.r.t. *beta*.

    The pinball loss is piecewise linear, so the gradient is defined
    almost everywhere (except where y == X @ beta, a measure-zero set).

    Parameters
    ----------
    beta, X, y, quantile : same as _pinball_objective.

    Returns
    -------
    Gradient array of shape (k,).
    """
    q_pred = X @ beta
    diff = y - q_pred
    # weight_i = quantile if y_i >= q_pred_i, else (quantile - 1)
    weights = np.where(diff >= 0, quantile, quantile - 1.0)
    # d(loss)/d(beta) = -X^T @ weights
    return -X.T @ weights


# ── Public API ─────────────────────────────────────────────────────────

def har_quantile_regression(
    rv_series: pd.Series,
    quantiles: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95),
    horizon: int = 1,
    log_transform: bool = False,
    method: str = "lbfgs",
) -> dict[str, Any]:
    """Fit HAR quantile regression for one or more quantiles.

    Model (raw):
        Q_q(RV_{t+h}) = b0(q) + b1(q)*RV_1d + b5(q)*RV_5d + b20(q)*RV_20d

    Model (log):
        Q_q(ln RV_{t+h}) = b0(q) + b1(q)*ln RV_1d + b5(q)*ln RV_5d + b20(q)*ln RV_20d

    Coefficients are estimated by minimising the total pinball (check) loss
    using L-BFGS-B with analytical gradients, warm-started from the OLS
    solution for efficiency.

    Parameters
    ----------
    rv_series : daily realized variance series.
    quantiles : tuple of target quantiles in (0, 1).
    horizon : forecast horizon *h* (default 1).
    log_transform : if True, fit in ln(RV) space.
    method : optimisation method — 'lbfgs' (recommended) or 'simplex'.

    Returns
    -------
    dict with keys:
        coefficients : dict {quantile: {intercept, RV_1d, RV_5d, RV_20d}}
        pinball_loss  : dict {quantile: mean_pinball_loss}
        n_obs        : int
        quantiles    : tuple[float, ...]
        log_transform: bool
        X_design     : np.ndarray (n x 4) design matrix
        y_actual     : np.ndarray (n,) response vector
    """
    for q in quantiles:
        if not (0 < q < 1):
            raise ValueError(f"Quantile must be in (0, 1), got {q}")

    comp = har_rv_components(rv_series)
    comp = comp.dropna()

    if len(comp) < 25:
        raise ValueError(f"Need at least 25 observations, got {len(comp)}")

    # Build response y (shifted by horizon)
    rv_raw = rv_series.dropna()
    if log_transform:
        rv_work = np.log(rv_raw[rv_raw > 0])
        y_all = rv_work.shift(-horizon).dropna()
        comp = comp.loc[comp.index.isin(y_all.index)]
        y_all = y_all.loc[y_all.index.isin(comp.index)]
        X_cols = comp[["RV_1d", "RV_5d", "RV_20d"]].apply(np.log)
    else:
        y_all = rv_raw.shift(-horizon).dropna()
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

    # OLS warm-start: same starting point for all quantiles
    beta_ols, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

    coefficients: dict[float, dict[str, float]] = {}
    pinball_losses: dict[float, float] = {}
    prev_beta = beta_ols.copy()  # warm-start chain

    for q in quantiles:
        if method == "lbfgs":
            result = minimize(
                fun=_pinball_objective,
                x0=prev_beta,
                args=(X, y, q),
                method="L-BFGS-B",
                jac=_pinball_gradient,
                options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8},
            )
            beta_q = result.x
        elif method == "simplex":
            result = minimize(
                fun=_pinball_objective,
                x0=prev_beta,
                args=(X, y, q),
                method="Nelder-Mead",
                options={"maxiter": 10000, "xatol": 1e-10, "fatol": 1e-12},
            )
            beta_q = result.x
        else:
            raise ValueError(f"Unknown method: {method!r}. Use 'lbfgs' or 'simplex'.")

        # Warm-start next quantile from this solution
        prev_beta = beta_q.copy()

        coefficients[q] = {
            "intercept": float(beta_q[0]),
            "RV_1d": float(beta_q[1]),
            "RV_5d": float(beta_q[2]),
            "RV_20d": float(beta_q[3]),
        }

        # Mean pinball loss on training set
        q_pred = X @ beta_q
        pinball_losses[q] = float(pinball_loss(y, q_pred, q))

    return {
        "coefficients": coefficients,
        "pinball_loss": pinball_losses,
        "n_obs": len(y),
        "quantiles": quantiles,
        "log_transform": log_transform,
        "X_design": X,
        "y_actual": y,
    }


def har_quantile_forecast(
    qr_result: dict[str, Any],
    rv_series: pd.Series,
) -> dict[str, Any]:
    """Produce quantile forecasts from latest RV components.

    Uses the fitted quantile regression coefficients and the most recent
    HAR components (RV_1d, RV_5d, RV_20d) to produce one-step-ahead
    quantile forecasts.

    Parameters
    ----------
    qr_result : dict returned by har_quantile_regression().
    rv_series : daily realized variance series (used to extract latest components).

    Returns
    -------
    dict with keys:
        quantile_forecasts : dict {quantile: forecast_value}
        components         : dict with latest RV_1d, RV_5d, RV_20d
        log_transform      : bool
    """
    comp = har_rv_components(rv_series)
    comp = comp.dropna()

    if len(comp) == 0:
        return {
            "quantile_forecasts": {},
            "components": {},
            "log_transform": qr_result["log_transform"],
        }

    latest_row = comp.iloc[-1]
    rv_1d = float(latest_row["RV_1d"])
    rv_5d = float(latest_row["RV_5d"])
    rv_20d = float(latest_row["RV_20d"])

    if qr_result["log_transform"]:
        x_row = np.array([1.0, np.log(max(rv_1d, 1e-30)),
                          np.log(max(rv_5d, 1e-30)),
                          np.log(max(rv_20d, 1e-30))])
    else:
        x_row = np.array([1.0, rv_1d, rv_5d, rv_20d])

    quantile_forecasts: dict[float, float] = {}
    for q, coef in qr_result["coefficients"].items():
        beta_q = np.array([coef["intercept"], coef["RV_1d"],
                           coef["RV_5d"], coef["RV_20d"]])
        fc = float(x_row @ beta_q)
        if qr_result["log_transform"]:
            # 233fix [P3]: QR back-transform — exp(quantile_of_log) is only valid
            # for median. For non-median quantiles, this is an approximation.
            fc = np.exp(fc)  # approximation for q != 0.5
        quantile_forecasts[q] = fc

    return {
        "quantile_forecasts": quantile_forecasts,
        "components": {"RV_1d": rv_1d, "RV_5d": rv_5d, "RV_20d": rv_20d},
        "log_transform": qr_result["log_transform"],
        "log_back_transform_approx": qr_result["log_transform"],  # 233fix [P3]
    }


def har_quantile_backtest(
    rv_series: pd.Series,
    quantiles: tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95),
    horizon: int = 1,
    window_type: str = "expanding",
    window_size: int = 100,
    step: int = 1,
    log_transform: bool = False,
    method: str = "lbfgs",
) -> dict[str, Any]:
    """Walk-forward backtest for HAR quantile regression.

    For each walk-forward step:
    1. Fit HAR-QR on training window
    2. Produce quantile forecasts
    3. Record actual vs forecast for each quantile

    Then evaluate:
    - Coverage rate per quantile (for symmetric pairs)
    - Pinball loss per quantile
    - Monotonicity: quantile forecasts should be non-decreasing

    Parameters
    ----------
    rv_series : daily realized variance series.
    quantiles : tuple of target quantiles in (0, 1).
    horizon : forecast horizon (default 1).
    window_type : 'expanding' or 'rolling'.
    window_size : minimum/rolling window size (default 100).
    step : walk-forward step size (default 1).
    log_transform : use log-HAR-QR model.
    method : optimisation method ('lbfgs' or 'simplex').

    Returns
    -------
    dict with:
        quantile_forecasts : dict {quantile: np.ndarray of forecasts}
        actuals            : np.ndarray of actual RV values
        dates              : pd.Index of forecast dates
        pinball_losses     : dict {quantile: mean_pinball_loss}
        coverage           : dict {nominal_level: actual_coverage}
                           for 68% (q=0.16/0.84) and 90% (q=0.05/0.95)
        monotonicity_violations : float, fraction of steps with non-monotonic quantiles
        n_forecasts        : int
        log_transform      : bool
    """
    for q in quantiles:
        if not (0 < q < 1):
            raise ValueError(f"Quantile must be in (0, 1), got {q}")

    rv = rv_series.dropna().copy()

    # Build HAR components
    comp = har_rv_components(rv)
    comp = comp.dropna()

    if log_transform:
        rv_work = np.log(rv[rv > 0])
    else:
        rv_work = rv

    # Align
    common_idx = comp.index.intersection(rv_work.index)
    comp = comp.loc[common_idx]
    rv_work = rv_work.loc[common_idx]

    # Prepare y (shifted by horizon)
    y_series = rv_work.shift(-horizon)

    # Remove NaN from the shift
    valid_mask = y_series.notna()
    y_series = y_series[valid_mask]
    comp = comp.loc[valid_mask]

    if len(comp) < window_size + 10:
        empty_result: dict[str, Any] = {
            "quantile_forecasts": {q: np.array([]) for q in quantiles},
            "actuals": np.array([]),
            "dates": pd.Index([]),
            "pinball_losses": {q: float("nan") for q in quantiles},
            "coverage": {},
            "monotonicity_violations": float("nan"),
            "n_forecasts": 0,
            "log_transform": log_transform,
        }
        return empty_result

    X_cols = comp[["RV_1d", "RV_5d", "RV_20d"]]
    y_vals = y_series.to_numpy()
    n_total = len(comp)

    # Storage for forecasts
    all_q_forecasts: dict[float, list[float]] = {q: [] for q in quantiles}
    actuals: list[float] = []
    dates: list = []
    monotonicity_failures = 0

    for i in range(window_size, n_total, step):
        if window_type == "expanding":
            start = 0
        else:  # rolling
            start = max(0, i - window_size)

        X_train = X_cols.iloc[start:i].to_numpy()
        y_train = y_vals[start:i]

        if log_transform:
            X_train = np.log(np.maximum(X_train, 1e-30))
            y_train_log = np.log(np.maximum(y_train, 1e-30))
        else:
            y_train_log = y_train

        # Skip if any NaN in training
        if np.any(np.isnan(X_train)) or np.any(np.isnan(y_train_log)):
            continue

        X_design = np.column_stack([np.ones(len(y_train_log)), X_train])

        # OLS warm-start
        try:
            beta_ols, _, _, _ = np.linalg.lstsq(X_design, y_train_log, rcond=None)
        except np.linalg.LinAlgError:
            continue

        # Predict row
        x_row = X_cols.iloc[i].to_numpy().reshape(1, -1)
        if log_transform:
            x_row = np.log(np.maximum(x_row, 1e-30))
        x_pred = np.concatenate([[1.0], x_row.flatten()])

        # Fit QR for each quantile with warm-start chain
        q_forecasts_step: dict[float, float] = {}
        prev_beta = beta_ols.copy()

        fit_ok = True
        for q in quantiles:
            if method == "lbfgs":
                opt_result = minimize(
                    fun=_pinball_objective,
                    x0=prev_beta,
                    args=(X_design, y_train_log, q),
                    method="L-BFGS-B",
                    jac=_pinball_gradient,
                    options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8},
                )
                beta_q = opt_result.x
            elif method == "simplex":
                opt_result = minimize(
                    fun=_pinball_objective,
                    x0=prev_beta,
                    args=(X_design, y_train_log, q),
                    method="Nelder-Mead",
                    options={"maxiter": 10000, "xatol": 1e-10, "fatol": 1e-12},
                )
                beta_q = opt_result.x
            else:
                raise ValueError(f"Unknown method: {method!r}")

            prev_beta = beta_q.copy()

            fc = float(x_pred @ beta_q)
            if log_transform:
                fc = np.exp(fc)

            # Check for numerical issues
            if not np.isfinite(fc):
                fit_ok = False
                break

            q_forecasts_step[q] = fc

        if not fit_ok:
            continue

        # Check monotonicity: q1 < q2 => forecast(q1) <= forecast(q2)
        sorted_qs = sorted(quantiles)
        mono_ok = True
        for j in range(len(sorted_qs) - 1):
            if q_forecasts_step[sorted_qs[j]] > q_forecasts_step[sorted_qs[j + 1]]:
                mono_ok = False
                break
        if not mono_ok:
            monotonicity_failures += 1

        for q in quantiles:
            all_q_forecasts[q].append(q_forecasts_step[q])

        # Actual value (in original space for evaluation)
        actual_val = y_vals[i]
        if log_transform:
            actual_val = np.exp(actual_val)
        actuals.append(actual_val)
        dates.append(comp.index[i])

    n_fc = len(actuals)
    if n_fc == 0:
        return {
            "quantile_forecasts": {q: np.array([]) for q in quantiles},
            "actuals": np.array([]),
            "dates": pd.Index([]),
            "pinball_losses": {q: float("nan") for q in quantiles},
            "coverage": {},
            "monotonicity_violations": float("nan"),
            "n_forecasts": 0,
            "log_transform": log_transform,
        }

    actuals_arr = np.array(actuals)

    # Pinball loss per quantile
    pb_losses: dict[float, float] = {}
    for q in quantiles:
        q_fc = np.array(all_q_forecasts[q])
        pb_losses[q] = float(pinball_loss(actuals_arr, q_fc, q))

    # Coverage for standard intervals
    coverage: dict[float, float] = {}

    # 68% interval: q=0.16 and q=0.84
    _coverage_pairs = []
    if 0.16 in quantiles and 0.84 in quantiles:
        _coverage_pairs.append((0.68, 0.16, 0.84))
    # 90% interval: q=0.05 and q=0.95
    if 0.05 in quantiles and 0.95 in quantiles:
        _coverage_pairs.append((0.90, 0.05, 0.95))

    # Also check 50% interval if both 0.25 and 0.75 are available
    if 0.25 in quantiles and 0.75 in quantiles:
        _coverage_pairs.append((0.50, 0.25, 0.75))

    for nominal, q_lo, q_hi in _coverage_pairs:
        lower = np.array(all_q_forecasts[q_lo])
        upper = np.array(all_q_forecasts[q_hi])
        cov = float(np.mean((actuals_arr >= lower) & (actuals_arr <= upper)))
        coverage[nominal] = cov

    # Monotonicity violation rate
    mono_violation_rate = monotonicity_failures / n_fc if n_fc > 0 else 0.0

    return {
        "quantile_forecasts": {q: np.array(all_q_forecasts[q]) for q in quantiles},
        "actuals": actuals_arr,
        "dates": pd.Index(dates),
        "pinball_losses": pb_losses,
        "coverage": coverage,
        "monotonicity_violations": mono_violation_rate,
        "n_forecasts": n_fc,
        "log_transform": log_transform,
        "log_back_transform_approx": log_transform,  # 233fix [P3]
    }
