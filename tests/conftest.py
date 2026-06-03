"""Shared test fixtures for si_vol test suite. v.3.2"""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_ohlcv():
    """Standard OHLCV fixture for volatility tests."""
    np.random.seed(42)
    n = 300
    prices = 85000 * np.exp(np.cumsum(np.random.normal(0, 0.01, n)))
    return pd.DataFrame({
        'date': pd.date_range('2025-06-01', periods=n),
        'open':  prices * (1 + np.random.normal(0, 0.002, n)),
        'high':  prices * (1 + np.abs(np.random.normal(0, 0.005, n))),
        'low':   prices * (1 - np.abs(np.random.normal(0, 0.005, n))),
        'close': prices,
        'volume': np.random.randint(500, 2000, n).astype(float),
    })


@pytest.fixture
def garch_rv():
    """GARCH(1,1)-like realized variance series for HAR tests.

    Generates 500 days of synthetic RV with volatility clustering.
    """
    np.random.seed(123)
    n = 500
    omega = 1e-6
    alpha = 0.1
    beta = 0.85

    rv = np.empty(n)
    sigma2 = omega / (1 - alpha - beta)  # unconditional variance
    for t in range(n):
        sigma2 = omega + alpha * rv[t - 1] if t > 0 else sigma2
        sigma2 += beta * (sigma2 if t > 0 else sigma2)
        # Actually, let's do proper GARCH
        pass

    # Simple GARCH(1,1) simulation
    np.random.seed(123)
    rv = np.empty(n)
    sigma2 = np.empty(n)
    sigma2[0] = omega / (1 - alpha - beta)
    rv[0] = sigma2[0] * np.random.chisquare(1)

    for t in range(1, n):
        sigma2[t] = omega + alpha * rv[t - 1] + beta * sigma2[t - 1]
        sigma2[t] = max(sigma2[t], 1e-12)
        rv[t] = sigma2[t] * (np.random.standard_normal() ** 2)

    dates = pd.date_range('2020-01-01', periods=n, freq='B')
    return pd.Series(rv, index=dates, name='RV')
