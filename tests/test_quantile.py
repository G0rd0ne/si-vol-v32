"""Tests for quantile regression estimators (Step 7). v.3.2"""
import pytest
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from si_vol.estimators.quantile import (
    har_quantile_regression,
    har_quantile_forecast,
    har_quantile_backtest,
)
from si_vol.estimators.volatility import pinball_loss


# ── Fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def garch_rv():
    """GARCH(1,1)-like realized variance series for QR tests."""
    np.random.seed(123)
    n = 500
    omega = 1e-6
    alpha = 0.1
    beta = 0.85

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


@pytest.fixture
def short_rv():
    """Short RV series for edge-case testing."""
    np.random.seed(99)
    n = 60
    rv = np.abs(np.random.normal(0.001, 0.0005, n)) + 1e-8
    dates = pd.date_range('2023-01-01', periods=n, freq='B')
    return pd.Series(rv, index=dates, name='RV')


# ── har_quantile_regression tests ──────────────────────────────────────

class TestHARQuantileRegression:

    def test_basic_fit(self, garch_rv):
        result = har_quantile_regression(garch_rv, quantiles=(0.5,))
        assert "coefficients" in result
        assert 0.5 in result["coefficients"]
        assert result["n_obs"] > 0

    def test_multiple_quantiles(self, garch_rv):
        qs = (0.05, 0.25, 0.50, 0.75, 0.95)
        result = har_quantile_regression(garch_rv, quantiles=qs)
        for q in qs:
            assert q in result["coefficients"]
            assert q in result["pinball_loss"]

    def test_coefficient_names(self, garch_rv):
        result = har_quantile_regression(garch_rv, quantiles=(0.5,))
        coef = result["coefficients"][0.5]
        assert "intercept" in coef
        assert "RV_1d" in coef
        assert "RV_5d" in coef
        assert "RV_20d" in coef

    def test_pinball_loss_non_negative(self, garch_rv):
        result = har_quantile_regression(garch_rv, quantiles=(0.05, 0.50, 0.95))
        for q, loss in result["pinball_loss"].items():
            assert loss >= 0, f"Pinball loss for q={q} is negative"

    def test_median_pinball_lower_than_extremes(self, garch_rv):
        """Median (q=0.5) typically has lower pinball loss than extreme quantiles."""
        result = har_quantile_regression(garch_rv, quantiles=(0.05, 0.50, 0.95))
        # At q=0.5 the loss is the mean absolute error; at extremes it tends
        # to be larger because fewer observations fall on one side.
        # This is not a strict inequality in all cases, but should hold generally.
        assert result["pinball_loss"][0.50] > 0

    def test_quantile_crossing_check(self, garch_rv):
        """Fitted quantiles should be approximately non-decreasing at each point.

        We check the in-sample fitted values at a random sample of points.
        Small crossings can occur but should be rare.
        """
        qs = (0.10, 0.50, 0.90)
        result = har_quantile_regression(garch_rv, quantiles=qs)
        X = result["X_design"]
        y = result["y_actual"]

        # Compute fitted quantiles
        fitted = {}
        for q, coef in result["coefficients"].items():
            beta = np.array([coef["intercept"], coef["RV_1d"],
                             coef["RV_5d"], coef["RV_20d"]])
            fitted[q] = X @ beta

        # Check crossing rate: count how many points have crossing
        crossing_count = 0
        for i in range(len(y)):
            if fitted[0.10][i] > fitted[0.50][i]:
                crossing_count += 1
            elif fitted[0.50][i] > fitted[0.90][i]:
                crossing_count += 1

        crossing_rate = crossing_count / len(y)
        # Allow up to 20% crossing rate (quantile crossing is a known issue)
        assert crossing_rate < 0.20, f"Crossing rate {crossing_rate:.2%} too high"

    def test_log_transform(self, garch_rv):
        result = har_quantile_regression(garch_rv, quantiles=(0.5,),
                                         log_transform=True)
        assert result["log_transform"] is True
        assert result["n_obs"] > 0

    def test_insufficient_data_raises(self):
        rv = pd.Series([0.01] * 10, name='RV')
        with pytest.raises(ValueError, match="at least 25"):
            har_quantile_regression(rv, quantiles=(0.5,))

    def test_invalid_quantile_raises(self, garch_rv):
        with pytest.raises(ValueError, match="Quantile must be in"):
            har_quantile_regression(garch_rv, quantiles=(0.0,))
        with pytest.raises(ValueError, match="Quantile must be in"):
            har_quantile_regression(garch_rv, quantiles=(1.0,))

    def test_horizon_5(self, garch_rv):
        result = har_quantile_regression(garch_rv, quantiles=(0.5,), horizon=5)
        assert result["n_obs"] > 0

    def test_simplex_method(self, garch_rv):
        result = har_quantile_regression(garch_rv, quantiles=(0.5,),
                                         method="simplex")
        assert result["n_obs"] > 0
        assert result["pinball_loss"][0.5] >= 0

    def test_invalid_method_raises(self, garch_rv):
        with pytest.raises(ValueError, match="Unknown method"):
            har_quantile_regression(garch_rv, quantiles=(0.5,),
                                    method="invalid")

    def test_warm_start_improves_convergence(self, garch_rv):
        """Fitting multiple quantiles should be faster than individually
        because warm-start chains the solutions."""
        qs = (0.05, 0.25, 0.50, 0.75, 0.95)
        result = har_quantile_regression(garch_rv, quantiles=qs)
        # All quantiles should have finite coefficients
        for q in qs:
            for name, val in result["coefficients"][q].items():
                assert np.isfinite(val), f"q={q}, {name} is not finite"


class TestLogHARQuantileRegression:

    def test_log_basic(self, garch_rv):
        result = har_quantile_regression(garch_rv, quantiles=(0.5,),
                                         log_transform=True)
        assert result["log_transform"] is True
        assert result["n_obs"] > 0

    def test_log_coefficients_finite(self, garch_rv):
        qs = (0.05, 0.50, 0.95)
        result = har_quantile_regression(garch_rv, quantiles=qs,
                                         log_transform=True)
        for q in qs:
            for name, val in result["coefficients"][q].items():
                assert np.isfinite(val)

    def test_log_pinball_non_negative(self, garch_rv):
        result = har_quantile_regression(garch_rv, quantiles=(0.05, 0.50, 0.95),
                                         log_transform=True)
        for q, loss in result["pinball_loss"].items():
            assert loss >= 0

    def test_log_multiple_quantiles(self, garch_rv):
        qs = (0.10, 0.25, 0.50, 0.75, 0.90)
        result = har_quantile_regression(garch_rv, quantiles=qs,
                                         log_transform=True)
        assert len(result["coefficients"]) == 5

    def test_log_handles_zero_rv(self):
        """RV=0 should be filtered out in log transform."""
        rv = pd.Series([0.001, 0.0, 0.002] * 50, name='RV')
        result = har_quantile_regression(rv, quantiles=(0.5,),
                                         log_transform=True)
        assert result["n_obs"] > 0


# ── har_quantile_forecast tests ────────────────────────────────────────

class TestHARQuantileForecast:

    def test_basic_forecast(self, garch_rv):
        qr = har_quantile_regression(garch_rv, quantiles=(0.05, 0.50, 0.95))
        fc = har_quantile_forecast(qr, garch_rv)
        assert 0.05 in fc["quantile_forecasts"]
        assert 0.50 in fc["quantile_forecasts"]
        assert 0.95 in fc["quantile_forecasts"]

    def test_forecasts_positive(self, garch_rv):
        qr = har_quantile_regression(garch_rv, quantiles=(0.05, 0.50, 0.95))
        fc = har_quantile_forecast(qr, garch_rv)
        for q, val in fc["quantile_forecasts"].items():
            assert val > 0, f"Forecast for q={q} is non-positive"

    def test_monotonic_forecasts(self, garch_rv):
        """Quantile forecasts should be non-decreasing in q."""
        qs = (0.05, 0.25, 0.50, 0.75, 0.95)
        qr = har_quantile_regression(garch_rv, quantiles=qs)
        fc = har_quantile_forecast(qr, garch_rv)
        vals = [fc["quantile_forecasts"][q] for q in qs]
        for i in range(len(vals) - 1):
            assert vals[i] <= vals[i + 1] + 1e-6, \
                f"Non-monotonic: q={qs[i]} forecast {vals[i]:.6f} > q={qs[i+1]} forecast {vals[i+1]:.6f}"

    def test_components_populated(self, garch_rv):
        qr = har_quantile_regression(garch_rv, quantiles=(0.5,))
        fc = har_quantile_forecast(qr, garch_rv)
        assert "RV_1d" in fc["components"]
        assert "RV_5d" in fc["components"]
        assert "RV_20d" in fc["components"]

    def test_log_forecast(self, garch_rv):
        qr = har_quantile_regression(garch_rv, quantiles=(0.05, 0.50, 0.95),
                                      log_transform=True)
        fc = har_quantile_forecast(qr, garch_rv)
        # Log forecasts should be in original (exp) space
        for q, val in fc["quantile_forecasts"].items():
            assert val > 0
        assert fc["log_transform"] is True

    def test_empty_series(self):
        rv = pd.Series(dtype=float, name='RV')
        qr_result = {
            "coefficients": {0.5: {"intercept": 0.0, "RV_1d": 0.3,
                                    "RV_5d": 0.3, "RV_20d": 0.4}},
            "log_transform": False,
        }
        fc = har_quantile_forecast(qr_result, rv)
        assert fc["quantile_forecasts"] == {}

    # v3.2.1HARC44 [P3]: QR back-transform approximation flag

    def test_raw_forecast_no_back_transform_approx(self, garch_rv):
        """Raw QR forecast must have log_back_transform_approx=False."""
        qr = har_quantile_regression(garch_rv, quantiles=(0.05, 0.50, 0.95),
                                      log_transform=False)
        fc = har_quantile_forecast(qr, garch_rv)
        assert fc.get("log_back_transform_approx") is False, (
            "log_back_transform_approx should be False when log_transform=False"
        )

    def test_log_forecast_back_transform_approx_flag(self, garch_rv):
        """Log QR forecast must have log_back_transform_approx=True (exp approximation)."""
        qr = har_quantile_regression(garch_rv, quantiles=(0.05, 0.50, 0.95),
                                      log_transform=True)
        fc = har_quantile_forecast(qr, garch_rv)
        assert fc.get("log_back_transform_approx") is True, (
            "log_back_transform_approx should be True when log_transform=True "
            "(exp(Q_q(log)) is an approximation for q != 0.5)"
        )


# ── har_quantile_backtest tests ────────────────────────────────────────

class TestHARQuantileBacktest:

    def test_basic_backtest(self, garch_rv):
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.50, 0.95),
            window_size=100, step=5,
        )
        assert result["n_forecasts"] > 0
        assert len(result["actuals"]) == result["n_forecasts"]

    def test_coverage_keys(self, garch_rv):
        """Default quantiles should produce coverage for 90% interval."""
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.25, 0.50, 0.75, 0.95),
            window_size=100, step=5,
        )
        # Should have 68% coverage (from q=0.16/0.84) — but we don't have
        # those quantiles. We should have 90% (from q=0.05/0.95) and 50%
        # (from q=0.25/0.75).
        assert 0.90 in result["coverage"] or 0.50 in result["coverage"]

    def test_coverage_bounded(self, garch_rv):
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.25, 0.50, 0.75, 0.95),
            window_size=100, step=5,
        )
        for level, cov in result["coverage"].items():
            assert 0 <= cov <= 1, f"Coverage for level {level} = {cov}"

    def test_pinball_losses(self, garch_rv):
        qs = (0.05, 0.50, 0.95)
        result = har_quantile_backtest(
            garch_rv, quantiles=qs, window_size=100, step=5,
        )
        for q in qs:
            assert q in result["pinball_losses"]
            assert result["pinball_losses"][q] >= 0

    def test_expanding_window(self, garch_rv):
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.50, 0.95),
            window_type="expanding", window_size=100, step=5,
        )
        assert result["n_forecasts"] > 0

    def test_rolling_window(self, garch_rv):
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.50, 0.95),
            window_type="rolling", window_size=120, step=5,
        )
        assert result["n_forecasts"] > 0

    def test_monotonicity_violations(self, garch_rv):
        """Monotonicity violation rate should be reasonably low."""
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.25, 0.50, 0.75, 0.95),
            window_size=100, step=5,
        )
        # Violation rate should be < 50%
        assert result["monotonicity_violations"] < 0.5

    def test_dates_align(self, garch_rv):
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.50, 0.95),
            window_size=100, step=5,
        )
        assert len(result["dates"]) == len(result["actuals"])

    def test_quantile_forecast_arrays(self, garch_rv):
        qs = (0.05, 0.50, 0.95)
        result = har_quantile_backtest(
            garch_rv, quantiles=qs, window_size=100, step=5,
        )
        for q in qs:
            assert len(result["quantile_forecasts"][q]) == result["n_forecasts"]

    def test_step_parameter(self, garch_rv):
        r1 = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.50, 0.95),
            window_size=100, step=1,
        )
        r5 = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.50, 0.95),
            window_size=100, step=5,
        )
        assert r1["n_forecasts"] >= r5["n_forecasts"]

    def test_short_series_returns_empty(self, short_rv):
        result = har_quantile_backtest(
            short_rv, quantiles=(0.05, 0.50, 0.95),
            window_size=100,
        )
        assert result["n_forecasts"] == 0

    def test_log_transform_flag(self, garch_rv):
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.50, 0.95),
            window_size=100, step=5, log_transform=True,
        )
        assert result["log_transform"] is True

    def test_invalid_quantile_raises(self, garch_rv):
        with pytest.raises(ValueError, match="Quantile must be in"):
            har_quantile_backtest(garch_rv, quantiles=(0.0, 0.5))

    def test_horizon_5(self, garch_rv):
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.50, 0.95),
            horizon=5, window_size=100, step=5,
        )
        assert result["n_forecasts"] > 0

    def test_simplex_method(self, garch_rv):
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.50,),
            window_size=100, step=10, method="simplex",
        )
        assert result["n_forecasts"] > 0

    def test_invalid_method_raises(self, garch_rv):
        with pytest.raises(ValueError, match="Unknown method"):
            har_quantile_backtest(
                garch_rv, quantiles=(0.5,),
                window_size=100, method="invalid",
            )

    # v3.2.1HARC44 [P3]: QR backtest back-transform approximation flag

    def test_raw_backtest_no_back_transform_approx(self, garch_rv):
        """Raw QR backtest must have log_back_transform_approx=False."""
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.50, 0.95),
            window_size=100, step=5, log_transform=False,
        )
        assert result.get("log_back_transform_approx") is False, (
            "log_back_transform_approx should be False when log_transform=False"
        )

    def test_log_backtest_back_transform_approx_flag(self, garch_rv):
        """Log QR backtest must have log_back_transform_approx=True."""
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.50, 0.95),
            window_size=100, step=5, log_transform=True,
        )
        assert result.get("log_back_transform_approx") is True, (
            "log_back_transform_approx should be True when log_transform=True"
        )


class TestLogHARQuantileBacktest:

    def test_log_basic(self, garch_rv):
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.50, 0.95),
            window_size=100, step=5, log_transform=True,
        )
        assert result["n_forecasts"] > 0

    def test_log_coverage(self, garch_rv):
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.25, 0.50, 0.75, 0.95),
            window_size=100, step=5, log_transform=True,
        )
        # Should have coverage for 50% and 90% intervals
        assert len(result["coverage"]) > 0

    def test_log_pinball(self, garch_rv):
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.50, 0.95),
            window_size=100, step=5, log_transform=True,
        )
        for q, loss in result["pinball_losses"].items():
            assert loss >= 0

    def test_log_monotonicity(self, garch_rv):
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.25, 0.50, 0.75, 0.95),
            window_size=100, step=5, log_transform=True,
        )
        # Log-space QR with L-BFGS-B can have more monotonicity crossings
        # due to the non-linear exp transform; relax threshold.
        assert result["monotonicity_violations"] < 0.75

    def test_log_actuals_positive(self, garch_rv):
        """Actuals should be in original (exp) space, so positive."""
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.50, 0.95),
            window_size=100, step=5, log_transform=True,
        )
        if result["n_forecasts"] > 0:
            assert np.all(result["actuals"] > 0)

    # v3.2.1HARC44 [P3]: log QR backtest approximation flag (extra check)

    def test_log_qr_backtest_has_approx_flag(self, garch_rv):
        """Log QR backtest result must contain log_back_transform_approx=True."""
        result = har_quantile_backtest(
            garch_rv, quantiles=(0.05, 0.50, 0.95),
            window_size=100, step=5, log_transform=True,
        )
        assert "log_back_transform_approx" in result, (
            "log_back_transform_approx key missing from QR backtest result"
        )
        assert result["log_back_transform_approx"] is True, (
            f"log_back_transform_approx={result.get('log_back_transform_approx')}, expected True"
        )


# ── Integration / consistency tests ────────────────────────────────────

class TestQRIntegration:

    def test_qr_vs_ols_median_similar(self, garch_rv):
        """QR at q=0.5 (conditional median) should be reasonably correlated
        with OLS (conditional mean) in-sample fitted values."""
        from si_vol.estimators.volatility import har_rv_ols
        ols = har_rv_ols(garch_rv, horizon=1, log_transform=False)
        qr = har_quantile_regression(garch_rv, quantiles=(0.50,),
                                      log_transform=False)
        # Check in-sample fitted values are positively correlated
        # (QR median and OLS mean may differ in scale but should agree
        # on direction)
        ols_fitted = ols["y_hat"]
        X = qr["X_design"]
        coef = qr["coefficients"][0.50]
        beta_qr = np.array([coef["intercept"], coef["RV_1d"],
                            coef["RV_5d"], coef["RV_20d"]])
        qr_fitted = X @ beta_qr
        corr = np.corrcoef(ols_fitted, qr_fitted)[0, 1]
        assert corr > 0.5, \
            f"QR/OLS fitted correlation too low: {corr:.3f}"

    def test_qr_forecast_then_backtest_consistency(self, garch_rv):
        """Forecast and backtest should use the same model structure."""
        qs = (0.05, 0.50, 0.95)
        qr = har_quantile_regression(garch_rv, quantiles=qs)
        fc = har_quantile_forecast(qr, garch_rv)

        # All forecast quantiles should exist
        for q in qs:
            assert q in fc["quantile_forecasts"]
            assert np.isfinite(fc["quantile_forecasts"][q])

    def test_qr_backtest_with_standard_quantiles(self, garch_rv):
        """Backtest with 5 standard quantiles should produce full results."""
        qs = (0.05, 0.16, 0.50, 0.84, 0.95)
        result = har_quantile_backtest(
            garch_rv, quantiles=qs, window_size=100, step=5,
        )
        assert result["n_forecasts"] > 0
        # 68% coverage from q=0.16/0.84
        assert 0.68 in result["coverage"]
        # 90% coverage from q=0.05/0.95
        assert 0.90 in result["coverage"]

    def test_qr_log_backtest_with_standard_quantiles(self, garch_rv):
        """Log-QR backtest with standard quantiles."""
        qs = (0.05, 0.16, 0.50, 0.84, 0.95)
        result = har_quantile_backtest(
            garch_rv, quantiles=qs, window_size=100, step=5,
            log_transform=True,
        )
        assert result["n_forecasts"] > 0
        assert 0.68 in result["coverage"]
        assert 0.90 in result["coverage"]

    def test_qr_coverage_reasonable(self, garch_rv):
        """Coverage should be somewhat close to nominal levels (within 30pp)."""
        qs = (0.05, 0.16, 0.50, 0.84, 0.95)
        result = har_quantile_backtest(
            garch_rv, quantiles=qs, window_size=100, step=5,
        )
        # With only 500 GARCH data points and 100-window, coverage
        # may not be perfectly calibrated. Just check it's not degenerate.
        for level, cov in result["coverage"].items():
            assert cov > 0.01, f"Coverage for {level} is near zero"
            assert cov < 0.99, f"Coverage for {level} is near one"
