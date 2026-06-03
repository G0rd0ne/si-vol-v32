"""Production-level test for log file completeness and consistency.

This test runs the full pipeline with file logging enabled and validates:
  A. Structural sections (header, all 32 steps, PIPELINE SUMMARY, footer)
  B. Correlation: values in log match values in JSON output
  C. All 32 steps present
  D. Summary section contains all required blocks
  E. Anomalies are logged (pct_rank_inversion, yz_cc_inversion, ewma_yz20d_identity)
  F. JSON filename appears in the log footer
  G. Duration is recorded and reasonable
"""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from si_vol.config import PipelineConfig, ContractMeta
from si_vol.helpers import PipelineFileLogger
from si_vol.pipeline.runner import run_pipeline


def _make_synthetic_ohlcv(n: int, seed: int = 42, start: str = "2025-06-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prices = 85000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({
        "date": pd.date_range(start, periods=n),
        "open": prices * (1 + rng.normal(0, 0.002, n)),
        "high": prices * (1 + np.abs(rng.normal(0, 0.005, n))),
        "low": prices * (1 - np.abs(rng.normal(0, 0.005, n))),
        "close": prices,
        "volume": rng.integers(500, 2000, n).astype(float),
    })


@pytest.fixture
def prod_pipeline_setup(monkeypatch, tmp_path):
    """Full pipeline setup with monkeypatched data sources and file logging."""
    today = date(2026, 4, 16)
    contracts = {
        "F0": ContractMeta(ticker="SiH6", expiry=date(2026, 3, 19)),
        "F1": ContractMeta(ticker="SiM6", expiry=date(2026, 6, 18)),
        "F2": ContractMeta(ticker="SiU6", expiry=date(2026, 9, 17)),
        "F-1": ContractMeta(ticker="SiZ5", expiry=date(2025, 12, 18)),
        "F-2": ContractMeta(ticker="SiU5", expiry=date(2025, 9, 18)),
        "F-3": ContractMeta(ticker="SiM5", expiry=date(2025, 6, 19)),
    }
    f0_df = _make_synthetic_ohlcv(300, seed=10, start="2025-05-20")
    f1_df = _make_synthetic_ohlcv(400, seed=42, start="2025-03-01")
    f2_df = _make_synthetic_ohlcv(400, seed=43, start="2025-03-01")
    ohlcv = {"F0": f0_df, "F1": f1_df, "F2": f2_df}
    expired_ohlcv = {
        "F0": f0_df,
        "F-1": _make_synthetic_ohlcv(200, seed=20, start="2025-01-01"),
        "F-2": _make_synthetic_ohlcv(200, seed=21, start="2024-10-01"),
        "F-3": _make_synthetic_ohlcv(200, seed=22, start="2024-07-01"),
    }

    monkeypatch.setattr("si_vol.pipeline.runner.identify_contracts", lambda *a, **k: contracts)
    monkeypatch.setattr("si_vol.pipeline.runner.load_all_candles", lambda *a, **k: (ohlcv, expired_ohlcv))

    cfg = PipelineConfig()
    cfg.out_dir = tmp_path
    fixed_now = datetime(2026, 4, 16, 10, 0, tzinfo=ZoneInfo(cfg.timezone))

    log_path = tmp_path / "si_vol_log_prod.log"
    plog = PipelineFileLogger(log_path, "3.2.0")

    output = run_pipeline(cfg=cfg, now=fixed_now, plog=plog)

    json_files = list(tmp_path.glob("si_vol_analytics_*.json"))
    assert len(json_files) == 1
    json_path = json_files[0]

    log_content = log_path.read_text()
    json_data = json.loads(json_path.read_text())

    return output, log_content, json_data, json_path


class TestLogFileCompleteAndConsistent:
    """Production-level test: log file is complete and consistent with JSON."""

    # ── A. Structural sections ──

    def test_header_present(self, prod_pipeline_setup):
        _, log_content, _, _ = prod_pipeline_setup
        assert "Si Vol Pipeline v3.2.0" in log_content
        assert "Execution Log" in log_content
        assert "Query date:" in log_content

    def test_footer_present(self, prod_pipeline_setup):
        _, log_content, _, _ = prod_pipeline_setup
        assert "Duration:" in log_content
        assert "Steps completed:" in log_content
        assert "Warnings seen:" in log_content

    def test_pipeline_summary_present(self, prod_pipeline_setup):
        _, log_content, _, _ = prod_pipeline_setup
        assert "PIPELINE SUMMARY" in log_content

    # ── B. Correlation with JSON output ──

    def test_volatility_values_match_json(self, prod_pipeline_setup):
        output, log_content, json_data, _ = prod_pipeline_setup
        # YZ_5d value from JSON must appear in log (as percentage)
        f1_yz5d = json_data["volatility"]["F1_current"]["YZ_5d"]
        if f1_yz5d is not None:
            yz5d_pct = f"{float(f1_yz5d)*100:.2f}%"
            assert yz5d_pct in log_content, f"YZ_5d={yz5d_pct} not found in log"

    def test_forecast_consensus_in_log(self, prod_pipeline_setup):
        output, log_content, json_data, _ = prod_pipeline_setup
        # forecast_consensus from JSON must appear in log
        nearest = json_data["rv_forecast_session_aligned"]["to_nearest_thu_1845"]
        consensus = nearest.get("forecast_consensus", "")
        if consensus:
            assert consensus in log_content, f"consensus '{consensus}' not in log"

    def test_regime_in_log(self, prod_pipeline_setup):
        output, log_content, json_data, _ = prod_pipeline_setup
        regime_level = json_data["regime_classification"]["level"]
        assert regime_level in log_content, f"regime level '{regime_level}' not in log"

    # ── C. All 32 steps ──

    def test_all_32_steps(self, prod_pipeline_setup):
        _, log_content, _, _ = prod_pipeline_setup
        for i in range(1, 33):
            assert f"STEP {i}/32" in log_content, f"STEP {i} missing from log"

    # ── D. Summary blocks ──

    def test_summary_blocks_present(self, prod_pipeline_setup):
        _, log_content, _, _ = prod_pipeline_setup
        required_blocks = [
            "Contracts:",
            "Volatility (F1):",
            "Forecast",
            "HAR Model:",
            "Data Quality:",
            "State Labels:",
            "Anomalies:",
        ]
        for block in required_blocks:
            assert block in log_content, f"Missing summary block: {block}"

    # ── E. Anomalies logged ──

    def test_pct_rank_inversion_in_log(self, prod_pipeline_setup):
        output, log_content, json_data, _ = prod_pipeline_setup
        assert "pct_rank_inversion" in log_content

    def test_yz_cc_inversion_in_log(self, prod_pipeline_setup):
        output, log_content, json_data, _ = prod_pipeline_setup
        assert "yz_cc_inversion" in log_content

    def test_ewma_yz20d_identity_in_log(self, prod_pipeline_setup):
        output, log_content, json_data, _ = prod_pipeline_setup
        assert "ewma_yz20d_identity" in log_content

    # ── F. JSON filename in footer ──

    def test_json_filename_in_footer(self, prod_pipeline_setup):
        _, log_content, _, json_path = prod_pipeline_setup
        assert json_path.name in log_content, f"JSON filename {json_path.name} not in log footer"

    # ── G. Duration recorded ──

    def test_duration_reasonable(self, prod_pipeline_setup):
        _, log_content, _, _ = prod_pipeline_setup
        # Extract duration from footer
        for line in log_content.splitlines():
            if "Duration:" in line:
                # Parse "  Duration: 12.3 seconds"
                dur_str = line.split("Duration:")[1].strip().split()[0]
                duration = float(dur_str)
                assert duration > 0, "Duration must be positive"
                assert duration < 300, "Duration must be reasonable (<300s)"
                break
        else:
            pytest.fail("Duration line not found in log")

    # ── H. Step timing ──

    def test_step_timings_present(self, prod_pipeline_setup):
        _, log_content, _, _ = prod_pipeline_setup
        # At least some steps should show timing (e.g. "0.001s" or "1.234s")
        import re
        timing_matches = re.findall(r'\(\d+\.\d+s\)', log_content)
        assert len(timing_matches) >= 10, f"Only {len(timing_matches)} step timings found, expected >=10"

    # ── I. DQ warnings in log ──

    def test_dq_warnings_in_log(self, prod_pipeline_setup):
        output, log_content, json_data, _ = prod_pipeline_setup
        # If JSON has DQ warnings, they must be logged
        warnings = json_data["data_quality"]["warnings"]
        for w in warnings:
            code = w.get("code", "")
            if code:
                assert code in log_content, f"DQ warning code '{code}' not in log"
