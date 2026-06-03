"""Tests for PipelineFileLogger in si_vol/helpers.py. v.3.2"""
from pathlib import Path

from si_vol.helpers import PipelineFileLogger, TRACE

import logging


class TestPipelineFileLoggerCreation:
    """Stage 1 test: PipelineFileLogger creates file and writes correctly."""

    def test_logger_creates_file(self, tmp_path: Path):
        """File is created at the specified path after header + footer."""
        log_path = tmp_path / "test.log"
        plog = PipelineFileLogger(log_path, "3.2.0")
        plog.header(version="3.2.0", query_date="2026-05-29", config_summary="tdy=252")
        plog.footer(duration_sec=5.0, json_path="out.json")
        assert log_path.exists()
        assert log_path.stat().st_size > 0

    def test_logger_step_lifecycle(self, tmp_path: Path):
        """step_start → step_detail → step_result write in correct order."""
        log_path = tmp_path / "test.log"
        plog = PipelineFileLogger(log_path, "3.2.0")
        plog.header(version="3.2.0", query_date="2026-05-29", config_summary="")
        plog.step_start(1, "Test Step", {"param": 42})
        plog.step_detail("intermediate value: x=0.15")
        plog.step_result("done", {"answer": 99})
        plog.footer(duration_sec=1.0, json_path="out.json")

        content = log_path.read_text()
        # Step header
        assert "STEP 1/32" in content
        assert "Test Step" in content
        # Detail
        assert "intermediate value" in content
        # Result
        assert "done" in content
        # Param
        assert "param = 42" in content
        # Order: step header before detail before result
        assert content.index("STEP 1") < content.index("intermediate")
        assert content.index("intermediate") < content.index("done")

    def test_logger_summary_section(self, tmp_path: Path):
        """PIPELINE SUMMARY section is present with key blocks."""
        log_path = tmp_path / "test.log"
        plog = PipelineFileLogger(log_path, "3.2.0")
        plog.header(version="3.2.0", query_date="2026-05-29", config_summary="")
        plog.step_start(1, "Dummy")
        plog.step_result("ok")

        # Build minimal output that pipeline_summary expects
        output = {
            "contracts": {
                "F0_expired": {"ticker": "SiH6", "is_frozen": True},
                "F1_current": {"ticker": "SiM6", "days_to_expiry": 15},
                "F2_next": {"ticker": "SiU6", "days_to_expiry": 80},
            },
            "volatility": {"F1_current": {"YZ_5d": 0.14, "YZ_20d": 0.13, "CC_5d": 0.16, "CC_20d": 0.15}},
            "semivar_asymmetry": {"label": "moderate_downside_bias", "ratio": 1.5},
            "distribution_classification": {"F1_skew_5d": "left", "F1_skew_20d": "left"},
            "rv_forecast_session_aligned": {},
            "har_analysis": {"k_multiplier": {"raw_68": 0.5, "log_68": 0.6}, "qr_ols_divergence": {"flagged": True, "relative_divergence_pct": 41.8, "reason": "right_skew_heavy_tail"}},
            "data_quality": {"warnings": [{"code": "TEST_WARN", "severity": "info"}]},
            "state_labels": {"vol_regime": "normal_stable", "overall_market_state": "tense", "strategy_hint": "cautious", "confidence_level": "low"},
        }
        plog.pipeline_summary(output)
        plog.footer(duration_sec=2.0, json_path="out.json")

        content = log_path.read_text()
        assert "PIPELINE SUMMARY" in content
        assert "Contracts:" in content
        assert "Volatility (F1):" in content
        assert "Forecast" in content
        assert "HAR Model:" in content
        assert "Data Quality:" in content
        assert "State Labels:" in content
        assert "Anomalies:" in content
        assert "Duration:" in content
        assert "Steps completed:" in content
        assert "QR-OLS divergence" in content

    def test_trace_level_registered(self):
        """Custom TRACE=5 level is registered in logging."""
        assert logging.getLevelName(5) == "TRACE"
        assert logging.getLevelName("TRACE") == 5
