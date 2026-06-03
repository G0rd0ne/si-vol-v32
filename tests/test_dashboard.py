"""v.3.2: Dashboard tests using synthetic data (no golden fixture dependency)."""
import tempfile
from pathlib import Path
import pytest
from si_vol.viz.dashboard import plot_analytics_dashboard
from si_vol.config import PipelineConfig


@pytest.fixture
def synthetic_vol_data():
    return {
        "F1": {"YZ_5d": 0.14, "YZ_20d": 0.13, "YZ_60d": 0.15, "YZ_250d": 0.16},
        "F2": {"YZ_5d": 0.15, "YZ_20d": 0.14, "YZ_60d": 0.15, "YZ_250d": 0.16},
    }


@pytest.fixture
def synthetic_output():
    return {
        "gap_analysis": {
            "F1_current": {
                "20d": {
                    "gap_quantiles": {
                        "q10": -0.02, "q25": -0.01, "q50": 0.0,
                        "q75": 0.01, "q90": 0.02, "q95": 0.03,
                    }
                }
            }
        }
    }


def test_dashboard_produces_png(synthetic_output, synthetic_vol_data):
    with tempfile.TemporaryDirectory() as tmp:
        cfg = PipelineConfig()
        cfg.out_dir = Path(tmp)
        roc = {"F1_YZ_5d_roc_5d_pct": -2.7, "momentum_5d_vs_20d": "mixed_cooling"}
        plot_analytics_dashboard(synthetic_output, synthetic_vol_data, roc, cfg, "3.2.0")
        pngs = list(Path(tmp).glob("**/*.png"))
        assert len(pngs) == 1
        assert pngs[0].stat().st_size > 0
        assert pngs[0].name == "analytics_dashboard_3.2.0.png"


def test_dashboard_handles_empty_gap_quantiles(synthetic_vol_data):
    minimal_output = {
        "gap_analysis": {
            "F1_current": {"20d": {"gap_quantiles": {}}}
        }
    }
    with tempfile.TemporaryDirectory() as tmp:
        cfg = PipelineConfig()
        cfg.out_dir = Path(tmp)
        plot_analytics_dashboard(minimal_output, synthetic_vol_data, {}, cfg, "3.2.0")
        pngs = list(Path(tmp).glob("**/*.png"))
        assert len(pngs) == 1


def test_dashboard_handles_missing_vol_data():
    output = {"gap_analysis": {}}
    with tempfile.TemporaryDirectory() as tmp:
        cfg = PipelineConfig()
        cfg.out_dir = Path(tmp)
        plot_analytics_dashboard(output, {}, {}, cfg, "3.2.0")
        pngs = list(Path(tmp).glob("**/*.png"))
        assert len(pngs) == 1
