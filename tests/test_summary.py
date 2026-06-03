"""v.3.2: Summary tests using actual v3.2 output JSON."""
import json
from pathlib import Path
import pytest
from si_vol.pipeline.summary import summarize_json_data

# v.3.2: use latest actual v3.2 output JSON
_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "output"


def _find_latest_json() -> Path:
    """Find the latest si_vol_analytics_320_*.json in data/output/."""
    jsons = sorted(_OUTPUT_DIR.glob("si_vol_analytics_320_*.json"))
    if not jsons:
        pytest.skip("No v3.2 output JSON found — run pipeline first")
    return jsons[-1]


@pytest.fixture
def fixture_path():
    return _find_latest_json()


def test_summarize_returns_10_sections(fixture_path):
    report = summarize_json_data(fixture_path)
    assert len(report["sections"]) == 10


def test_summarize_overall_status_valid(fixture_path):
    report = summarize_json_data(fixture_path)
    assert report["overall_status"] in ("✅ COMPLETE", "❌ FAILED") or "PARTIAL" in report["overall_status"]


def test_summarize_each_section_has_required_keys(fixture_path):
    report = summarize_json_data(fixture_path)
    for section_name, section_data in report["sections"].items():
        assert "status" in section_data, f"Missing 'status' in section {section_name}"
        assert "summary" in section_data, f"Missing 'summary' in section {section_name}"
        assert isinstance(section_data["status"], str)
        assert isinstance(section_data["summary"], str)


def test_summarize_meta_present(fixture_path):
    report = summarize_json_data(fixture_path)
    assert "calculation_id" in report["meta"]
    assert "query_date" in report["meta"]
    assert "schema_version" in report["meta"]


def test_summarize_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        summarize_json_data(Path("/nonexistent/path/missing.json"))


def test_summarize_rv_forecast_structure(fixture_path):
    report = summarize_json_data(fixture_path)
    rv = report["sections"]["rv_forecast"]
    assert "nearest_thursday" in rv
    assert "next_thursday" in rv
    assert "target_datetime" in rv["nearest_thursday"]
    assert "forecast_RV" in rv["nearest_thursday"]
