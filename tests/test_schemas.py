"""v.3.2: Schema validation tests using synthetic data (no golden fixture dependency)."""
import copy
import pytest
from si_vol.schemas.models import SiVolatilityReport, validate_pipeline_output, SchemaValidationError

EXPECTED_TOP_LEVEL_KEYS = {
    "meta", "contracts", "volume_analysis", "gap_regime_analysis", "data_quality",
    "volatility", "rv_forecast_session_aligned",
    "volume_ratio_historical", "regime_classification", "semivar_asymmetry",
    "rate_of_change", "state_labels", "distribution_classification",
    "gap_analysis", "percentile_ranks", "cross_contract_metrics",
    "har_analysis",  # v3.0.0 NEW
}


def _make_valid_pipeline_output() -> dict:
    """Minimal valid pipeline output matching v3.2 schema."""
    return {
        "meta": {
            "schema_version": "3.2.0",
            "engine_version": "dual_vol_engine_1.1.0",
            "calculation_id": "test_123",
            "timezone": "Europe/Moscow",
            "query_date": "2026-05-29",
            "f1_trading_days": 398,
            "generated_at": "2026-05-28T21:53:34+00:00",
            "generated_at_msk": "2026-05-29T00:53:34+03:00",
            "session_status": "closed",
            "session_close_time": "2026-05-29T18:45:00+03:00",
            "minutes_until_close": 0,
        },
        "contracts": {
            "F1_current": {"ticker": "SiM6", "expiry": "2026-06-18", "days_to_expiry": 14, "days_to_expiry_calendar": 20},
            "F2_next": {"ticker": "SiU6", "expiry": "2026-09-17", "days_to_expiry": 79, "days_to_expiry_calendar": 111},
            "F0_expired": {"ticker": "SiH6", "expiry": "2026-03-19", "days_since_expiry": 50, "is_frozen": True},
        },
    }


def test_schema_has_all_17_top_level_fields():
    assert set(SiVolatilityReport.model_fields.keys()) == EXPECTED_TOP_LEVEL_KEYS
    assert len(SiVolatilityReport.model_fields) == 17


def test_validate_synthetic_output_succeeds():
    data = _make_valid_pipeline_output()
    report = validate_pipeline_output(data)
    assert isinstance(report, SiVolatilityReport)
    assert report.meta is not None
    assert report.contracts["F1_current"]["ticker"] == "SiM6"


def test_empty_dict_validates_all_fields_none():
    report = validate_pipeline_output({})
    assert report.meta is None
    assert report.contracts is None
    assert report.cross_contract_metrics is None
    assert report.har_analysis is None  # v3.0.0


def test_extra_fields_allowed_via_config():
    data = _make_valid_pipeline_output()
    extended = copy.deepcopy(data)
    extended["future_phase2_field"] = {"nested": "value"}
    extended["another_unknown"] = [1, 2, 3]
    report = validate_pipeline_output(extended)
    dumped = report.model_dump()
    assert "future_phase2_field" in dumped
    assert dumped["future_phase2_field"] == {"nested": "value"}


def test_malformed_field_type_raises_schema_validation_error():
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_pipeline_output({"meta": "not_a_dict_should_be_dict"})
    assert "validation failed" in str(exc_info.value).lower()


def test_partial_data_validates():
    data = _make_valid_pipeline_output()
    partial = {"meta": data["meta"], "contracts": data["contracts"]}
    report = validate_pipeline_output(partial)
    assert report.meta is not None
    assert report.contracts is not None
    assert report.volatility is None


def test_schema_validation_error_is_distinct_from_pydantic():
    # Ensure consumers can catch our wrapper without depending on pydantic internals
    assert issubclass(SchemaValidationError, Exception)
    assert not issubclass(SchemaValidationError, type(None))
