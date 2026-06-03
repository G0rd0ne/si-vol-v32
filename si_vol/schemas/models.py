"""Pydantic v2 schema for pipeline JSON output (MVP: extra='allow' for downstream tolerance). v.3.2"""
from __future__ import annotations
from typing import Any, Optional
from pydantic import BaseModel, ConfigDict, ValidationError

__all__ = ["SiVolatilityReport", "validate_pipeline_output", "SchemaValidationError"]


class SchemaValidationError(Exception):
    """Raised when pipeline output fails schema validation."""


class SiVolatilityReport(BaseModel):
    """Top-level schema for si_vol_analytics report.

    v3.0.0: 18 top-level fields (17 original + har_analysis).
    The har_analysis key contains full HAR-RV OLS model output:
    coefficients, prediction intervals, conformal intervals, backtest summary,
    k-multiplier calibration, and quantile regression results.

    All fields are Optional[Dict[str, Any]] with extra='allow' to tolerate
    schema evolution without breaking downstream consumers.
    Phase 2 will introduce typed nested models for meta, contracts, and other critical fields.
    """

    model_config = ConfigDict(extra="allow")

    # 18 top-level fields (v3.0.0)
    meta: Optional[dict[str, Any]] = None
    contracts: Optional[dict[str, Any]] = None
    volume_analysis: Optional[dict[str, Any]] = None
    gap_regime_analysis: Optional[dict[str, Any]] = None
    data_quality: Optional[dict[str, Any]] = None
    volatility: Optional[dict[str, Any]] = None
    rv_forecast_session_aligned: Optional[dict[str, Any]] = None
    volume_ratio_historical: Optional[dict[str, Any]] = None
    regime_classification: Optional[dict[str, Any]] = None
    semivar_asymmetry: Optional[dict[str, Any]] = None
    rate_of_change: Optional[dict[str, Any]] = None
    state_labels: Optional[dict[str, Any]] = None
    distribution_classification: Optional[dict[str, Any]] = None
    gap_analysis: Optional[dict[str, Any]] = None
    percentile_ranks: Optional[dict[str, Any]] = None
    cross_contract_metrics: Optional[dict[str, Any]] = None
    # v3.0.0 NEW: Full HAR-RV analysis
    har_analysis: Optional[dict[str, Any]] = None


def validate_pipeline_output(data: dict[str, Any]) -> SiVolatilityReport:
    """Validates pipeline output dict against SiVolatilityReport schema.

    Raises:
        SchemaValidationError: if validation fails. Wraps pydantic.ValidationError
        to provide a stable public API independent of pydantic version internals.
    """
    try:
        return SiVolatilityReport.model_validate(data)
    except ValidationError as exc:
        raise SchemaValidationError(f"Pipeline output validation failed: {exc}") from exc
