"""Domain exceptions for si_vol pipeline. v.3.2"""
from __future__ import annotations

__all__ = [
    "AnalyticsError",
    "DataValidationError",
    "MoexError",
    "MoexNetworkError",
    "MoexHTTPError",
    "MoexEmptyDataError",
    "MoexParsingError",
]


class AnalyticsError(Exception):
    """Base pipeline exception."""


class DataValidationError(AnalyticsError):
    """Raised on invalid market data."""


class MoexError(AnalyticsError):
    """Base exception for all MOEX ISS API errors."""
    pass


class MoexNetworkError(MoexError):
    """Network-level failure: timeout, connection error, retry exhausted."""
    pass


class MoexHTTPError(MoexError):
    """HTTP error response (4xx/5xx) from MOEX ISS."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        url: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.url = url


class MoexEmptyDataError(MoexError):
    """MOEX ISS returned empty or missing data payload."""
    pass


class MoexParsingError(MoexError):
    """Unexpected JSON structure or missing required keys in MOEX response."""
    pass
