"""v.3.2"""
import pytest
from si_vol.exceptions import AnalyticsError, DataValidationError


def test_analytics_error_hierarchy():
    assert issubclass(DataValidationError, AnalyticsError)
    assert issubclass(AnalyticsError, Exception)


def test_data_validation_error_message():
    with pytest.raises(DataValidationError, match="missing columns"):
        raise DataValidationError("missing columns")


def test_moex_error_hierarchy():
    from si_vol.exceptions import (
        MoexError, MoexNetworkError, MoexHTTPError,
        MoexEmptyDataError, MoexParsingError,
    )
    assert issubclass(MoexError, AnalyticsError)
    assert issubclass(MoexNetworkError, MoexError)
    assert issubclass(MoexHTTPError, MoexError)
    assert issubclass(MoexEmptyDataError, MoexError)
    assert issubclass(MoexParsingError, MoexError)


def test_moex_http_error_attributes():
    from si_vol.exceptions import MoexHTTPError
    exc = MoexHTTPError("test error", status_code=503, url="https://example.com")
    assert exc.status_code == 503
    assert exc.url == "https://example.com"
    assert str(exc) == "test error"


def test_moex_http_error_defaults():
    from si_vol.exceptions import MoexHTTPError
    exc = MoexHTTPError("bare error")
    assert exc.status_code is None
    assert exc.url is None


def test_moex_network_error_is_catchable_as_moex_error():
    from si_vol.exceptions import MoexError, MoexNetworkError
    with pytest.raises(MoexError):
        raise MoexNetworkError("connection refused")


def test_moex_parsing_error_is_catchable_as_analytics_error():
    from si_vol.exceptions import AnalyticsError, MoexParsingError
    with pytest.raises(AnalyticsError):
        raise MoexParsingError("unexpected JSON structure")


def test_moex_empty_data_error_message():
    from si_vol.exceptions import MoexEmptyDataError
    with pytest.raises(MoexEmptyDataError, match="no data"):
        raise MoexEmptyDataError("no data")
