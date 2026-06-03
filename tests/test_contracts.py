"""v.3.2"""
import pytest
import responses
import requests
from datetime import date
from si_vol.moex.contracts import make_ticker, parse_ticker, _third_thursday, fetch_lsttrade
from si_vol.config import MoexConfig, ContractMeta

LSTTRADE_URL = "https://iss.moex.com/iss/securities/SiM6.json"


# ── Basic unit tests ──────────────────────────────────────────────────────────

def test_make_ticker():
    assert make_ticker(6, 2026) == "SiM6"
    assert make_ticker(9, 2026) == "SiU6"
    assert make_ticker(3, 2026) == "SiH6"


def test_parse_ticker():
    today = date(2026, 4, 16)
    assert parse_ticker("SiM6", today) == (6, 2026)
    assert parse_ticker("SiU6", today) == (9, 2026)
    assert parse_ticker("SiH7", today) == (3, 2027)


def test_third_thursday():
    assert _third_thursday(2026, 3) == date(2026, 3, 19)
    assert _third_thursday(2026, 6) == date(2026, 6, 18)
    assert _third_thursday(2026, 9) == date(2026, 9, 17)


# ── fetch_lsttrade tests ──────────────────────────────────────────────────────

@responses.activate
def test_fetch_lsttrade_success():
    """Original test: columns present, date in 'value' field (row[1] positionally)."""
    mock_resp = {
        "description": {
            "columns": ["name", "value", "value_type", "value_date"],
            "data": [
                ["LSTTRADE", "2026-06-18", "", ""],
            ],
        }
    }
    responses.add(responses.GET, LSTTRADE_URL, json=mock_resp, status=200)
    cfg = MoexConfig()
    from si_vol.moex.client import MoexClient
    with MoexClient(cfg) as client:
        res = fetch_lsttrade(client, cfg, "SiM6")
    assert res == date(2026, 6, 18)


@responses.activate
def test_fetch_lsttrade_missing():
    """No LSTTRADE row in data -> returns None."""
    mock_resp = {"description": {"columns": [], "data": []}}
    responses.add(responses.GET, LSTTRADE_URL, json=mock_resp, status=200)
    cfg = MoexConfig()
    from si_vol.moex.client import MoexClient
    with MoexClient(cfg) as client:
        res = fetch_lsttrade(client, cfg, "SiM6")
    assert res is None


@responses.activate
def test_fetch_lsttrade_legacy_date_in_row2():
    """Legacy format: no columns list, LSTTRADE date is at positional index 2."""
    mock_resp = {
        "description": {
            "columns": [],
            "data": [
                ["LSTTRADE", "some_label", "2026-06-18"],
            ],
        }
    }
    responses.add(responses.GET, LSTTRADE_URL, json=mock_resp, status=200)
    cfg = MoexConfig()
    from si_vol.moex.client import MoexClient
    with MoexClient(cfg) as client:
        res = fetch_lsttrade(client, cfg, "SiM6")
    assert res == date(2026, 6, 18)


@responses.activate
def test_fetch_lsttrade_malformed_date_returns_none():
    """LSTTRADE row exists but date string is malformed -> returns None."""
    mock_resp = {
        "description": {
            "columns": ["name", "value", "value_type", "value_date"],
            "data": [
                ["LSTTRADE", "not-a-date", "", ""],
            ],
        }
    }
    responses.add(responses.GET, LSTTRADE_URL, json=mock_resp, status=200)
    cfg = MoexConfig()
    from si_vol.moex.client import MoexClient
    with MoexClient(cfg) as client:
        res = fetch_lsttrade(client, cfg, "SiM6")
    assert res is None


@responses.activate
def test_fetch_lsttrade_shuffled_columns():
    """Shuffled column order: column names identify the value field correctly."""
    mock_resp = {
        "description": {
            # 'value' is now at index 2, not index 1
            "columns": ["value_type", "value_date", "value", "name"],
            "data": [
                ["", "", "2026-06-18", "LSTTRADE"],
            ],
        }
    }
    responses.add(responses.GET, LSTTRADE_URL, json=mock_resp, status=200)
    cfg = MoexConfig()
    from si_vol.moex.client import MoexClient
    with MoexClient(cfg) as client:
        res = fetch_lsttrade(client, cfg, "SiM6")
    assert res == date(2026, 6, 18)


# ── parse_ticker edge-case tests ──────────────────────────────────────────────

def test_parse_ticker_decade_boundary_2029():
    """On 2029-12-15, 'SiH0' should be 2030 (next March), not 2020."""
    today = date(2029, 12, 15)
    assert parse_ticker("SiH0", today) == (3, 2030)


def test_parse_ticker_decade_boundary_2030():
    """On 2030-01-10, 'SiZ9' should be 2029 (previous December), not 2039."""
    today = date(2030, 1, 10)
    assert parse_ticker("SiZ9", today) == (12, 2029)


def test_parse_ticker_lower_bound_2_years_back():
    """In 2026, 'SiM4' should be 2024 (within 2-year window), not 2034."""
    today = date(2026, 4, 16)
    # 2024 is exactly 2 years ago — still within window, so 2024
    assert parse_ticker("SiM4", today) == (6, 2024)
    # 2023 is 3 years ago — outside lower bound, so 2033
    assert parse_ticker("SiM3", today) == (6, 2033)


def test_parse_ticker_upper_bound_5_years_forward():
    """In 2026, 'SiM9' should be 2029 (within +5 window), not 2039."""
    today = date(2026, 4, 16)
    # 2029 is 3 years forward — within window
    assert parse_ticker("SiM9", today) == (6, 2029)
    # 2031 is 5 years forward — still within window (upper bound is +5)
    assert parse_ticker("SiM1", today) == (6, 2031)
    # SiM2 in 2026: decade_base=2020, digit=2, year=2022.
    # 2022 < (2026-2=2024) → lower bound triggers → year=2032.
    # The elif (upper bound) is NOT evaluated, so result is 2032.
    # Lower bound takes priority: we prefer a near-future contract over a distant-past one.
    assert parse_ticker("SiM2", today) == (6, 2032)


def test_parse_ticker_invalid_format():
    """Invalid tickers should raise ValueError."""
    today = date(2026, 4, 16)
    with pytest.raises(ValueError, match="too short"):
        parse_ticker("Si", today)
    with pytest.raises(ValueError, match="Invalid month code"):
        parse_ticker("SiX6", today)
    with pytest.raises(ValueError, match="Invalid year digit"):
        parse_ticker("SiMA", today)
