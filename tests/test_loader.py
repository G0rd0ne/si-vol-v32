"""v.3.2"""
import pytest
import responses
import requests
import pandas as pd
from datetime import date
from si_vol.data.loader import moex_load_candles
from si_vol.config import MoexConfig
from si_vol.exceptions import MoexParsingError

CANDLES_URL = "https://iss.moex.com/iss/engines/futures/markets/forts/boards/RFUD/securities/SiM6/candles.json"

def _make_candle_json(rows: list[list], columns: list[str] = ["BEGIN","OPEN","HIGH","LOW","CLOSE","VOLUME"]):
    return {"candles": {"columns": columns, "data": rows}}

@responses.activate
def test_single_page():
    data = [["2026-04-15 10:00:00", 85000, 85100, 84900, 85050, 1000]]
    responses.add(responses.GET, CANDLES_URL, json=_make_candle_json(data), status=200)
    cfg = MoexConfig()
    from si_vol.moex.client import MoexClient
    with MoexClient(cfg) as client:
        df = moex_load_candles(client, cfg, "SiM6", "2026-04-01", "2026-04-16")
    assert df.shape == (1, 6)
    assert df["open"].iloc[0] == 85000.0

@responses.activate
def test_pagination():
    # First page: 2 rows (page_size=2)
    data1 = [
        ["2026-04-15 10:00:00", 85000, 85100, 84900, 85050, 1000],
        ["2026-04-16 10:00:00", 85050, 85200, 85000, 85150, 1100],
    ]
    # Second page: 1 row (triggers loop exit)
    data2 = [["2026-04-17 10:00:00", 85150, 85300, 85100, 85250, 1200]]
    
    responses.add(responses.GET, CANDLES_URL, json=_make_candle_json(data1), status=200)
    responses.add(responses.GET, CANDLES_URL, json=_make_candle_json(data2), status=200)
    
    cfg = MoexConfig(page_size=2)
    from si_vol.moex.client import MoexClient
    with MoexClient(cfg) as client:
        df = moex_load_candles(client, cfg, "SiM6", "2026-04-01", "2026-04-17")
    assert df.shape == (3, 6)
    assert df["close"].iloc[-1] == 85250.0

@responses.activate
def test_empty_response():
    responses.add(responses.GET, CANDLES_URL, json={"candles": {"columns": [], "data": []}}, status=200)
    cfg = MoexConfig()
    from si_vol.moex.client import MoexClient
    with MoexClient(cfg) as client:
        df = moex_load_candles(client, cfg, "SiM6", "2026-04-01", "2026-04-16")
    assert df.empty

@responses.activate
def test_malformed_date_error():
    # Missing BEGIN column should raise ValueError in loader
    bad_resp = {"candles": {"columns": ["OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"], "data": [[85000]*5]}}
    responses.add(responses.GET, CANDLES_URL, json=bad_resp, status=200)
    cfg = MoexConfig()
    from si_vol.moex.client import MoexClient
    with MoexClient(cfg) as client:
        with pytest.raises(MoexParsingError, match="No date column"):
            moex_load_candles(client, cfg, "SiM6", "2026-04-01", "2026-04-16")
