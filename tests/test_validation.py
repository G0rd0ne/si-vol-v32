"""v.3.2"""
import pytest
import pandas as pd
from si_vol.data.validation import validate_ohlcv
from si_vol.exceptions import DataValidationError

def _make_valid_df():
    return pd.DataFrame({
        'date': pd.date_range('2026-01-01', periods=5),
        'open': [85000.0]*5, 'high': [85100.0]*5,
        'low': [84900.0]*5, 'close': [85050.0]*5,
        'volume': [1000.0]*5,
    })

def test_valid_dataframe_passes():
    df = _make_valid_df()
    out = validate_ohlcv(df, 'SiM6')
    assert len(out) == 5
    assert list(out.columns) == ['date', 'open', 'high', 'low', 'close', 'volume']

def test_drops_zero_close():
    df = _make_valid_df()
    df.loc[2, 'close'] = 0.0
    out = validate_ohlcv(df, 'SiM6')
    assert len(out) == 4

def test_missing_columns_raise():
    df = _make_valid_df().drop(columns=['high'])
    with pytest.raises(DataValidationError, match="missing columns"):
        validate_ohlcv(df, 'SiM6')
