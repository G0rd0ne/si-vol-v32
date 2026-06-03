"""v.3.2"""
import pytest
import numpy as np
from si_vol.helpers import r_vol, r_ratio, r_z, r_pct, r_kurt, null_val, is_null, vscalar

@pytest.mark.parametrize("func,val,exp", [
    (r_vol, 0.1234567, 0.123457), (r_vol, float("nan"), None), (r_vol, float("inf"), None),
    (r_ratio, 1.03142, 1.0314), (r_z, 1.236, 1.24), (r_pct, 12.34, 12.3), (r_kurt, -0.996, -0.996)
])
def test_rounding(func, val, exp):
    assert func(val) == exp

def test_null_val_structure():
    nv = null_val("test")
    assert nv == {"value": None, "available": False, "reason":"test"}

@pytest.mark.parametrize("val,exp", [
    (None, True), (null_val("x"), True), ({"available": False}, True),
    (0.0, False), (0, False), ({"value": 0.0, "available": True}, False)
])
def test_is_null(val, exp):
    assert is_null(val) is exp

def test_vscalar_plain():
    assert vscalar({"k": 0.5}, "k") == 0.5
    assert vscalar({"k": None}, "k") is None

def test_vscalar_null_val():
    assert vscalar({"k": null_val("x")}, "k") is None

def test_vscalar_missing_key():
    assert vscalar({}, "k") is None
