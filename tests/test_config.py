"""v.3.2"""
import logging
import pytest
from pathlib import Path
from datetime import date
from si_vol.config import (
    PipelineConfig, MoexConfig, VolConfig, ThresholdConfig, ContractMeta,
    WINDOWS, GAP_WINDOWS, get_logger, setup_logging
)

def test_defaults():
    cfg = PipelineConfig()
    assert cfg.moex.board == "RFUD"
    assert cfg.vol.tdy == 252
    assert cfg.thr.vov_elevated == 0.40
    assert cfg.out_dir == Path("./data/output")
    assert cfg.timezone == "Europe/Moscow"

def test_constants():
    assert WINDOWS == (5, 20, 60, 250)
    assert GAP_WINDOWS == (5, 20, 60)

def test_contract_meta_symbol():
    c = ContractMeta(ticker="SiU6", expiry=date(2026, 9, 17))
    assert c.symbol == "SiU6"
    assert c.ticker == "SiU6"

def test_makedirs(tmp_path):
    cfg = PipelineConfig()
    cfg.out_dir = tmp_path / "out"
    cfg.makedirs()
    assert (cfg.out_dir / "charts").is_dir()

def test_logger_factory():
    log = get_logger("test_module")
    assert log.name == "test_module"


# ── Stage 2 tests: setup_logging with FileHandler ──

def test_setup_logging_with_file_handler(tmp_path):
    """FileHandler is added when log_file_path is provided."""
    # Reset root logger handlers to avoid interference
    root = logging.getLogger()
    root.handlers.clear()

    log_path = tmp_path / "test.log"
    setup_logging("INFO", log_file_path=log_path)

    file_handlers = [h for h in root.handlers if isinstance(h, logging.FileHandler)]
    assert len(file_handlers) >= 1, "Expected at least one FileHandler"

    # Cleanup
    for h in file_handlers:
        h.close()
        root.removeHandler(h)

def test_setup_logging_without_file_handler():
    """Without log_file_path — no FileHandler (only StreamHandler)."""
    root = logging.getLogger()
    root.handlers.clear()

    setup_logging("INFO")

    file_handlers = [h for h in root.handlers if isinstance(h, logging.FileHandler)]
    assert len(file_handlers) == 0, "Expected no FileHandler without log_file_path"

def test_trace_level_registered():
    """Custom TRACE=5 level is registered in logging module."""
    assert logging.getLevelName(5) == "TRACE"
    assert logging.getLevelName("TRACE") == 5
