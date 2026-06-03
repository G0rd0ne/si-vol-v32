"""Typer CLI smoke tests for si-vol entry point. v.3.2"""
from __future__ import annotations

import pytest
from typer.testing import CliRunner

from si_vol.pipeline.runner import app


@pytest.fixture
def cli_runner():
    return CliRunner()


def test_si_vol_help_exits_zero(cli_runner):
    result = cli_runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "si-vol" in result.output.lower() or "Si Volatility" in result.output
    assert "run" in result.output


def test_run_command_help_shows_options(cli_runner):
    result = cli_runner.invoke(app, ["run", "--help"])
    assert result.exit_code == 0
    assert "--out-dir" in result.output
    assert "--log-level" in result.output
