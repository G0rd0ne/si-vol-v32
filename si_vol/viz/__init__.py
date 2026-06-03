"""Visualization package.

matplotlib backend and style configuration is deferred to si_vol.viz.dashboard
and only activates when that module is actually imported. This avoids forcing
matplotlib to load on any import of si_vol.pipeline.runner. v.3.2"""
from __future__ import annotations

__all__: list[str] = []
