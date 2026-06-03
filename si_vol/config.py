"""Pipeline configuration dataclasses and constants. v.3.1.1K v.3.1.1L"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

__all__ = [
    "MoexConfig", "VolConfig", "ThresholdConfig", "PipelineConfig", "ContractMeta",
    "MONTH_CODES", "CODE_BY_MONTH", "Q_MONTHS", "WINDOWS", "SEMIVAR_WINDOWS", "GAP_WINDOWS",
    "setup_logging", "get_logger",
]

MONTH_CODES: dict[str, int] = {"H": 3, "M": 6, "U": 9, "Z": 12}
CODE_BY_MONTH: dict[int, str] = {v: k for k, v in MONTH_CODES.items()}
Q_MONTHS: list[int] = sorted(MONTH_CODES.values())
WINDOWS: tuple[int, ...] = (5, 20, 60, 250)
SEMIVAR_WINDOWS: tuple[int, ...] = (5, 20)
GAP_WINDOWS: tuple[int, ...] = (5, 20, 60)

def setup_logging(level: str = "INFO", log_file_path: Path | None = None, file_level: str = "TRACE") -> logging.Logger:
    """Configure structured logging. Call once from main() or CLI only.

    v.3.2: Added optional FileHandler for --log-file support.
    When log_file_path is provided, a FileHandler is added at file_level
    (default TRACE=5, which captures everything including DEBUG).
    Console handler remains at the specified level.
    """
    from si_vol.helpers import TRACE  # ensure TRACE level is registered

    root = logging.getLogger()
    # Avoid duplicate handlers on repeated calls
    if not root.handlers:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, level.upper(), logging.INFO))
        console_handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        root.addHandler(console_handler)
    else:
        # Update existing console handler level
        for h in root.handlers:
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
                h.setLevel(getattr(logging, level.upper(), logging.INFO))

    root.setLevel(logging.DEBUG)  # allow everything through; handlers filter

    # Suppress noisy third-party loggers to WARNING regardless of root level.
    # matplotlib DEBUG emits ~500 lines of font-scoring per dashboard render.
    for _noisy in ("matplotlib", "matplotlib.font_manager", "matplotlib.pyplot"):
        logging.getLogger(_noisy).setLevel(logging.WARNING)

    if log_file_path is not None:
        file_handler = logging.FileHandler(str(log_file_path), encoding="utf-8", mode="a")
        file_level_int = getattr(logging, file_level.upper(), TRACE)
        file_handler.setLevel(file_level_int)
        file_handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        root.addHandler(file_handler)

    return logging.getLogger("si_vol_pipeline")

def get_logger(name: str) -> logging.Logger:
    """Per-module logger factory. Use: log = get_logger(__name__)"""
    return logging.getLogger(name)

@dataclass(frozen=True)
class MoexConfig:
    base_url: str = "https://iss.moex.com/iss"
    board: str = "RFUD"
    retry: int = 3
    timeout: int = 30
    page_size: int = 500
    session_end_minutes: int = 18 * 60 + 45
    session_duration_minutes: int = 8 * 60 + 45

@dataclass(frozen=True)
class VolConfig:
    tdy: int = 252
    history_days: int = 600
    active_phase_days: int = 365
    ewma_spans: tuple[int, ...] = (1, 3, 5, 10, 20)
    lookback_candles: int = 5
    dte_tolerance: int = 5

@dataclass(frozen=True)
class ThresholdConfig:
    semivar_absent: float = 1.1
    semivar_mild: float = 1.3
    semivar_moderate: float = 1.7
    # v.3.1.1L [L.10]: Extreme semivar asymmetry threshold.
    # Ratio >= 3.0 is qualitatively different from "strong" (1.7-3.0):
    # a 5x downside bias implies near-universal downside moves.
    # Old: ratios >= 1.7 all got "strong_downside_bias" — no distinction.
    semivar_extreme: float = 3.0
    # v3.1.1K [K.3]: VoV thresholds changed from annualized % (0.25/0.40)
    # to non-annualized std domain. Old: vol_of_vol returned non-annualized
    # std (~0.014 for Si), but thresholds assumed annualized % (~0.25).
    # Fix: annualize VoV in volatility.py (×√252), so values land in [0.15, 0.60]
    # and these thresholds work correctly.
    vov_stable: float = 0.25        # annualized VoV below → "stable"
    vov_elevated: float = 0.40      # annualized VoV above → "elevated"
    vov_entry_delay: float = 0.35   # unchanged
    kurtosis_platykurtic: float = -1.0
    kurtosis_leptokurtic: float = 1.0
    # Old (v3.1): skew_left: float = -0.5  # v.3.1.2 [L.8]: Too soft for Si — ~85% sessions labeled asymmetric
    # Old (v3.1): skew_right: float = 0.5
    skew_left: float = -0.3   # v.3.1.2 [L.8]: Calibrated for Si realized skew (std≈0.5, mean≈-0.3)
    skew_right: float = 0.3   # v.3.1.2 [L.8]: Now ~40-50% sessions "symmetric" (informative)
    basis_vol_low: float = 0.015
    basis_vol_elevated: float = 0.025
    gap_freq_low: float = 2.0
    gap_freq_elevated: float = 7.0
    premium_sufficient_pp: float = 0.015
    vol_ratio_z_risk: float = -1.5
    roc_fast_cooling: float = -20.0
    roc_accelerating: float = 5.0
    yz_ratio_compression: float = 0.75
    yz_ratio_spike: float = 1.1
    forecast_identity_tol: float = 1e-7
    # v3.0.1D [Cluster D, Error 1.4]: Dead zones for regime classification hysteresis.
    # Without dead zones, a 0.1pp change in percentile rank flips the regime label.
    # Dead zone = half-width of the no-flip zone around each boundary.
    # Example: regime_level_dead_zone=2.0 means level boundary at 20 actually
    # uses 18 for entry (from above) and 22 for exit (from below).
    regime_level_dead_zone: float = 2.0    # pp around level boundaries (20, 65, 90)
    regime_dynamics_dead_zone: float = 0.05  # ratio units around dynamics boundaries (0.75, 1.1)
    # v3.0.1D [Cluster D, Error 1.5b]: Neutral zone for vol_trend near roc5=0.
    # Within ±roc_neutral_zone pp, vol_trend = 'stable' instead of flipping
    # between 'gradual_cooling' and 'warming' on tiny roc5 changes.
    roc_neutral_zone: float = 2.0  # pp dead zone around roc5=0
    # v3.1.1K [K.1]: Expired contract freeze policy.
    # When days_since_expiry > 0, ALL F0 rolling metrics are frozen,
    # not just 5d window. Downstream modules must skip F0 when is_frozen=True.
    expired_freeze_all_windows: bool = True  # True = freeze 5d/20d/60d/250d
    # v.3.1.1L [L.2]: Maximum acceptable Jensen bias correction in pp.
    # When correction > this threshold, the HAR-log forecast is dominated by
    # residual variance, not by the model. Signal that model is unreliable.
    # Old: no sanity check — 9.78pp correction (85% of forecast) went unflagged.
    jensen_max_correction_pp: float = 3.0
    # v.3.1.1L [L.13]: Minimum total observations (n_down + n_up) for reliable
    # semivariance asymmetry classification. Below this threshold, the label
    # is degraded from "strong_downside_bias" to "possible_downside_bias".
    # Old: n_down=2, n_up=3 (5 obs) → "strong_downside_bias" — statistically invalid.
    semivar_low_sample_n: int = 8
    # v.3.1.2 [L.1]: EWMA vs YZ_20d structural identity tolerance.
    # When relative difference < this threshold, EWMA and YZ_20d are structurally identical.
    ewma_yz20d_identity_tol: float = 0.005  # 0.5% relative difference = structural identity
    # v.3.1.2 [L.12]: YZ/CC horizon inversion threshold.
    # When YZ and CC show opposite direction trends at same horizon, flag inversion.
    yz_cc_direction_inversion_flag: bool = True
    # v.3.1.2 [M.2]: QR-OLS divergence threshold in %.
    # When QR median diverges from OLS point by more than this, flag divergence.
    qr_ols_divergence_threshold_pct: float = 15.0
    # v.3.1.2 [M.1]: Default trimming percentage for k-calibration.
    k_calibration_trim_pct: float = 0.05  # trim 5% from each tail of coverage

@dataclass
class PipelineConfig:
    moex: MoexConfig = field(default_factory=MoexConfig)
    vol: VolConfig = field(default_factory=VolConfig)
    thr: ThresholdConfig = field(default_factory=ThresholdConfig)
    out_dir: Path = field(default_factory=lambda: Path("./data/output"))
    timezone: str = "Europe/Moscow"
    gap_sigma_bins: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, float("inf"))
    gap_sigma_labels: tuple[str, ...] = ("0.0-0.25σ", "0.25-0.5σ", "0.5-0.75σ", "0.75-1.0σ", "≥1.0σ")

    @property
    def chart_dir(self) -> Path:
        return self.out_dir / "charts"

    def makedirs(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.chart_dir.mkdir(parents=True, exist_ok=True)

@dataclass
class ContractMeta:
    ticker: str
    expiry: date

    @property
    def symbol(self) -> str:
        return self.ticker
