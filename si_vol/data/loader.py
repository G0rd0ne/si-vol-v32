"""MOEX ISS candle downloader with pagination. v.3.2"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd

from si_vol.config import MoexConfig, VolConfig
from si_vol.data.validation import validate_ohlcv
from si_vol.exceptions import MoexError, MoexParsingError
from si_vol.moex.client import MoexClient
from si_vol.config import ContractMeta, get_logger

__all__ = ["moex_load_candles", "load_all_candles", "load_historical_dataset"]

log = get_logger(__name__)


def moex_load_candles(
    client: MoexClient,
    cfg: MoexConfig,
    secid: str,
    date_from: str,
    date_till: str,
) -> pd.DataFrame:
    """Downloads daily candles with pagination."""
    empty = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    frames = []
    start = 0
    while True:
        url = f"{cfg.base_url}/engines/futures/markets/forts/boards/{cfg.board}/securities/{secid}/candles.json"
        params = {"from": date_from, "till": date_till, "interval": 24, "start": start, "iss.meta": "off"}
        try:
            r = client.get(url, params)
        except MoexError as exc:
            log.error("Failed to load candles for %s: %s", secid, exc)
            return empty

        block = r.json().get("candles", {})
        data = block.get("data", [])
        cols = block.get("columns", [])
        if not data:
            break

        chunk = pd.DataFrame(data, columns=cols)
        frames.append(chunk)
        start += len(chunk)
        if len(chunk) < cfg.page_size:
            break

    if not frames:
        log.debug("No candles: %s (%s → %s)", secid, date_from, date_till)
        return empty

    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.upper() for c in df.columns]
    dt_col = next((c for c in ("BEGIN", "TRADEDATE", "DATE", "END") if c in df.columns), None)
    if not dt_col:
        raise MoexParsingError(f"No date column for {secid}: {list(df.columns)}")

    ts = pd.to_datetime(df[dt_col], errors="coerce")
    normalized = pd.DataFrame({
        "date": ts.dt.date,
        "open":   pd.to_numeric(df["OPEN"],   errors="coerce"),
        "high":   pd.to_numeric(df["HIGH"],   errors="coerce"),
        "low":    pd.to_numeric(df["LOW"],    errors="coerce"),
        "close":  pd.to_numeric(df["CLOSE"],  errors="coerce"),
        "volume": pd.to_numeric(df.get("VOLUME", df.get("VALUE", pd.Series(dtype="float64"))), errors="coerce"),
    })
    result = validate_ohlcv(normalized, secid)
    result["date"] = pd.to_datetime(result["date"])
    log.debug("Loaded %d bars for %s", len(result), secid)
    return result


def load_all_candles(
    contracts: dict[str, ContractMeta],
    today: date,
    client: MoexClient,
    cfg: MoexConfig,
    vol_cfg: VolConfig,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Downloads OHLCV for all contracts."""
    today_str = today.isoformat()
    ohlcv: dict[str, pd.DataFrame] = {}
    expired_ohlcv: dict[str, pd.DataFrame] = {}
    for role in ("F1", "F2"):
        t = contracts[role].ticker
        start = (today - timedelta(days=vol_cfg.history_days)).isoformat()
        log.info("Downloading %s: %s", role, t)
        ohlcv[role] = moex_load_candles(client, cfg, t, start, today_str)
        log.info("  %d bars", len(ohlcv[role]))

    hist_roles = sorted([r for r in contracts if r not in ("F1", "F2")], key=lambda x: contracts[x].expiry)
    for role in hist_roles:
        t = contracts[role].ticker
        exp = contracts[role].expiry
        start = (exp - timedelta(days=vol_cfg.active_phase_days)).isoformat()
        end = exp.isoformat()
        log.info("Downloading %s: %s (active phase)", role, t)
        df = moex_load_candles(client, cfg, t, start, end)
        expired_ohlcv[role] = df
        log.info("  %d bars", len(df))

    if "F0" in contracts:
        ohlcv["F0"] = expired_ohlcv.get("F0", pd.DataFrame())

    return ohlcv, expired_ohlcv


# 233fix-dataset: Load historical parquet dataset for HAR calibration
def load_historical_dataset(
    parquet_path: str | None = None,
) -> pd.DataFrame:
    """Load historical Si contract dataset from parquet file.

    The dataset contains OHLCV + OI data for Si futures contracts
    from 2007 to present. Used to build a long continuous RV series
    for HAR model calibration instead of relying on the short F1 series.

    233fix-dataset: Returns a DataFrame with columns:
    - contract, secid, trade_date, expiration_date, days_to_expiration
    - open, high, low, close, volume, openposition
    - near_contract, near_contract_oi, total_si_oi, oi_rank_on_date
    - roll_date, contango_basis, prev_contract, next_contract

    Parameters
    ----------
    parquet_path : path to the parquet file. If None, uses default
                   location at <repo_root>/dataset/100_dataset.parquet.

    Returns
    -------
    pd.DataFrame with full historical data, or empty DataFrame if not found.
    """
    from pathlib import Path as _Path

    if parquet_path is None:
        # Default: look in repo root / dataset /
        repo_root = _Path(__file__).resolve().parent.parent.parent
        parquet_path = str(repo_root / "dataset" / "100_dataset.parquet")

    path = _Path(parquet_path)
    if not path.exists():
        log.warning("233fix-dataset: Historical parquet not found at %s", parquet_path)
        return pd.DataFrame()

    try:
        df = pd.read_parquet(path)
        log.info("233fix-dataset: Loaded %d rows from %s", len(df), path.name)
        return df
    except Exception as exc:
        log.warning("233fix-dataset: Failed to load parquet: %s", exc)
        return pd.DataFrame()


def build_near_contract_ohlcv(historical_df: pd.DataFrame) -> pd.DataFrame:
    """Build continuous near-contract OHLCV DataFrame from historical dataset.

    Selects rows with oi_rank_on_date=1 (most liquid contract each day)
    and returns a DataFrame compatible with the pipeline OHLCV format.

    233fix-dataset: This produces a continuous price series suitable for
    computing Rogers-Satchell daily variance over the full history.

    Parameters
    ----------
    historical_df : DataFrame from load_historical_dataset().

    Returns
    -------
    pd.DataFrame with columns [date, open, high, low, close, volume],
    sorted by date, with near-contract data only.
    """
    if historical_df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    near = historical_df[historical_df["oi_rank_on_date"] == 1.0].copy()

    if near.empty:
        log.warning("233fix-dataset: No near-contract (oi_rank=1) data found")
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    near = near.sort_values("trade_date").reset_index(drop=True)

    # Filter out rows with zero close (no trade)
    near = near[near["close"] > 0]

    result = pd.DataFrame({
        "date": pd.to_datetime(near["trade_date"]),
        "open": near["open"].astype(float),
        "high": near["high"].astype(float),
        "low": near["low"].astype(float),
        "close": near["close"].astype(float),
        "volume": near["volume"].astype(float),
    }).dropna(subset=["date", "open", "high", "low", "close"])

    log.info(
        "233fix-dataset: Built near-contract OHLCV: %d bars, %s to %s",
        len(result),
        result["date"].min().strftime("%Y-%m-%d") if len(result) > 0 else "N/A",
        result["date"].max().strftime("%Y-%m-%d") if len(result) > 0 else "N/A",
    )
    return result
