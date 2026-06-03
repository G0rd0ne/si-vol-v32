"""MOEX futures contract identification and ticker parsing. v.3.2"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Optional

import requests

from si_vol.config import CODE_BY_MONTH, MoexConfig, Q_MONTHS, get_logger
from si_vol.exceptions import AnalyticsError, MoexHTTPError, MoexNetworkError, MoexParsingError
from si_vol.moex.client import MoexClient

__all__ = [
    "MoexClient", "make_ticker", "parse_ticker", "_third_thursday",
    "fetch_lsttrade", "identify_contracts",
]

log = get_logger(__name__)

MONTH_CODES = {v: k for k, v in CODE_BY_MONTH.items()}

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Candidate column names for the date value, in priority order.
_VALUE_KEYS = ("value", "VALUE", "value_date", "VALUE_DATE")
# Candidate column names for the row name/identifier field.
_NAME_KEYS = ("name", "NAME")


def _parse_yyyymmdd(s: object) -> Optional[date]:
    """Return a date if *s* is a non-empty YYYY-MM-DD string, else None."""
    if not isinstance(s, str) or not _DATE_RE.match(s):
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        return None


def make_ticker(month: int, year: int) -> str:
    return f"Si{CODE_BY_MONTH[month]}{year % 10}"


def parse_ticker(secid: str, today: date) -> tuple[int, int]:
    """Parse futures ticker like 'SiM6' into (month, year).

    Year disambiguation uses a sliding window [today.year - 2, today.year + 5]:
    - Lower bound: contracts older than 2 years are assumed to be from the next decade
      (e.g., in 2026, 'SiM4' is 2024, not 2014; 'SiM3' is 2033, not 2023)
    - Upper bound: contracts more than 5 years in the future are assumed to be from
      the previous decade (e.g., in 2026, 'SiM9' is 2029, not 2039)

    The lower-bound adjustment takes priority over the upper-bound adjustment
    (only one branch of the if/elif is ever executed), so a digit that falls
    below the lower bound is always shifted forward by one decade, even if the
    result exceeds the upper bound.  This is intentional: we prefer a near-future
    contract over a distant-past one when the decade digit is ambiguous.

    This window covers the typical futures contract lifecycle (3-6 months active
    trading, plus historical contracts up to 2 years back).

    Args:
        secid: Ticker like 'SiM6', 'SiU7', etc.
        today: Reference date for year disambiguation.

    Returns:
        (month, year) tuple.

    Raises:
        ValueError: If ticker format is invalid.
    """
    if len(secid) < 3:
        raise ValueError(f"Invalid ticker format: {secid!r} (too short)")

    code, digit_str = secid[-2], secid[-1]
    if code not in MONTH_CODES:
        raise ValueError(f"Invalid month code in ticker {secid!r}: {code!r}")

    month = MONTH_CODES[code]
    try:
        digit = int(digit_str)
    except ValueError:
        raise ValueError(f"Invalid year digit in ticker {secid!r}: {digit_str!r}")

    decade_base = (today.year // 10) * 10
    year = decade_base + digit

    # Sliding window: [today.year - 2, today.year + 5]
    # This covers the practical range for active and recently expired futures.
    if year < today.year - 2:
        year += 10
    elif year > today.year + 5:
        year -= 10

    return month, year


def _third_thursday(year: int, month: int) -> date:
    first = date(year, month, 1)
    first_thu = first + timedelta(days=(3 - first.weekday()) % 7)
    return first_thu + timedelta(weeks=2)


def fetch_lsttrade(client: MoexClient, cfg: MoexConfig, secid: str) -> Optional[date]:
    """Fetch the last trading date for *secid* from MOEX ISS.

    Parses ``description.columns`` / ``description.data`` robustly:
    - Builds a per-row dict when column names are available.
    - Tries multiple candidate keys for the date value.
    - Falls back to positional indices (row[1], then row[2]) when columns are
      absent or the expected keys are not found.
    - Returns ``None`` (and logs a warning/debug message) on any failure.
    """
    url = f"{cfg.base_url}/securities/{secid}.json"
    try:
        r = client.get(url, {"iss.meta": "off"})
        payload = r.json()
        description = payload.get("description", {})
        columns: list = description.get("columns", [])
        data: list = description.get("data", [])

        for row in data:
            if not isinstance(row, (list, tuple)):
                continue

            # ── Build a column-keyed dict when columns are present ──────────
            if columns:
                row_dict: dict = dict(zip(columns, row))

                # Identify the row by its name field.
                row_name = None
                for nk in _NAME_KEYS:
                    if nk in row_dict:
                        row_name = row_dict[nk]
                        break

                if row_name != "LSTTRADE":
                    continue

                # Try candidate value keys first.
                date_str: Optional[str] = None
                for vk in _VALUE_KEYS:
                    candidate = row_dict.get(vk)
                    if isinstance(candidate, str) and _DATE_RE.match(candidate):
                        date_str = candidate
                        break

                # Positional fallback: try row[1] then row[2].
                if date_str is None:
                    for pos in (1, 2):
                        if pos < len(row):
                            candidate = row[pos]
                            if isinstance(candidate, str) and _DATE_RE.match(candidate):
                                date_str = candidate
                                break

                if date_str is None:
                    log.debug(
                        "LSTTRADE row found for %s but no valid date extracted; row=%r",
                        secid, row,
                    )
                    return None

                parsed = _parse_yyyymmdd(date_str)
                if parsed is None:
                    log.warning(
                        "LSTTRADE date string %r for %s does not match YYYY-MM-DD",
                        date_str, secid,
                    )
                    return None
                return parsed

            else:
                # ── No columns: pure positional parsing ─────────────────────
                # Expect row[0] == "LSTTRADE"; date in row[1] or row[2].
                if len(row) < 2 or row[0] != "LSTTRADE":
                    continue
                for pos in (1, 2):
                    if pos < len(row):
                        parsed = _parse_yyyymmdd(row[pos])
                        if parsed is not None:
                            return parsed
                log.debug(
                    "LSTTRADE row found for %s (no columns) but no valid date; row=%r",
                    secid, row,
                )
                return None

    except (MoexHTTPError, MoexNetworkError) as exc:
        log.warning("MOEX request failed for %s: %s", secid, exc)
        return None
    except (MoexParsingError, ValueError) as exc:
        log.warning("LSTTRADE parsing failed for %s: %s", secid, exc)
        return None

    return None


def get_expiry(client: MoexClient, cfg: MoexConfig, secid: str, today: date) -> date:
    real = fetch_lsttrade(client, cfg, secid)
    if real:
        log.debug("%s LSTTRADE = %s", secid, real)
        return real
    m, y = parse_ticker(secid, today)
    est = _third_thursday(y, m)
    log.debug("%s estimated = %s", secid, est)
    return est


def identify_contracts(client: MoexClient, cfg: MoexConfig, today: date) -> dict:
    """Identifies F1, F2, F0..F-10. O(N log N)."""
    from si_vol.config import ContractMeta
    pairs = [(y, m) for y in range(today.year - 5, today.year + 3) for m in Q_MONTHS]
    tickers = [make_ticker(m, y) for y, m in pairs]
    expiries = {t: get_expiry(client, cfg, t, today) for t in tickers}
    ordered = sorted(expiries.items(), key=lambda x: x[1])
    f1_idx = next((i for i, (_, exp) in enumerate(ordered) if exp >= today), None)
    if f1_idx is None:
        raise AnalyticsError("No active Si contract found")

    result = {}
    for offset, role in [(0, "F1"), (1, "F2")]:
        idx = f1_idx + offset
        if idx < len(ordered):
            result[role] = ContractMeta(ticker=ordered[idx][0], expiry=ordered[idx][1])
    for offset in range(1, 12):
        role = "F0" if offset == 1 else f"F-{offset-1}"
        idx = f1_idx - offset
        if idx >= 0:
            result[role] = ContractMeta(ticker=ordered[idx][0], expiry=ordered[idx][1])

    for req in ("F0", "F1", "F2"):
        if req not in result:
            raise AnalyticsError(f"Cannot identify {req} contract for {today}")
    return result
