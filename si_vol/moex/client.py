"""MOEX ISS HTTP client with urllib3.Retry-based retries and connection pooling. v.3.2"""
from __future__ import annotations

from typing import Optional

import requests
from requests.adapters import HTTPAdapter
from requests.exceptions import RetryError
from urllib3.util.retry import Retry

from si_vol import ENGINE_VERSION
from si_vol.config import MoexConfig, get_logger
from si_vol.exceptions import MoexHTTPError, MoexNetworkError

__all__ = ["MoexClient"]

log = get_logger(__name__)


class MoexClient:
    """MOEX ISS HTTP client. Uses urllib3.Retry for robust retry handling."""

    def __init__(self, cfg: MoexConfig) -> None:
        self._cfg = cfg
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": f"si-vol-analytics/{ENGINE_VERSION} (python-requests)"
        })
        retry = Retry(
            total=cfg.retry,
            backoff_factor=1.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=8)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    def __enter__(self) -> "MoexClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def get(self, url: str, params: Optional[dict[str, object]] = None) -> requests.Response:
        try:
            r = self._session.get(url, params=params, timeout=self._cfg.timeout)
            r.raise_for_status()
            return r
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            log.error(
                "HTTP error %s: %s | params=%s",
                status if status is not None else "unknown",
                url,
                params,
            )
            raise MoexHTTPError(
                f"HTTP error for URL: {url}",
                status_code=status,
                url=url,
            ) from exc
        except RetryError as exc:
            log.error("Retries exhausted: %s | params=%s", url, params)
            raise MoexNetworkError(f"Max retries exceeded for URL: {url}") from exc
        except requests.RequestException as exc:
            log.error("Network error: %s | params=%s", url, params)
            raise MoexNetworkError(f"HTTP request failed for URL: {url}: {exc}") from exc

    def close(self) -> None:
        self._session.close()
