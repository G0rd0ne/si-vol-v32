"""v.3.2"""
import pytest
import responses
import requests
from si_vol.moex.client import MoexClient
from si_vol.config import MoexConfig
from si_vol.exceptions import MoexHTTPError, MoexNetworkError

MOCK_URL = "https://iss.moex.com/iss/test.json"
MOCK_JSON = {"status": "ok"}


@pytest.fixture
def cfg():
    return MoexConfig(retry=2, timeout=5)


@responses.activate
def test_get_success(cfg):
    responses.add(responses.GET, MOCK_URL, json=MOCK_JSON, status=200)
    client = MoexClient(cfg)
    r = client.get(MOCK_URL)
    assert r.status_code == 200
    assert r.json() == MOCK_JSON
    client.close()


@responses.activate
def test_get_retry_503_succeeds(cfg):
    responses.add(responses.GET, MOCK_URL, status=503)
    responses.add(responses.GET, MOCK_URL, json=MOCK_JSON, status=200)
    client = MoexClient(cfg)
    r = client.get(MOCK_URL)
    assert r.status_code == 200
    client.close()


@responses.activate
def test_get_retry_exhausted(cfg):
    # With raise_on_status=False, urllib3 returns the last 503 response.
    # r.raise_for_status() then raises HTTPError, which we wrap as MoexHTTPError.
    responses.add(responses.GET, MOCK_URL, status=503)
    responses.add(responses.GET, MOCK_URL, status=503)
    responses.add(responses.GET, MOCK_URL, status=503)
    client = MoexClient(cfg)
    with pytest.raises(MoexHTTPError) as exc_info:
        client.get(MOCK_URL)
    assert exc_info.value.status_code == 503
    client.close()


@responses.activate
def test_get_404_raises_moex_http_error(cfg):
    responses.add(responses.GET, MOCK_URL, status=404)
    client = MoexClient(cfg)
    with pytest.raises(MoexHTTPError) as exc_info:
        client.get(MOCK_URL)
    assert exc_info.value.status_code == 404
    assert exc_info.value.url == MOCK_URL
    client.close()


@responses.activate
def test_get_500_raises_moex_http_error_with_status(cfg):
    responses.add(responses.GET, MOCK_URL, status=500)
    client = MoexClient(cfg)
    with pytest.raises(MoexHTTPError) as exc_info:
        client.get(MOCK_URL)
    assert exc_info.value.status_code == 500
    client.close()


def test_context_manager(cfg):
    with MoexClient(cfg) as client:
        assert isinstance(client, MoexClient)
    # object persists, session closed internally
    assert client._session is not None


def test_timeout_config(cfg):
    with MoexClient(cfg) as client:
        assert client._cfg.timeout == cfg.timeout


def test_moex_http_error_is_catchable_as_moex_network_base(cfg):
    """MoexHTTPError and MoexNetworkError are both catchable as MoexError."""
    from si_vol.exceptions import MoexError
    exc_http = MoexHTTPError("http fail", status_code=503, url=MOCK_URL)
    exc_net = MoexNetworkError("net fail")
    assert isinstance(exc_http, MoexError)
    assert isinstance(exc_net, MoexError)
