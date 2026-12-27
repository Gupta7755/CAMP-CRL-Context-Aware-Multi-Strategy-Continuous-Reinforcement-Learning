"""Settings used when the backend is hosted publicly (no SUMO needed)."""

import pytest
from fastapi.testclient import TestClient

from camp_crl.api.app import DEFAULT_CONFIG, create_app


def make_client(tmp_path, **kw):
    return TestClient(create_app(DEFAULT_CONFIG, tmp_path / "out", tmp_path / "cameras.local.json", **kw))


@pytest.mark.parametrize("method,path", [
    ("PUT", "/api/config"), ("POST", "/api/config/reset"), ("POST", "/api/experiments/run"),
    ("POST", "/api/experiments/x/cancel"), ("PUT", "/api/cameras/N"), ("DELETE", "/api/cameras/N"),
    ("POST", "/api/cameras/N/test"),
])
def test_public_demo_blocks_shared_state(tmp_path, method, path):
    with make_client(tmp_path, public_demo=True) as c:
        r = c.request(method, path, json={"source": "http://169.254.169.254/"})
    assert r.status_code == 403 and "public demo" in r.json()["detail"]
    assert not (tmp_path / "cameras.local.json").exists()


def test_public_demo_keeps_viewing_and_live_runs(tmp_path):
    with make_client(tmp_path, public_demo=True) as c:
        assert c.get("/api/config").status_code == 200
        assert c.post("/api/simulation/stop").status_code == 200
        # reaches normal validation instead of the guard
        assert c.post("/api/simulation/start", json={"controller": "camp_rule", "scenario": "nope"}).status_code == 422
        with c.websocket_connect("/ws/telemetry") as ws:
            assert ws.receive_json()["type"] == "heartbeat"


def test_local_mode_is_not_restricted(tmp_path, monkeypatch):
    monkeypatch.delenv("CAMP_PUBLIC_DEMO", raising=False)
    with make_client(tmp_path) as c:
        assert c.post("/api/config/reset").status_code == 200


def test_settings_come_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("CAMP_PUBLIC_DEMO", "1")
    monkeypatch.setenv("CAMP_CORS_ORIGINS", "https://demo.vercel.app/, https://example.com")
    with make_client(tmp_path) as c:
        blocked = c.post("/api/config/reset", headers={"Origin": "https://demo.vercel.app"})
        other = c.get("/api/config", headers={"Origin": "https://evil.example"})
    assert blocked.status_code == 403
    # the browser can only show the reason if the error also carries the CORS header
    assert blocked.headers["access-control-allow-origin"] == "https://demo.vercel.app"
    assert "access-control-allow-origin" not in other.headers
