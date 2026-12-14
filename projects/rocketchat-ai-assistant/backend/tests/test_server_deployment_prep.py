"""Regression checks for configurable public URLs and server preflight."""
import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient

from app.rocketchat import workspace
from app.rocketchat.review_app import app


def test_review_url_uses_configured_public_origin(monkeypatch):
    monkeypatch.setattr(workspace, "REVIEW_PUBLIC_URL", "https://reports.company.test")
    assert workspace.review_url("draft 1") == "https://reports.company.test/#draft%201"
    assert workspace.review_url() == "https://reports.company.test"


def test_public_config_exposes_only_public_urls():
    with TestClient(app) as client:
        response = client.get("/api/review/public-config")
    assert response.status_code == 200
    assert set(response.json()) == {"chat_url", "review_url"}
    assert response.json()["chat_url"] == workspace.PUBLIC_URL


def test_server_preflight_rejects_demo_values():
    path = Path(__file__).resolve().parents[2] / "rocketchat" / "server_preflight.py"
    spec = importlib.util.spec_from_file_location("server_preflight", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    example = module.read_env(path.with_name("server.env.example"))
    errors = module.check(example)
    assert errors
    assert any("real company domain" in error for error in errors)
    assert all("replace-with-random-secret" not in error for error in errors)
