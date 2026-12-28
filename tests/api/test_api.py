from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from neuralroute.api.app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module):
    monkeypatch_module.chdir(tmp_path_factory.mktemp("api"))
    app = create_app()
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_ready_lists_model_ids(client):
    r = client.get("/ready")
    assert r.status_code == 200
    assert set(r.json()["model_ids"]) == {"local-cheap", "local-balanced", "local-strong"}


def test_route_returns_eligible_selection(client):
    r = client.post("/route", json={"task_type": "code", "difficulty": 0.7})
    assert r.status_code == 200
    body = r.json()
    assert (
        body["selected_model"] in {"local-cheap", "local-balanced", "local-strong"}
        or body["selected_model"] is None
    )
    assert len(body["candidates"]) == 3


def test_route_respects_max_cost_constraint(client):
    r = client.post("/route", json={"task_type": "qa", "difficulty": 0.3, "max_cost_usd": 0.00001})
    assert r.status_code == 200
    body = r.json()
    for c in body["candidates"]:
        if c["estimated_cost_usd"] is not None and c["estimated_cost_usd"] > 0.00001:
            assert c["eligible"] is False


def test_route_rejects_oversized_request(client):
    r = client.post("/route", json={"task_type": "qa", "length_tokens": 10_000_000})
    assert r.status_code == 422


def test_routing_decision_lookup_roundtrip(client):
    r1 = client.post("/route", json={"task_type": "qa"})
    request_id = r1.json()["request_id"]
    r2 = client.get(f"/routing/{request_id}")
    assert r2.status_code == 200
    assert r2.json()["request_id"] == request_id


def test_routing_lookup_missing_id_returns_404(client):
    r = client.get("/routing/does-not-exist")
    assert r.status_code == 404


def test_infer_executes_selected_model(client):
    r = client.post("/infer", json={"task_type": "qa", "difficulty": 0.2})
    assert r.status_code == 200
    body = r.json()
    assert body["success"] is True
    assert 0.0 <= body["quality"] <= 1.0
    assert body["latency_s"] > 0


def test_models_endpoint_lists_all_candidates(client):
    r = client.get("/models")
    assert r.status_code == 200
    ids = {m["model_id"] for m in r.json()}
    assert ids == {"local-cheap", "local-balanced", "local-strong"}


def test_model_detail_404_for_unknown_id(client):
    r = client.get("/models/does-not-exist")
    assert r.status_code == 404


def test_metrics_endpoint_is_prometheus_text(client):
    client.post("/route", json={"task_type": "qa"})
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "neuralroute_routing_decisions_total" in r.text


def test_infer_reports_an_exceeded_deadline(client):
    r = client.post("/infer", json={"task_type": "code", "difficulty": 0.9, "deadline_s": 0.001})
    assert r.status_code == 200
    assert r.json()["success"] is False
    assert r.json()["failure_kind"] == "deadline_exceeded"
    # An impatient caller must not hurt the model's record.
    model = r.json()["decision"]["selected_model"]
    assert client.get(f"/models/{model}").json()["error_rate"] == 0.0


@pytest.mark.parametrize("limits", [{"max_retries": -1}, {"max_retries": 6}, {"deadline_s": 0}])
def test_infer_rejects_out_of_range_limits(client, limits):
    assert client.post("/infer", json=limits).status_code == 422


def test_error_history_expires_after_the_configured_time(tmp_path, monkeypatch, small_model):
    from neuralroute.api import app as app_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NEURALROUTE_HEALTH_MAX_AGE_SECONDS", "120")
    monkeypatch.setattr(app_module, "_load_or_train_model", lambda seed: small_model)
    app = create_app()
    with TestClient(app):
        tracker = app.state.neuralroute.health_registry.get("local-strong")
        assert tracker.max_age_s == 120
