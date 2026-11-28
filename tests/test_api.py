"""API tests: the FastAPI backend over the agent and the corpus."""

from __future__ import annotations


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "agent": "quant-research-agent"}


def test_domains(client):
    response = client.get("/api/domains")
    assert response.status_code == 200
    domains = response.json()
    assert [d["domain_id"] for d in domains] == ["momentum", "volatility", "macro", "execution"]
    assert sum(d["asset_count"] for d in domains) == 105


def test_assets_list(client):
    response = client.get("/api/assets")
    assert response.status_code == 200
    assets = response.json()
    assert len(assets) == 105
    assert all("accuracy_threshold" in asset for asset in assets)


def test_asset_detail_and_404(client):
    response = client.get("/api/assets/RN-MO-01")
    assert response.status_code == 200
    assert response.json()["asset_id"] == "RN-MO-01"
    assert response.json()["domain"] == "momentum"
    assert client.get("/api/assets/NOPE").status_code == 404


def test_cases_list_is_the_frozen_48(client):
    response = client.get("/api/cases")
    assert response.status_code == 200
    cases = response.json()
    assert len(cases) == 48
    assert cases[0]["case_id"] == "QR-001"
    assert cases[0]["decision"] == "PROPOSE"


def test_intake_creates_a_case(client):
    response = client.post(
        "/api/intake",
        json={
            "request_text": "What is the Q3 factor decay reading?",
            "requester_id": "REQ-01",
            "domain": "momentum",
            "freshness_target_days": 7,
        },
    )
    assert response.status_code == 201
    body = response.json()
    assert body["case_id"].startswith("UI-")
    assert body["decision"] == "PROPOSE"
    assert body["published"] is True
    assert body["applied"] is False
    assert body["sent"] is False


def test_intake_rejects_unknown_requester_and_empty_text(client):
    bad_requester = client.post(
        "/api/intake",
        json={
            "request_text": "What is the Q3 factor decay reading?",
            "requester_id": "REQ-99",
            "domain": "momentum",
            "freshness_target_days": 7,
        },
    )
    assert bad_requester.status_code == 422
    empty = client.post(
        "/api/intake",
        json={
            "request_text": "   ",
            "requester_id": "REQ-01",
            "domain": "momentum",
            "freshness_target_days": 7,
        },
    )
    assert empty.status_code == 422


def test_publish_then_pause_requires_gate_2(client):
    created = client.post(
        "/api/intake",
        json={
            "request_text": "What is the central bank guidance?",
            "requester_id": "REQ-03",
            "domain": "macro",
            "freshness_target_days": 30,
        },
    ).json()
    case_id = created["case_id"]
    assert created["decision"] == "PROPOSE"
    # A HOLD case cannot be published.
    assert client.post("/api/cases/QR-027/publish").status_code == 409
    published = client.post(f"/api/cases/{case_id}/publish")
    assert published.status_code == 200
    assert published.json()["applied"] is True
    assert published.json()["sent"] is True
    paused = client.post(f"/api/cases/{case_id}/pause")
    assert paused.status_code == 200
    assert paused.json()["paused"] is True
    # Pausing again is a conflict.
    assert client.post(f"/api/cases/{case_id}/pause").status_code == 409


def test_retrieval_comparison(client):
    response = client.get("/api/retrieval")
    assert response.status_code == 200
    body = response.json()
    assert body["cases"] == 12
    strategies = body["strategies"]
    assert set(strategies) == {"keyword", "vector", "hybrid"}
    # Measured on the frozen set: synonym-aware vector is the best
    # single strategy; keyword and RRF hybrid both miss the four
    # synonym-form cases.
    assert strategies["keyword"]["recall@10"] == 0.6667
    assert strategies["vector"]["recall@10"] == 1.0
    assert strategies["hybrid"]["recall@10"] == 0.6667


def test_case_detail_404(client):
    assert client.get("/api/cases/NOPE").status_code == 404
