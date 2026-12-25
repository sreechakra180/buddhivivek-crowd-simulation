import pytest
import json
from uuid import uuid4
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    """Create TestClient after conftest patches are active."""
    from app.main import app
    with TestClient(app, headers={"X-API-Key": "your_jwt_secret_here"}) as c:
        yield c


# ─── Test 1: POST /simulate with valid cricket news ─────────────────────────

def test_create_simulation_valid(client):
    """POST /simulate with valid cricket document — assert 200 + simulation_id."""
    body = {
        "document": (
            "Virat Kohli scored a stunning century in the IPL 2025 opener at "
            "Wankhede Stadium. The match between Mumbai Indians and Chennai "
            "Super Kings drew record crowds and viewership numbers across India."
        ),
        "domain": "sports",
        "agent_count": 10,
        "rounds": 10,
    }
    response = client.post("/api/v1/simulate/", json=body)
    assert response.status_code == 200

    data = response.json()
    assert data["success"] is True
    assert "simulation_id" in data["data"]
    assert data["data"]["status"] == "pending"


# ─── Test 2: POST /simulate with short document ────────────────────────────

def test_create_simulation_short_document(client):
    """POST /simulate with document < 50 chars — assert 422."""
    body = {
        "document": "Too short",
        "domain": "general",
    }
    response = client.post("/api/v1/simulate/", json=body)
    assert response.status_code == 422


# ─── Test 3: GET /simulate/{id} with fake id ────────────────────────────────

def test_get_simulation_not_found(client):
    """GET /simulate/{fake_id} — assert 404."""
    fake_id = str(uuid4())
    response = client.get(f"/api/v1/simulate/{fake_id}")
    assert response.status_code == 404


# ─── Test 4: GET /health ────────────────────────────────────────────────────

def test_health_check(client):
    """GET /health — assert 200 + status=ok."""
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data


from unittest.mock import patch, MagicMock, AsyncMock

# ─── Test 5: POST /benchmark/{id}/score ──────────────────────────────────────

@patch("app.api.routes.benchmark.score_prediction", new_callable=AsyncMock)
def test_score_prediction_endpoint(mock_score, client):
    """Mock a completed simulation score — assert accuracy_score present."""
    mock_score.return_value = {
        "simulation_id": "test_sim",
        "predicted_outcome": "India wins",
        "actual_outcome": "India wins by 30 runs",
        "accuracy_score": 0.85,
        "reasoning": "Close match to prediction",
    }

    response = client.post(
        "/api/v1/benchmark/test_sim/score",
        json={"actual_outcome": "India wins by 30 runs"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert "accuracy_score" in data["data"]
    assert data["data"]["accuracy_score"] == 0.85


# ─── Test 6: POST /inject on non-running simulation ─────────────────────────

def test_inject_non_running_simulation(client):
    """POST /inject on a pending sim — assert error response."""
    body = {
        "document": (
            "A significant financial event has occurred in the Indian stock market "
            "today as the Sensex dropped 1000 points amid global uncertainty and "
            "fears of a trade war between major economies."
        ),
        "domain": "finance",
        "agent_count": 10,
        "rounds": 10,
    }
    create_resp = client.post("/api/v1/simulate/", json=body)
    sim_id = create_resp.json()["data"]["simulation_id"]

    inject_body = {
        "simulation_id": sim_id,
        "message": "I think the market will recover!",
        "persona": {
            "name": "Test Human",
            "profession": "Trader",
            "emotion_bias": "optimistic",
        },
    }
    response = client.post("/api/v1/inject/", json=inject_body)
    data = response.json()
    assert data["success"] is False
    assert data["error"] is not None


# ─── Test 7: Rate limiter configured + root endpoint ────────────────────────

def test_rate_limiter_and_root(client):
    """Verify rate limiter is attached and root endpoint works."""
    from app.main import app
    assert hasattr(app.state, "limiter"), "Rate limiter should be attached"

    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "BuddhiVivek API"
