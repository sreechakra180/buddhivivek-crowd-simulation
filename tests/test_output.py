import pytest
import json
from uuid import uuid4
from unittest.mock import patch, MagicMock, AsyncMock
from app.output.report import generate_report, REQUIRED_KEYS
from app.output.formatter import (
    success_response,
    error_response,
    format_agent_list,
    format_benchmark,
)


# ─── Mock Redis fixture ──────────────────────────────────────────────────────

# Redis mocking handled by conftest.py


# ─── Test 1: generate_report ────────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.output.report.call_llm_json", new_callable=AsyncMock)
async def test_generate_report(mock_call):
    """Run with mock simulation_result and 5 agents, assert all required keys."""
    # Mock Claude report synthesis
    mock_report = {
        "executive_summary": "The simulation shows a strong bullish sentiment.",
        "predicted_outcome": "Market will rally 5% in the next week.",
        "confidence": 0.78,
        "confidence_reasoning": "Strong consensus among analysts.",
        "key_narratives": ["Bull run", "Tech sector growth", "Rate cuts expected"],
        "dissenting_views": ["Recession fears", "Overvaluation risk"],
        "key_influencers": ["Analyst A - market leader", "Trader B - contrarian", "Journalist C"],
        "inflection_points": ["Round 3 - major shift", "Round 7 - consensus formed"],
        "domain_specific_insight": "Finance sector showing strong momentum.",
        "recommended_actions": ["Buy tech stocks", "Hedge with bonds", "Monitor rate decisions"],
        "risk_factors": ["Geopolitical tension", "Unexpected rate hike"],
    }
    mock_call.return_value = mock_report

    agents = [
        {
            "id": str(uuid4()),
            "name": f"Agent {i}",
            "age": 25 + i,
            "profession": "Analyst",
            "political_lean": -0.5 + i * 0.25,
            "emotion_bias": "neutral",
            "culture": "Maharashtra",
            "influence_score": 0.5,
            "initial_stance": "Market looks good.",
        }
        for i in range(5)
    ]

    simulation_result = {
        "simulation_id": str(uuid4()),
        "rounds_completed": 10,
        "influence_log": [{"agent_id": "a1", "round": 1, "action": "post"}],
        "narrative_clusters": {
            1: {"left": {"count": 1, "pct": 0.2}, "center": {"count": 3, "pct": 0.6}, "right": {"count": 1, "pct": 0.2}},
        },
        "final_world_state": "Markets are rallying.",
    }

    report = await generate_report(
        simulation_id=str(uuid4()),
        simulation_result=simulation_result,
        agents=agents,
        domain="finance",
    )

    # Assert all required keys exist
    for key in REQUIRED_KEYS:
        assert key in report, f"Missing key: {key}"

    # Assert confidence is between 0 and 1
    assert 0.0 <= report["confidence"] <= 1.0

    # Assert metadata exists
    assert "metadata" in report
    assert report["metadata"]["agent_count"] == 5
    assert report["metadata"]["domain"] == "finance"

    # Assert raw intelligence attached
    assert "raw_intelligence" in report


# ─── Test 2: success_response ────────────────────────────────────────────────

def test_success_response():
    """Assert success=True, data is passed through, error=None."""
    data = {"simulation_id": "abc123", "status": "complete"}
    resp = success_response(data, message="Simulation complete")

    assert resp["success"] is True
    assert resp["data"] == data
    assert resp["message"] == "Simulation complete"
    assert resp["error"] is None
    assert "timestamp" in resp


# ─── Test 3: error_response ─────────────────────────────────────────────────

def test_error_response():
    """Assert success=False, error string is present."""
    resp = error_response("Something went wrong", code=500)

    assert resp["success"] is False
    assert resp["data"] is None
    assert resp["error"] == "Something went wrong"
    assert resp["code"] == 500
    assert "timestamp" in resp


# ─── Test 4: format_agent_list ───────────────────────────────────────────────

def test_format_agent_list_strips_memory():
    """Pass agents with raw memory fields, assert returned list does NOT contain them."""
    agents = [
        {
            "id": str(uuid4()),
            "name": "Agent X",
            "age": 30,
            "profession": "Engineer",
            "culture": "Delhi",
            "emotion_bias": "optimistic",
            "influence_score": 0.7,
            "initial_stance": "I support this.",
            "political_lean": 0.3,
            # Internal/raw fields that should be stripped
            "memory_raw": [{"round": 1, "data": "secret"}],
            "redis_key": "agent:xyz:memory",
            "internal_id": "int_001",
            "_session_data": {"token": "abc"},
        }
    ]

    clean = format_agent_list(agents)

    assert len(clean) == 1
    agent = clean[0]

    # Should have public keys
    assert "name" in agent
    assert "age" in agent
    assert "current_stance" in agent  # mapped from initial_stance

    # Should NOT have internal keys
    assert "memory_raw" not in agent
    assert "redis_key" not in agent
    assert "internal_id" not in agent
    assert "_session_data" not in agent


# ─── Test 5: format_benchmark ────────────────────────────────────────────────

def test_format_benchmark_grade_a():
    """Pass domain stats with avg_accuracy=0.85, assert grade='A'."""
    stats = {
        "domain": "sports",
        "total_predictions": 10,
        "scored_count": 8,
        "avg_accuracy": 0.85,
        "accuracy_trend": [0.7, 0.75, 0.8, 0.85, 0.9],
        "best_prediction_id": "pred_001",
        "worst_prediction_id": "pred_002",
    }

    result = format_benchmark(stats)

    assert result["grade"] == "A"
    assert result["avg_accuracy"] == 0.85
    assert result["domain"] == "sports"
    assert len(result["accuracy_trend"]) == 5
    # Each trend entry should have index and score
    for entry in result["accuracy_trend"]:
        assert "index" in entry
        assert "score" in entry
