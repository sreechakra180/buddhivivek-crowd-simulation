import pytest
import json
import uuid
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock, PropertyMock, AsyncMock
from app.intelligence.explainer import (
    get_influence_chains,
    get_opinion_shift_report,
    get_narrative_dominance,
)
from app.intelligence.benchmark import (
    save_prediction,
    score_prediction,
    get_domain_accuracy,
)


# ─── Mock Redis fixture ──────────────────────────────────────────────────────

# Redis mocking handled by conftest.py


# ─── Test 1: get_influence_chains ─────────────────────────────────────────────

def test_get_influence_chains():
    """Seed Redis with 20 influence events across 5 agents, assert chains."""
    from app.simulation.interaction import log_influence

    sim_id = "test_chains_sim"
    agents = ["agent_a", "agent_b", "agent_c", "agent_d", "agent_e"]

    # Create a chain: A -> B -> C -> D -> E across rounds
    log_influence(sim_id, "agent_a", "agent_b", 1, "Initial hot take about the market")
    log_influence(sim_id, "agent_b", "agent_c", 2, "Reacting to market analysis")
    log_influence(sim_id, "agent_c", "agent_d", 3, "Deepening the debate on stocks")
    log_influence(sim_id, "agent_d", "agent_e", 4, "Contrarian view on markets")

    # Additional cross-links
    log_influence(sim_id, "agent_a", "agent_c", 2, "Direct influence bypassing B")
    log_influence(sim_id, "agent_b", "agent_d", 3, "B also influences D directly")
    log_influence(sim_id, "agent_c", "agent_e", 4, "C also influences E directly")
    log_influence(sim_id, "agent_a", "agent_d", 3, "A reaches D directly")
    log_influence(sim_id, "agent_b", "agent_e", 4, "B reaches E directly")
    log_influence(sim_id, "agent_a", "agent_e", 5, "A reaches E directly")

    # Additional events for volume
    for i in range(10):
        src = agents[i % 4]
        tgt = agents[(i + 1) % 5]
        if src != tgt:
            log_influence(sim_id, src, tgt, 5 + i, f"Discussion post round {5 + i}")

    chains = get_influence_chains(sim_id, top_n=10)

    assert len(chains) > 0
    for chain in chains:
        assert "chain_id" in chain
        assert "length" in chain
        assert "agents" in chain
        assert "rounds" in chain
        assert "summary" in chain
        assert isinstance(chain["agents"], list)
        assert isinstance(chain["rounds"], list)
        assert len(chain["agents"]) >= 2


# ─── Test 2: save_prediction + score_prediction ──────────────────────────────

@pytest.mark.asyncio
@patch("app.intelligence.benchmark.call_llm_json", new_callable=AsyncMock)
@patch("app.intelligence.benchmark.get_sync_session")
async def test_save_and_score_prediction(mock_session_fn, mock_call):
    from datetime import timezone
    """Save a mock prediction, score it, assert accuracy is between 0.8 and 1.0."""
    # Set up mock session
    mock_session = MagicMock()
    mock_session_fn.return_value = mock_session

    sim_id = str(uuid.uuid4())

    # Mock prediction object for save
    saved_pred = MagicMock()
    saved_pred.id = uuid.uuid4()
    saved_pred.resolve_at = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=7)
    mock_session.add = MagicMock()
    mock_session.commit = MagicMock()
    mock_session.refresh = MagicMock(side_effect=lambda p: setattr(p, 'id', saved_pred.id) or setattr(p, 'resolve_at', saved_pred.resolve_at))

    # Save prediction
    result = save_prediction(
        simulation_id=sim_id,
        prediction={
            "summary": "India will win the match",
            "confidence": 0.85,
            "key_narratives": ["Strong batting lineup", "Home advantage"],
            "dissenting_views": ["Injury concerns"],
            "predicted_outcome": "India wins by 50 runs",
        },
        domain="sports",
        resolve_days=7,
    )
    assert "prediction_id" in result
    assert "resolve_at" in result

    # Now mock for scoring
    mock_pred_obj = MagicMock()
    mock_pred_obj.predicted_outcome = "India wins by 50 runs"
    mock_pred_obj.actual_outcome = None
    mock_pred_obj.accuracy_score = None
    mock_session.query.return_value.filter.return_value.first.return_value = mock_pred_obj

    # Mock LLM scoring response
    mock_call.return_value = {
        "score": 0.9,
        "reasoning": "Predicted outcome closely matches actual outcome."
    }

    score_result = await score_prediction(sim_id, "India wins by 42 runs")

    assert score_result["accuracy_score"] >= 0.8
    assert score_result["accuracy_score"] <= 1.0
    assert score_result["actual_outcome"] == "India wins by 42 runs"
    assert "reasoning" in score_result


# ─── Test 3: get_domain_accuracy ──────────────────────────────────────────────

@patch("app.intelligence.benchmark.get_sync_session")
def test_get_domain_accuracy(mock_session_fn):
    """Insert 5 scored predictions for domain 'sports', assert avg_accuracy."""
    mock_session = MagicMock()
    mock_session_fn.return_value = mock_session

    # Create 5 mock prediction objects with known scores
    scores = [0.9, 0.8, 0.7, 0.85, 0.95]
    mock_preds = []
    for i, score in enumerate(scores):
        pred = MagicMock()
        pred.id = uuid.uuid4()
        pred.accuracy_score = score
        pred.resolve_at = datetime.utcnow() - timedelta(days=10 - i)
        mock_preds.append(pred)

    mock_session.query.return_value.join.return_value.filter.return_value.all.return_value = mock_preds

    result = get_domain_accuracy("sports")

    assert result["domain"] == "sports"
    assert result["total_predictions"] == 5
    assert result["scored_count"] == 5

    expected_avg = round(sum(scores) / len(scores), 4)
    assert result["avg_accuracy"] == expected_avg

    assert len(result["accuracy_trend"]) == 5
    assert result["best_prediction_id"] is not None
    assert result["worst_prediction_id"] is not None


# ─── Test 4: get_narrative_dominance ──────────────────────────────────────────

def test_get_narrative_dominance():
    """Test with one cluster growing from 2 to 8 agents over 10 rounds."""
    # Build mock narrative_clusters: "right" cluster grows from 2 to 8
    narrative_clusters = {}
    for round_num in range(1, 11):
        total = 10
        right_count = 2 + int((round_num - 1) * (6 / 9))  # grows 2 -> 8
        left_count = max(0, total - right_count - 2)
        center_count = total - right_count - left_count

        narrative_clusters[round_num] = {
            "left": {"count": left_count, "pct": round(left_count / total, 2)},
            "center": {"count": center_count, "pct": round(center_count / total, 2)},
            "right": {"count": right_count, "pct": round(right_count / total, 2)},
            "dominant_narrative": "right" if right_count / total > 0.6 else None,
        }

    result = get_narrative_dominance("test_sim", narrative_clusters)

    assert result["dominant_narrative"] == "right"
    assert result["dominance_score"] > 0.5
    assert result["emerged_at_round"] > 0
    assert 0.0 <= result["dissenting_rate"] <= 1.0
