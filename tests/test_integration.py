import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from app.simulation.domain.sports import inject_sports_context
from app.agents.generator import generate_agents
from app.simulation.arena import SimulationArena
from app.output.report import generate_report
from app.simulation.domain.finance import inject_finance_context

@pytest.fixture(scope="module")
def client():
    """Create TestClient after conftest patches are active."""
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app, headers={"X-API-Key": "your_jwt_secret_here"}) as c:
        yield c

@pytest.mark.asyncio
async def test_cricket_simulation_end_to_end(monkeypatch):
    """Test 1 - Cricket simulation"""
    with patch("app.agents.generator.call_llm_json_nvidia", new_callable=AsyncMock) as mock_claude_gen:
        mock_claude_gen.return_value = [{"id":"00000000-0000-0000-0000-000000000001", "name":"A", "age":30, "profession":"Coach", "political_lean":0.0, "emotion_bias":"optimistic", "culture":"Delhi", "influence_score":0.8, "initial_stance":"India will win"}]
        
        with patch("app.output.report.call_llm_json", new_callable=AsyncMock) as mock_claude_report:
            mock_claude_report.return_value = {"executive_summary": "India wins", "predicted_outcome": "India will win by 6 wickets", "confidence": 0.85, "confidence_reasoning": "xyz", "key_narratives": ["Kohli"], "dissenting_views": [], "key_influencers": ["A"], "inflection_points": [], "domain_specific_insight": "Pitch turned", "recommended_actions": [], "risk_factors": []}
            
            with patch("app.simulation.arena.call_llm", new_callable=AsyncMock) as mock_arena:
                mock_arena.return_value = "Cricket fans debate."
                with patch("app.agents.behavior.call_llm_json", new_callable=AsyncMock) as mock_behavior:
                    mock_behavior.return_value = {"action":"post", "content":"India is strong", "target_agent":None}
                
                    # Mock intelligence graphs
                    with patch("app.output.report.get_influence_chains") as mock_ic:
                        mock_ic.return_value = [{"chain_id":"1","length":5,"agents":[],"rounds":[],"summary":""}] * 10
                        
                        topic = "India beat Pakistan by 6 wickets in the T20 World Cup semifinal. Virat Kohli scored an unbeaten 82. Pakistan's bowling attack was ineffective in the powerplay."
                        
                        # 1. generate_agents
                        agents = await generate_agents(topic, 10, "sports")
                        assert len(agents) > 0
                        
                        # encode them as dicts
                        agents_dict = [a.model_dump() for a in agents]
                        
                        # 2. inject context
                        agents_dict = inject_sports_context(agents_dict, topic)
                        
                        # 3. run arena
                        arena = SimulationArena("sim123", agents_dict, topic, "sports", rounds=5, graph_summary={})
                        sim_result = await arena.run()
                        
                        # 4. report
                        report = await generate_report("sim123", sim_result, agents_dict, "sports")
                        
                        assert "predicted_outcome" in report
                        assert report["predicted_outcome"] != ""
                        assert isinstance(report["confidence"], float)
                        # mock returned 10 chains
                        assert len(report["raw_intelligence"]["influence_chains"]) >= 10

@pytest.mark.asyncio
async def test_finance_simulation_end_to_end(client):
    """Test 2 - Finance simulation full pipeline via tasks"""
    # Assuming the full pipeline using the synchronous router endpoint mock
    # Pipeline is intercepted by conftest mock for apply_async
    response = client.post("/api/v1/simulate/", headers={"X-API-Key": "your_jwt_secret_here"}, json={
        "document": "RBI raises interest rates by 50 basis points amid rising inflation. Stock markets fall 2%. Banking sector stocks drop sharply. This is a very interesting news indeed.",
        "domain": "finance",
        "agent_count": 10,
        "rounds": 10
    })
    
    assert response.status_code == 200
    data = response.json()
    assert "simulation_id" in data["data"]

def test_human_injection(client):
    """Test 3 - Human injection mock"""
    from app.api.routes.simulate import _simulations
    _simulations["sim_abcd"] = {"status": "running"}
    with patch("app.api.routes.inject.call_llm_json", new_callable=AsyncMock) as mock_llm:
        mock_llm.return_value = [{"agent_name": "a1", "action": "react", "content": "I disagree", "reasoning": "sure"}]
        
        response = client.post("/api/v1/inject/", headers={"X-API-Key": "your_jwt_secret_here"}, json={
            "simulation_id": "sim_abcd",
            "message": "This is fake news",
            "persona": {"name": "Bob", "profession": "Trader", "emotion_bias": "optimistic"}
        })
        
        assert response.status_code == 200
        data = response.json()
        assert len(data["data"]["reactions"]) > 0

@pytest.mark.asyncio
async def test_accuracy_benchmarking(monkeypatch, client):
    """Test 4 - Accuracy benchmark"""
    # Create simulation conceptually, then score
    with patch("app.api.routes.benchmark.score_prediction", new_callable=AsyncMock) as mock_score:
        mock_score.return_value = {"simulation_id": "x", "accuracy_score": 0.8, "reasoning": ""}
        resp = client.post("/api/v1/benchmark/sim_1/score", headers={"X-API-Key": "your_jwt_secret_here"}, json={
            "actual_outcome": "India won by 4 wickets"
        })
        assert resp.status_code == 200
        
    with patch("app.intelligence.benchmark.get_sync_session") as mock_session_fn:
        mock_session = MagicMock()
        mock_session_fn.return_value = mock_session
        
        from datetime import datetime
        mock_pred1 = MagicMock()
        mock_pred1.accuracy_score = 0.8
        mock_pred1.resolve_at = datetime.utcnow()
        mock_pred2 = MagicMock()
        mock_pred2.accuracy_score = 0.8
        mock_pred2.resolve_at = datetime.utcnow()
        mock_session.query.return_value.join.return_value.filter.return_value.all.return_value = [mock_pred1, mock_pred2]

        response = client.get("/api/v1/benchmark/sports", headers={"X-API-Key": "your_jwt_secret_here"})
        print("Response:", response.text)
        assert response.status_code == 200
        data = response.json()
        assert data["data"]["avg_accuracy"] == 0.8
