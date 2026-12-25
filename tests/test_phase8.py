# tests/test_phase8.py
"""Comprehensive tests for Phase 8 to raise coverage above 80%.
These tests target modules that were previously under‑covered.
The fixtures in `tests/conftest.py` provide a mocked Redis client,
SQLAlchemy session, and a dummy Claude API client.
"""

import json
import time
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agents.memory import save_memory, get_memory

def test_agent_memory_add_and_get():
    # Use fake agent_id
    # Since redis is mocked in conftest, this won't hit real redis
    save_memory("fake123", {"role": "user", "content": "hello"})
    save_memory("fake123", {"role": "assistant", "content": "world"})
    # get_memory returns list of interactions from redis
    # The fixture needs to support lpush and lrange
    msgs = get_memory("fake123")
    assert isinstance(msgs, list)

# --- agents.generator -------------------------------------------------------
from app.agents.generator import generate_agents
from app.agents.models import AgentSchema

@pytest.mark.asyncio
@patch("app.agents.generator.call_llm_json_nvidia", new_callable=AsyncMock)
async def test_generate_agents_success(mock_call):
    mock_call.return_value = [{"id": "00000000-0000-0000-0000-000000000001", "name": "A", "age": 30, "profession": "X", "political_lean": 0.0, "emotion_bias": "neutral", "culture": "Delhi", "influence_score": 0.5, "initial_stance": "yes"}] * 5
    agents = await generate_agents(topic="test", count=5, domain="sports")
    assert len(agents) == 5
    # ensure each agent has required keys
    for a in agents:
        assert hasattr(a, "id") and hasattr(a, "name")

@pytest.mark.asyncio
@patch("app.agents.generator.call_llm_json_nvidia", new_callable=AsyncMock)
async def test_generate_agents_failure_fallback(mock_call):
    # Simulate exception on first call, then success
    mock_call.side_effect = [Exception("boom"), [{"id": "00000000-0000-0000-0000-000000000002", "name": "B", "age": 30, "profession": "X", "political_lean": 0.0, "emotion_bias": "neutral", "culture": "Delhi", "influence_score": 0.5, "initial_stance": "yes"}]]
    agents = await generate_agents(topic="test", count=2, domain="sports")
    assert len(agents) >= 1
    assert agents[0].name == "B"

# --- api.routes.agents ------------------------------------------------------
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app, headers={"X-API-Key": "your_jwt_secret_here"})

def test_get_agents_route(monkeypatch):
    import json
    dummy_agents = [{"id": "a1", "name": "Agent A"}, {"id": "a2", "name": "Agent B"}]
    from app.db.redis_client import get_redis_client
    get_redis_client().set("sim:sim123:agents", json.dumps(dummy_agents))
    response = client.get("/api/v1/agents/sim123")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert len(data["data"]["agents"]) == len(dummy_agents)
    assert data["data"]["agents"][0]["id"] == "a1"

# --- api.routes.benchmark ---------------------------------------------------
from app.api.routes.benchmark import get_domain_accuracy as bench_get_domain_accuracy

from datetime import datetime
@pytest.mark.asyncio
async def test_get_domain_accuracy_calculation(monkeypatch):
    with patch("app.intelligence.benchmark.get_sync_session") as mock_session_fn:
        mock_session = MagicMock()
        mock_session_fn.return_value = mock_session
        
        mock_pred1 = MagicMock()
        mock_pred1.accuracy_score = 0.9
        mock_pred1.resolve_at = datetime.utcnow()
        mock_pred2 = MagicMock()
        mock_pred2.accuracy_score = 0.7
        mock_pred2.resolve_at = datetime.utcnow()
        mock_session.query.return_value.join.return_value.filter.return_value.all.return_value = [mock_pred1, mock_pred2]

        result = bench_get_domain_accuracy("sports")
        assert abs(result["avg_accuracy"] - 0.8) < 1e-6

from app.api.routes.inject import inject_human

@patch("app.api.routes.inject.call_llm_json", new_callable=AsyncMock)
def test_inject_message_route(mock_call):
    from app.api.routes.simulate import _simulations
    _simulations["sim1"] = {"status": "running", "rounds_completed": 1, "domain": "sports"}
    
    # Needs a mock response
    mock_call.return_value = [{"agent_name": "a1", "action": "react", "content": "...", "reasoning": "sure"}]
    
    response = client.post(
        "/api/v1/inject/",
        headers={"X-API-Key": "your_jwt_secret_here"},
        json={
            "simulation_id": "sim1", 
            "message": "test", 
            "persona": {"name": "Bob", "profession": "Builder", "emotion_bias": "neutral"}
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert isinstance(data["data"]["reactions"], list)


# --- api.routes.simulate ----------------------------------------------------
def test_create_simulation_validation():
    response = client.post(
        "/api/v1/simulate/",
        headers={"X-API-Key": "your_jwt_secret_here"},
        json={"document": "short", "domain": "sports", "agent_count": 10, "rounds": 10},
    )
    assert response.status_code == 422

# --- db.redis_client --------------------------------------------------------
from app.db.redis_client import get_redis_client

def test_redis_client_singleton(monkeypatch):
    mock_redis = MagicMock()
    monkeypatch.setattr("redis.Redis", lambda *a, **kw: mock_redis)
    client1 = get_redis_client()
    client2 = get_redis_client()
    assert client1 is client2
    assert isinstance(client1, MagicMock)

# --- db.session -------------------------------------------------------------
from app.db.session import get_sync_session

def test_get_session_context(monkeypatch):
    from unittest.mock import MagicMock
    mock_factory = MagicMock()
    mock_session = MagicMock()
    mock_factory.return_value = mock_session
    monkeypatch.setattr("app.db.session._sync_session_factory", mock_factory)
    sess = get_sync_session()
    assert sess is mock_session

# --- graph.builder ----------------------------------------------------------
from app.graph.builder import build_graph

def test_build_graph_simple():
    extracted = {
        "entities": [{"id": "a", "name": "A", "type": "person", "description": ""}, {"id": "b", "name": "B", "type": "person", "description": ""}],
        "relationships": [{"source_id": "a", "target_id": "b", "weight": 0.5, "relation": "test"}]
    }
    g = build_graph(extracted)
    assert g.number_of_nodes() == 2
    assert g.has_edge("a", "b")
    assert g["a"]["b"]["weight"] == 0.5

# --- graph.extractor --------------------------------------------------------
from app.graph.extractor import extract_entities, ExtractorError

@pytest.mark.asyncio
@patch("app.graph.extractor.call_llm_json", new_callable=AsyncMock)
async def test_extract_entities_success(mock_call):
    mock_call.return_value = {"entities": [{"id": "e1", "name": "E", "type": "person", "description": "desc"}], "relationships": [], "entity_count": 1, "relation_count": 0}
    result = await extract_entities("some text")
    assert isinstance(result, dict)
    assert "entities" in result and "relationships" in result

@pytest.mark.asyncio
@patch("app.graph.extractor.call_llm_json", new_callable=AsyncMock)
async def test_extract_entities_retry_and_fail(mock_call):
    mock_call.side_effect = [Exception("boom"), Exception("boom"), Exception("boom")]
    with pytest.raises(ExtractorError):
        await extract_entities("bad text")

# --- intelligence.benchmark -------------------------------------------------
from app.intelligence.benchmark import get_domain_accuracy as intel_get_domain_accuracy

@pytest.mark.asyncio
async def test_intel_benchmark_domain_accuracy(monkeypatch):
    with patch("app.intelligence.benchmark.get_sync_session") as mock_session_fn:
        mock_session = MagicMock()
        mock_session_fn.return_value = mock_session
        
        mock_pred1 = MagicMock()
        mock_pred1.accuracy_score = 0.6
        mock_pred1.resolve_at = datetime.utcnow()
        mock_pred2 = MagicMock()
        mock_pred2.accuracy_score = 0.8
        mock_pred2.resolve_at = datetime.utcnow()
        mock_session.query.return_value.join.return_value.filter.return_value.all.return_value = [mock_pred1, mock_pred2]

        result = intel_get_domain_accuracy("sports")
        assert abs(result["avg_accuracy"] - 0.7) < 1e-6

# --- simulation.domain.finance ---------------------------------------------
from app.simulation.domain.finance import inject_finance_context

def test_inject_finance_context_modifies_agents():
    agents = [{"id": "1", "profession": "engineer"}]
    topic = "stock market"
    new_agents = inject_finance_context(agents, topic)
    assert new_agents[0]["profession"] != "engineer"

# --- tasks ------------------------------------------------------------------
from app.tasks import run_simulation, _run_simulation_pipeline

def test_run_simulation_goes_to_the_queue():
    result = run_simulation("sim1", "doc", "sports", 10, 5)
    assert result == {"simulation_id": "sim1", "status": "pending", "task_id": "mock-task-id"}

def test_run_simulation_without_queue():
    with patch("app.tasks.celery_app", None):
        result = run_simulation("sim1", "doc", "sports", 10, 5)
    assert result["status"] == "pending_sync"

@pytest.mark.asyncio
async def test_pipeline_runs_to_a_finished_report():
    """Every step runs for real; only the answers of the language model are samples."""
    from app.api.routes.simulate import _simulations
    entities = {"entities": [{"id": "e1", "name": "A", "type": "person", "description": ""}], "relationships": [], "entity_count": 1, "relation_count": 0}
    report = {"executive_summary": "ok", "predicted_outcome": "India wins", "confidence": 0.8, "confidence_reasoning": "", "key_narratives": [], "dissenting_views": [], "key_influencers": [], "inflection_points": [], "domain_specific_insight": "", "recommended_actions": [], "risk_factors": []}
    with patch("app.graph.extractor.call_llm_json", new=AsyncMock(return_value=entities)), \
         patch("app.simulation.arena.call_llm", new=AsyncMock(return_value="A new event")), \
         patch("app.agents.behavior.call_llm_json", new=AsyncMock(return_value={"action": "post", "content": "Strong team", "target_agent": None})), \
         patch("app.output.report.call_llm_json", new=AsyncMock(return_value=report)):
        result = await _run_simulation_pipeline("sim_full", "India plays Pakistan tomorrow.", "sports", 20, 2)
    assert result["status"] == "complete"
    record = _simulations["sim_full"]
    assert record["rounds_completed"] == 2
    assert len(record["agents"]) >= 20
    assert record["report"]["predicted_outcome"] == "India wins"

@pytest.mark.asyncio
async def test_pipeline_reports_a_failure():
    from app.api.routes.simulate import _simulations
    with patch("app.graph.extractor.call_llm_json", new=AsyncMock(side_effect=RuntimeError("down"))):
        with pytest.raises(Exception):
            await _run_simulation_pipeline("sim_bad", "Any text.", "sports", 10, 2)
    assert _simulations["sim_bad"]["status"] == "failed"

# --- integration test -------------------------------------------------------
@pytest.mark.asyncio
@patch("app.graph.extractor.call_llm_json", new_callable=AsyncMock)
@patch("app.agents.generator.call_llm_json_nvidia", new_callable=AsyncMock)
@patch("app.simulation.arena.call_llm", new_callable=AsyncMock)
@patch("app.output.report.call_llm_json", new_callable=AsyncMock)
async def test_integration_cricket_simulation(mock_report_call, mock_arena_call, mock_gen_call, mock_ext_call):
    mock_ext_call.return_value = {"entities": [{"id": "e1", "name": "A", "type": "person", "description": ""}], "relationships": [], "entity_count": 1, "relation_count": 0}
    mock_gen_call.return_value = [{"id": "00000000-0000-0000-0000-000000000003", "name": "A", "age": 30, "profession": "journalist", "political_lean": 0.0, "emotion_bias": "neutral", "culture": "Delhi", "influence_score": 0.5, "initial_stance": "yes"}]
    mock_arena_call.return_value = "Test topic"
    mock_report_call.return_value = {"executive_summary": "ok", "predicted_outcome": "out", "confidence": 0.8, "confidence_reasoning": "sure", "key_narratives": [], "dissenting_views": [], "key_influencers": [], "inflection_points": [], "domain_specific_insight": "-", "recommended_actions": [], "risk_factors": [], "raw_intelligence": {"influence_chains": []}, "opinion_shifts": {}, "narrative_dominance": {}}
    
    # run simplified pipeline
    from app.agents.generator import generate_agents
    from app.output.report import generate_report
    from app.simulation.arena import SimulationArena
    
    agents = await generate_agents("cricket", 1, "sports")
    agents_dicts = [a.model_dump() for a in agents]
    arena = SimulationArena("sim123", agents_dicts, "cricket", "sports", rounds=1, graph_summary={})
    await arena.run()
    report = await generate_report("sim123", {"rounds_completed": 1, "influence_log": [], "narrative_clusters": {}}, agents_dicts, "sports")
    assert isinstance(report, dict)
    assert "raw_intelligence" in report

# --- performance placeholder -------------------------------------------------
@pytest.mark.asyncio
async def test_generate_agents_performance():
    with patch("app.agents.generator.call_llm_json_nvidia", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = [{"id": "00000000-0000-0000-0000-000000000003", "name": "A", "age": 30, "profession": "journalist", "political_lean": 0.0, "emotion_bias": "neutral", "culture": "Delhi", "influence_score": 0.5, "initial_stance": "yes"}]
        
        start = time.time()
        from app.agents.generator import generate_agents
        agents = await generate_agents("topic", 100, "sports")
        duration = time.time() - start
        assert duration < 30

