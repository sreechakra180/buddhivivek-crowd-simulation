import pytest
import json
import asyncio
import numpy as np
from uuid import uuid4
from unittest.mock import patch, MagicMock, AsyncMock
from app.graph.extractor import extract_entities, ExtractorError
from app.graph.builder import build_graph, get_central_entities, graph_summary
from app.simulation.arena import SimulationArena
from app.simulation.interaction import log_influence, get_influence_graph, get_top_influencers
from app.simulation.domain.sports import inject_sports_context
from app.agents.models import AgentSchema


# ─── Mock data ────────────────────────────────────────────────────────────────

MOCK_EXTRACTED = {
    "entities": [
        {"id": "e1", "name": "Virat Kohli", "type": "person", "description": "Indian cricketer"},
        {"id": "e2", "name": "BCCI", "type": "org", "description": "Board of Control for Cricket in India"},
        {"id": "e3", "name": "IPL 2025", "type": "event", "description": "Indian Premier League 2025"},
        {"id": "e4", "name": "Mumbai Indians", "type": "org", "description": "IPL franchise"},
        {"id": "e5", "name": "Wankhede Stadium", "type": "location", "description": "Cricket ground in Mumbai"},
    ],
    "relationships": [
        {"source_id": "e1", "relation": "plays_in", "target_id": "e3", "weight": 0.9},
        {"source_id": "e2", "relation": "organizes", "target_id": "e3", "weight": 1.0},
        {"source_id": "e4", "relation": "participates_in", "target_id": "e3", "weight": 0.8},
        {"source_id": "e3", "relation": "hosted_at", "target_id": "e5", "weight": 0.6},
    ],
    "entity_count": 5,
    "relation_count": 4,
}

MOCK_AGENTS_DICTS = [
    {
        "id": str(uuid4()),
        "name": f"Agent {i}",
        "age": 20 + i * 5,
        "profession": "Engineer",
        "political_lean": -0.5 + i * 0.25,
        "emotion_bias": "neutral",
        "culture": ["Tamil Nadu", "Maharashtra", "Delhi", "Bengal", "Punjab"][i],
        "influence_score": 0.5,
        "initial_stance": "Cricket is exciting!",
    }
    for i in range(5)
]


# ─── Fixtures ─────────────────────────────────────────────────────────────────

# Redis mocking handled by conftest.py


# ─── Test 1: extract_entities ────────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.extractor.call_llm_json", new_callable=AsyncMock)
async def test_extract_entities(mock_call):
    """Test entity extraction from a cricket news paragraph."""
    cricket_text = (
        "Virat Kohli scored a stunning century at Wankhede Stadium in the IPL 2025 opener. "
        "The BCCI confirmed that Mumbai Indians will host the final. "
        "Fans across India celebrated as the match set new viewership records."
    )

    mock_call.return_value = MOCK_EXTRACTED

    result = await extract_entities(cricket_text)

    assert len(result["entities"]) > 0
    assert result["entity_count"] == len(result["entities"])
    assert result["relation_count"] == len(result["relationships"])

    # Verify all relationship IDs exist in entities
    entity_ids = {e["id"] for e in result["entities"]}
    for rel in result["relationships"]:
        assert rel["source_id"] in entity_ids
        assert rel["target_id"] in entity_ids


# ─── Test 2: build_graph + centrality ────────────────────────────────────────

def test_build_graph_and_centrality():
    """Test graph construction and central entity detection."""
    graph = build_graph(MOCK_EXTRACTED)

    assert graph.number_of_nodes() == 5
    assert graph.number_of_edges() == 4

    # Verify node attributes
    node_data = graph.nodes["e1"]
    assert node_data["name"] == "Virat Kohli"
    assert node_data["type"] == "person"

    # Verify edge attributes
    edge_data = graph.edges["e1", "e3"]
    assert edge_data["relation"] == "plays_in"
    assert edge_data["weight"] == 0.9

    # Central entities
    central = get_central_entities(graph, top_n=5)
    assert len(central) <= 5
    assert all("id" in c for c in central)
    assert all("centrality_score" in c for c in central)

    # Graph summary
    summary = graph_summary(graph)
    assert summary["node_count"] == 5
    assert summary["edge_count"] == 4
    assert "density" in summary


# ─── Test 3: Full mini simulation ────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.simulation.arena.call_llm", new_callable=AsyncMock)
@patch("app.agents.behavior.call_llm_json", new_callable=AsyncMock)
async def test_mini_simulation(mock_behavior_call, mock_arena_call):
    """Run a 5-agent, 5-round mini simulation on a cricket topic."""
    # Mock world post generation
    mock_arena_call.return_value = "Cricket fans debate the latest IPL match results."

    # Mock agent behavior
    mock_behavior_call.return_value = {
        "action": "post",
        "content": "What a match!",
        "confidence": 0.8,
        "reasoning": "Excited about the game",
    }

    # Prepare agents with sports context
    agents = [dict(a) for a in MOCK_AGENTS_DICTS]
    agents = inject_sports_context(agents, "IPL 2025 Final")

    # Build graph summary from mock data
    graph = build_graph(MOCK_EXTRACTED)
    g_summary = graph_summary(graph)

    # Run simulation
    arena = SimulationArena(
        simulation_id=str(uuid4()),
        agents=agents,
        topic="IPL 2025 Final",
        domain="sports",
        rounds=5,
        graph_summary=g_summary,
    )
    result = await arena.run()

    # Assertions
    assert result["rounds_completed"] == 5
    assert len(result["influence_log"]) > 0
    assert len(result["narrative_clusters"]) == 5
    assert result["final_world_state"] != ""

    # Each round should have a cluster entry
    for round_num in range(1, 6):
        assert round_num in result["narrative_clusters"]
        cluster = result["narrative_clusters"][round_num]
        assert "left" in cluster
        assert "center" in cluster
        assert "right" in cluster


# ─── Test 4: log_influence + get_top_influencers ─────────────────────────────

def test_influence_tracking():
    """Test influence logging and top influencer retrieval."""
    sim_id = "test_sim_001"

    # Log 10 events with 3 different influencers
    # Agent A: 5 events, Agent B: 3 events, Agent C: 2 events
    for i in range(5):
        log_influence(sim_id, "agent_a", f"target_{i}", i + 1, f"Post by A round {i}")
    for i in range(3):
        log_influence(sim_id, "agent_b", f"target_{i}", i + 1, f"Post by B round {i}")
    for i in range(2):
        log_influence(sim_id, "agent_c", f"target_{i}", i + 1, f"Post by C round {i}")

    # Get all influence events
    events = get_influence_graph(sim_id)
    assert len(events) == 10

    # Get top influencers
    top = get_top_influencers(sim_id, top_n=3)
    assert len(top) == 3
    assert top[0]["agent_id"] == "agent_a"
    assert top[0]["influence_count"] == 5
    assert top[1]["agent_id"] == "agent_b"
    assert top[1]["influence_count"] == 3
    assert top[2]["agent_id"] == "agent_c"
    assert top[2]["influence_count"] == 2
