import pytest
import numpy as np
import json
from unittest.mock import patch, MagicMock, AsyncMock
from uuid import uuid4
from app.agents.generator import generate_agents
from app.agents.diversity import enforce_diversity
from app.agents.memory import save_memory, get_memory
from app.agents.behavior import decide_action
from app.agents.models import AgentSchema, ActionResponse

# Mock data for generator
MOCK_AGENTS_DATA = [
    {
        "id": str(uuid4()),
        "name": f"Agent {i}",
        "age": 18 + (i * 2),
        "profession": "Engineer",
        "political_lean": 0.1 if i < 15 else 0.8,
        "emotion_bias": "neutral" if i < 10 else "optimistic",
        "culture": "Maharashtra" if i < 10 else "Tamil Nadu" if i < 15 else "Bengal",
        "influence_score": 0.5,
        "initial_stance": "I love cricket."
    } for i in range(20)
]

# Redis mocking handled by conftest.py

@pytest.mark.asyncio
@patch("app.agents.generator.call_llm_json_nvidia", new_callable=AsyncMock)
async def test_generate_agents(mock_call):
    # Setup mock response
    mock_call.return_value = MOCK_AGENTS_DATA
    
    agents = await generate_agents("India vs Pakistan cricket match", 20, "sports")
    
    assert len(agents) == 20
    assert isinstance(agents[0], AgentSchema)
    
    cultures = {a.culture for a in agents}
    assert len(cultures) >= 3
    
    ages = [a.age for a in agents]
    assert max(ages) - min(ages) >= 20

@pytest.mark.asyncio
async def test_enforce_diversity():
    # Create homogeneous agents
    homogeneous_agents = [
        AgentSchema(
            id=uuid4(),
            name=f"Agent {i}",
            age=25,
            profession="Tester",
            political_lean=0.1,
            emotion_bias="neutral",
            culture="Maharashtra",
            influence_score=0.5,
            initial_stance="Meh."
        ) for i in range(20)
    ]
    
    with patch("app.agents.diversity.generate_agents", new_callable=AsyncMock) as mock_gen:
        # Mocking the injection of 10 contrarian agents to push spread >= 0.3
        mock_gen.return_value = [
            AgentSchema(
                id=uuid4(),
                name=f"Contrarian {i}",
                age=40,
                profession="Rebel",
                political_lean=1.0,
                emotion_bias="contrarian",
                culture="Delhi",
                influence_score=0.9,
                initial_stance="Against it!"
            ) for i in range(10)
        ]
        
        final_agents, report = await enforce_diversity(homogeneous_agents)
        
        assert report["injected_count"] > 0
        assert report["opinion_spread"] >= 0.3
        assert len(final_agents) > 20

def test_memory_roundtrip():
    agent_id = "test_agent_123"
    # Seed with some interactions
    for i in range(7):
        interaction = {
            "round": i,
            "action": "post",
            "content": f"Message {i}",
            "target_agent_id": None,
            "timestamp": "2024-01-01T12:00:00"
        }
        save_memory(agent_id, interaction)
    
    memory = get_memory(agent_id)
    assert len(memory) == 5
    # Since we LPUSH, the last 5 should be round 6, 5, 4, 3, 2
    assert memory[0]["round"] == 6
    assert memory[-1]["round"] == 2

@pytest.mark.asyncio
@patch("app.agents.behavior.call_llm_json", new_callable=AsyncMock)
async def test_decide_action(mock_call):
    # Setup mock response
    mock_call.return_value = {
        "action": "post",
        "content": "This match is intense!",
        "confidence": 0.9,
        "reasoning": "I am an optimistic fan."
    }
    
    agent = MOCK_AGENTS_DATA[0]
    world_post = "Pakistan needs 10 runs in 2 balls."
    memory = []
    
    response = await decide_action(agent, world_post, memory)
    
    assert response["action"] == "post"
    assert "content" in response
    assert "confidence" in response
    assert "reasoning" in response
