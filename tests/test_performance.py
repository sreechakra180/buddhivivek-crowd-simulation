import time
import pytest
from unittest.mock import patch, MagicMock, AsyncMock

@pytest.mark.asyncio
async def test_performance_generate_agents():
    # If the mocked gen takes minimal time, this asserts < 30 seconds
    with patch("app.agents.generator.call_llm_json_nvidia", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = [{"id":"00000000-0000-0000-0000-000000000001", "name":"Perf", "age":30, "profession":"Coach", "political_lean":0.0, "emotion_bias":"optimistic", "culture":"Delhi", "influence_score":0.8, "initial_stance":"test"}]
        
        from app.agents.generator import generate_agents
        
        start = time.time()
        agents = await generate_agents("sports", 100, "sports")
        duration = time.time() - start
        
        # Test 1: under 30 seconds
        assert duration < 30

@pytest.mark.asyncio
async def test_performance_simulation_arena():
    with patch("app.simulation.arena.call_llm", new_callable=AsyncMock) as mock_arena, patch("app.agents.behavior.call_llm_json", new_callable=AsyncMock) as mock_behavior:
        mock_arena.return_value = "Test topic"
        mock_behavior.return_value = {"action":"post", "content":"Perf", "target_agent":None}
        
        from app.simulation.arena import SimulationArena
        
        agents = [{"id": f"a{i}", "name": f"Agent{i}", "profile": {}, "initial_stance": "test"} for i in range(50)]
        arena = SimulationArena("sim_perf", agents, "test", "sports", rounds=10, graph_summary={})
        
        start = time.time()
        await arena.run()
        duration = time.time() - start
        
        # Test 2: under 60 seconds
        assert duration < 60

@pytest.mark.asyncio
async def test_performance_generate_report():
    with patch("app.output.report.call_llm_json", new_callable=AsyncMock) as mock_report:
        mock_report.return_value = {"executive_summary":"Test","predicted_outcome":"Test","confidence":0.5,"confidence_reasoning":"t","key_narratives":[],"dissenting_views":[],"key_influencers":[],"inflection_points":[],"domain_specific_insight":"t","recommended_actions":[],"risk_factors":[]}
        
        with patch("app.intelligence.explainer.get_influence_chains") as mock_ic:
            mock_ic.return_value = []
            with patch("app.intelligence.explainer.get_opinion_shift_report") as mock_os:
                mock_os.return_value = {}
                with patch("app.intelligence.explainer.get_narrative_dominance") as mock_nd:
                    mock_nd.return_value = {}
                    
                    from app.output.report import generate_report
                    agents = [{"id": "1", "initial_stance": "yes"}] * 10
                    
                    start = time.time()
                    report = await generate_report("perf_sim", {"rounds_completed": 10, "influence_log": [], "narrative_clusters": {}}, agents, "sports")
                    duration = time.time() - start
                    
                    # Test 3: under 15 seconds
                    assert duration < 15
