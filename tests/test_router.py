import pytest
from app.router import analyze_input, get_quick_category
from unittest.mock import patch, AsyncMock

MEDICAL = {
    "detected_category": "medical",
    "recommended_agent_count": 120,
    "profession_mix": {"medical": 80, "social": 20, "science": 20},
    "simulation_title": "Medical Ethics Test",
    "simulation_rationale": "High stakes medical scenario.",
    "expected_controversy": "medium",
    "primary_domains": ["medical", "science"],
    "key_stakeholders": ["Surgeon"]
}


@pytest.mark.asyncio
async def test_get_quick_category():
    with patch("app.router.call_llm_groq", new=AsyncMock(return_value=" Finance\n")):
        assert await get_quick_category("This is a test document about money and stocks.") == "finance"


@pytest.mark.asyncio
async def test_quick_category_uses_nvidia_when_groq_fails():
    with patch("app.router.call_llm_groq", new=AsyncMock(side_effect=RuntimeError("down"))), \
         patch("app.router.call_llm_nvidia", new=AsyncMock(return_value="finance")):
        assert await get_quick_category("Stocks fell today.") == "finance"


@pytest.mark.asyncio
async def test_analyze_input():
    with patch("app.router.call_llm_json_groq", new=AsyncMock(return_value=dict(MEDICAL))):
        analysis = await analyze_input("This is a medical document.")
    assert analysis["detected_category"] == "medical"
    assert analysis["recommended_agent_count"] == 120
    # The function rebuilds selected_professions from profession_mix
    assert len(analysis["selected_professions"]) == 120
    assert "Surgeon" in analysis["selected_professions"]


@pytest.mark.asyncio
async def test_analyze_input_uses_nvidia_when_groq_fails():
    with patch("app.router.call_llm_json_groq", new=AsyncMock(side_effect=RuntimeError("down"))), \
         patch("app.router.call_llm_json_nvidia", new=AsyncMock(return_value=dict(MEDICAL))):
        analysis = await analyze_input("This is a medical document.")
    assert analysis["simulation_title"] == "Medical Ethics Test"


@pytest.mark.asyncio
async def test_analyze_input_without_any_model():
    """With both services down the user still gets a usable, clearly named fallback."""
    with patch("app.router.call_llm_json_groq", new=AsyncMock(side_effect=RuntimeError("down"))), \
         patch("app.router.call_llm_json_nvidia", new=AsyncMock(side_effect=RuntimeError("down"))):
        analysis = await analyze_input("Any text.")
    assert analysis["simulation_rationale"] == "Fallback analysis used."
    assert len(analysis["selected_professions"]) == analysis["recommended_agent_count"] == 100


@pytest.mark.asyncio
async def test_groq_rate_limit_is_reported():
    """A 429 must reach the caller as a rate limit, not as a crash in the logging line."""
    from unittest.mock import MagicMock
    from app.llm import call_llm_groq
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=Exception("Error code: 429"))
    with patch("app.llm.get_openai_client", return_value=client):
        with pytest.raises(RuntimeError, match="Rate Limit"):
            await call_llm_groq("system", "user")


@pytest.mark.asyncio
async def test_fallback_agents_differ_in_age():
    from app.agents.generator import generate_agents
    with patch("app.agents.generator.call_llm_json_nvidia", new=AsyncMock(side_effect=RuntimeError("down"))):
        agents = await generate_agents("Any topic", 20, "general")
    ages = [a.age for a in agents]
    assert len(agents) == 20 and max(ages) - min(ages) >= 20 and min(ages) >= 18


@pytest.mark.asyncio
async def test_second_try_uses_the_simpler_prompt():
    from app.agents.generator import generate_agents
    call = AsyncMock(side_effect=RuntimeError("down"))
    with patch("app.agents.generator.call_llm_json_nvidia", new=call):
        await generate_agents("Any topic", 20, "general")
    first, second = [c.kwargs["user_prompt"] for c in call.call_args_list]
    assert "TOPIC" in first and "TOPIC" not in second
