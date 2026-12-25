import json
from fastapi import APIRouter, HTTPException
from starlette.requests import Request
from app.output.formatter import success_response, format_agent_list
from app.agents.memory import get_memory
from app.db.redis_client import get_redis_client

router = APIRouter()


@router.get("/{simulation_id}")
async def get_agents(simulation_id: str, request: Request):
    """Get all agents for a simulation with diversity report."""
    key = f"sim:{simulation_id}:agents"
    try:
        raw = get_redis_client().get(key)
    except Exception:
        raw = None

    if raw:
        agents = json.loads(raw)
    else:
        # Fallback to in-memory store
        from app.api.routes.simulate import _simulations
        sim = _simulations.get(simulation_id, {})
        agents = sim.get("agents")
        if not agents:
            agents = []

    clean = format_agent_list(agents)

    political_leans = [a.get("political_lean", 0.0) for a in agents]
    cultures = {a.get("culture", "") for a in agents}

    import numpy as np
    opinion_spread = float(np.std(political_leans)) if political_leans else 0.0
    culture_spread = len(cultures) / len(agents) if agents else 0.0

    diversity_report = {
        "opinion_spread": round(opinion_spread, 4),
        "culture_spread": round(culture_spread, 4),
        "injected_count": 0,
    }

    return success_response({
        "agents": clean,
        "total": len(clean),
        "diversity_report": diversity_report,
    })


@router.get("/{simulation_id}/{agent_id}")
async def get_single_agent(simulation_id: str, agent_id: str, request: Request):
    """Get a single agent with full memory history."""
    key = f"sim:{simulation_id}:agents"
    try:
        raw = get_redis_client().get(key)
    except Exception:
        raw = None

    if raw:
        agents = json.loads(raw)
    else:
        # Fallback to in-memory store
        from app.api.routes.simulate import _simulations
        sim = _simulations.get(simulation_id, {})
        agents = sim.get("agents")
        if not agents:
            agents = []
    agent = next((a for a in agents if str(a.get("id", "")) == agent_id), None)

    if agent is None:
        raise HTTPException(status_code=404, detail="Agent not found")

    memory = get_memory(agent_id)

    actions = [
        {
            "round": m.get("round"),
            "action": m.get("action"),
            "content": m.get("content"),
        }
        for m in memory
    ]

    return success_response({
        "agent": format_agent_list([agent])[0],
        "memory": memory,
        "action_history": actions,
        "total_actions": len(actions),
    })
