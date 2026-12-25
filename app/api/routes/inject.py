import json
from uuid import uuid4
from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from starlette.requests import Request
from app.config import settings
from app.output.formatter import success_response, error_response
from app.simulation.interaction import log_influence
from app.api.routes.simulate import _simulations
from app.llm import call_llm_json

router = APIRouter()


class PersonaSchema(BaseModel):
    name: str
    profession: str
    emotion_bias: str = "neutral"


class InjectRequest(BaseModel):
    simulation_id: str
    message: str
    persona: PersonaSchema


@router.post("/")
async def inject_human(body: InjectRequest, request: Request):
    """Inject a human message into a running simulation."""
    # Validate simulation exists and is running
    sim = _simulations.get(body.simulation_id)
    if sim is None:
        raise HTTPException(status_code=404, detail="Simulation not found")

    if sim.get("status") != "running":
        return error_response(
            f"Simulation is '{sim.get('status', 'unknown')}', not 'running'. "
            f"Can only inject into running simulations.",
            code=400,
        )

    # Create human agent
    human_agent_id = str(uuid4())
    human_agent = {
        "id": human_agent_id,
        "name": body.persona.name,
        "profession": body.persona.profession,
        "emotion_bias": body.persona.emotion_bias,
        "influence_score": 0.8,  # Humans get high influence
        "political_lean": 0.0,
        "type": "human",
    }

    # Log the human message as an influence event
    log_influence(
        simulation_id=body.simulation_id,
        influencer_id=human_agent_id,
        influenced_id="world",
        round_num=sim.get("rounds_completed", 0) + 1,
        post_content=body.message,
    )

    # Ask LLM how top agents would react
    try:
        prompt = (
            f"A human just injected this message into a social simulation:\n"
            f'"{body.message}"\n\n'
            f"The human's persona: {body.persona.name}, {body.persona.profession}, "
            f"bias: {body.persona.emotion_bias}\n\n"
            f"Simulation domain: {sim.get('domain', 'general')}\n\n"
            f"Generate reactions from 5 diverse AI agents. Return JSON array:\n"
            f'[{{"agent_name": "string", "action": "post|reply|repost|ignore", '
            f'"content": "string", "reasoning": "string"}}]'
        )

        reactions = await call_llm_json(
            system_prompt="You are a social simulation engine. Generate realistic agent reactions. Return only valid JSON.",
            user_prompt=prompt,
            max_tokens=1024
        )
    except Exception as e:
        reactions = [{"agent_name": "System", "action": "ignore", "content": "", "reasoning": str(e)}]

    # Log reaction influence events
    for reaction in reactions:
        if reaction.get("action") != "ignore":
            log_influence(
                simulation_id=body.simulation_id,
                influencer_id=human_agent_id,
                influenced_id=reaction.get("agent_name", "unknown"),
                round_num=sim.get("rounds_completed", 0) + 1,
                post_content=reaction.get("content", ""),
            )

    return success_response({
        "injected_as": human_agent_id,
        "persona": human_agent,
        "message": body.message,
        "reactions": reactions,
    })
