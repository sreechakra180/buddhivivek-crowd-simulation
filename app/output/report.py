import asyncio
import json
from datetime import datetime, timezone
from typing import List, Dict
from app.config import settings
from app.llm import call_llm_json
from app.intelligence.explainer import (
    get_influence_chains,
    get_opinion_shift_report,
    get_narrative_dominance,
)

REPORT_SYSTEM_PROMPT = (
    "You are a predictive intelligence analyst. You have just run a social "
    "simulation with thousands of AI agents. Synthesize the results into a "
    "clear, actionable prediction report."
)

REQUIRED_KEYS = [
    "executive_summary",
    "predicted_outcome",
    "confidence",
    "confidence_reasoning",
    "key_narratives",
    "dissenting_views",
    "key_influencers",
    "inflection_points",
    "domain_specific_insight",
    "recommended_actions",
    "risk_factors",
]

DEFAULTS = {
    "executive_summary": "No summary available.",
    "predicted_outcome": "Outcome unclear.",
    "confidence": 0.5,
    "confidence_reasoning": "Insufficient data for confidence assessment.",
    "key_narratives": [],
    "dissenting_views": [],
    "key_influencers": [],
    "inflection_points": [],
    "domain_specific_insight": "No domain-specific insight available.",
    "recommended_actions": [],
    "risk_factors": [],
}


async def generate_report(
    simulation_id: str,
    simulation_result: Dict,
    agents: List[Dict],
    domain: str,
) -> Dict:
    """Generate a comprehensive prediction report from simulation results.

    Collects intelligence data in parallel, then uses Claude to synthesize
    a structured prediction report.

    Args:
        simulation_id: UUID of the simulation.
        simulation_result: Dict from SimulationArena.run().
        agents: List of agent dicts.
        domain: Simulation domain (finance, sports, etc.).

    Returns:
        Complete report dict with all required keys + metadata.
    """
    # Collect all intelligence in parallel
    influence_chains, opinion_shifts, narrative_dom = await asyncio.gather(
        asyncio.to_thread(get_influence_chains, simulation_id, 5),
        get_opinion_shift_report(simulation_id, agents),
        asyncio.to_thread(
            get_narrative_dominance,
            simulation_id,
            simulation_result.get("narrative_clusters", {}),
        ),
    )

    final_world_state = simulation_result.get("final_world_state", "")

    # Build the data payload for Claude
    data_payload = json.dumps({
        "influence_chains": influence_chains,
        "opinion_shifts": opinion_shifts,
        "narrative_dominance": narrative_dom,
        "final_world_state": final_world_state,
        "domain": domain,
        "agent_count": len(agents),
        "rounds_completed": simulation_result.get("rounds_completed", 0),
    }, indent=2, default=str)

    user_prompt = (
        f"Here is the complete simulation data:\n\n{data_payload}\n\n"
        f"Synthesize this into a prediction report. Return JSON with these exact keys:\n"
        f'{{\n'
        f'  "executive_summary": "3-4 sentences, plain language",\n'
        f'  "predicted_outcome": "one clear sentence",\n'
        f'  "confidence": 0.0-1.0,\n'
        f'  "confidence_reasoning": "why this confidence level",\n'
        f'  "key_narratives": ["3-5 narrative strings that dominated"],\n'
        f'  "dissenting_views": ["2-3 minority opinion strings"],\n'
        f'  "key_influencers": ["top 3 agent names and their role"],\n'
        f'  "inflection_points": ["rounds where opinion shifted dramatically"],\n'
        f'  "domain_specific_insight": "tailored to {domain}",\n'
        f'  "recommended_actions": ["3 actionable recommendations"],\n'
        f'  "risk_factors": ["2-3 things that could make this prediction wrong"]\n'
        f'}}\n\nReturn ONLY the JSON object.'
    )

    try:
        report = await call_llm_json(
            system_prompt=REPORT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=2048
        )
    except Exception as e:
        print(f"Report generation via LLM failed: {e}")
        report = {}

    # Validate all required keys — fill missing with defaults
    for key in REQUIRED_KEYS:
        if key not in report:
            report[key] = DEFAULTS[key]

    # Clamp confidence
    report["confidence"] = max(0.0, min(1.0, float(report.get("confidence", 0.5))))

    # Add metadata
    report["metadata"] = {
        "simulation_id": simulation_id,
        "agent_count": len(agents),
        "rounds_completed": simulation_result.get("rounds_completed", 0),
        "domain": domain,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    # Attach raw intelligence for drill-down
    report["raw_intelligence"] = {
        "influence_chains": influence_chains,
        "opinion_shifts": opinion_shifts,
        "narrative_dominance": narrative_dom,
    }

    return report
