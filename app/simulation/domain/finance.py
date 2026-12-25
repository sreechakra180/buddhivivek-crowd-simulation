import random
from typing import List, Dict


FINANCE_PROFESSIONS = [
    "trader", "retail investor", "analyst", "fund manager",
    "crypto enthusiast", "financial journalist",
]

INFLUENCE_BY_ROLE = {
    "analyst": (0.8, 1.0),
    "fund manager": (0.8, 1.0),
    "trader": (0.5, 0.8),
    "financial journalist": (0.6, 0.9),
    "crypto enthusiast": (0.3, 0.6),
    "retail investor": (0.2, 0.5),
}

SENTIMENTS = ["bullish", "bearish", "neutral"]


def inject_finance_context(agents: List[Dict], topic: str) -> List[Dict]:
    """Inject finance-specific context into agents.
    
    - Reassigns professions to finance roles
    - Weights influence_score by expertise
    - Adds finance_sentiment to each agent
    
    Args:
        agents: List of agent dicts.
        topic: The simulation topic (used for sentiment bias).
        
    Returns:
        Modified list of agent dicts with finance attributes.
    """
    for agent in agents:
        # Assign a finance profession
        profession = random.choice(FINANCE_PROFESSIONS)
        agent["profession"] = profession

        # Weight influence_score by role
        low, high = INFLUENCE_BY_ROLE.get(profession, (0.3, 0.6))
        agent["influence_score"] = round(random.uniform(low, high), 2)

        # Assign finance sentiment
        # Analysts and fund managers lean slightly bullish/bearish based on political lean
        lean = agent.get("political_lean", 0.0)
        if profession in ("analyst", "fund manager"):
            agent["finance_sentiment"] = "bullish" if lean > 0.2 else "bearish" if lean < -0.2 else "neutral"
        else:
            agent["finance_sentiment"] = random.choice(SENTIMENTS)

        # Update initial stance with finance framing
        agent["initial_stance"] = (
            f"As a {profession} ({agent['finance_sentiment']}), "
            f"my view on '{topic}' is: {agent.get('initial_stance', 'No opinion yet')}"
        )

    return agents
