import random
from typing import List, Dict


CRICKET_PERSONAS = [
    "hardcore fan",
    "casual viewer",
    "statistics nerd",
    "emotional supporter",
    "neutral analyst",
]

KNOWLEDGE_LEVELS = ["low", "medium", "high"]

# Regional biases for Indian cricket context
REGIONAL_PLAYER_BIAS = {
    "Tamil Nadu": "CSK and local Tamil Nadu players",
    "Maharashtra": "Mumbai Indians and Maharashtrian players",
    "Delhi": "Delhi Capitals and North Indian players",
    "Bengal": "KKR and East Indian players",
    "Punjab": "Punjab Kings and Punjabi players",
    "Telangana": "SRH and South Indian players",
    "Kerala": "RCB/CSK and Keralite players",
    "Gujarat": "Gujarat Titans and Gujarati players",
}


def inject_sports_context(agents: List[Dict], topic: str) -> List[Dict]:
    """Inject sports/cricket-specific context into agents.
    
    - Assigns cricket fan personas
    - Adds home_team_bias (0.0 neutral to 1.0 extreme fan)
    - Adds cricket_knowledge level
    - Injects regional bias into initial_stance for Indian cricket
    
    Args:
        agents: List of agent dicts.
        topic: The simulation topic.
        
    Returns:
        Modified list of agent dicts with sports attributes.
    """
    for agent in agents:
        # Assign cricket persona
        persona = random.choice(CRICKET_PERSONAS)
        agent["cricket_persona"] = persona

        # Home team bias — random float 0.0 to 1.0
        agent["home_team_bias"] = round(random.uniform(0.0, 1.0), 2)

        # Cricket knowledge level
        if persona == "statistics nerd":
            agent["cricket_knowledge"] = "high"
        elif persona == "neutral analyst":
            agent["cricket_knowledge"] = random.choice(["medium", "high"])
        elif persona == "hardcore fan":
            agent["cricket_knowledge"] = random.choice(["medium", "high"])
        elif persona == "casual viewer":
            agent["cricket_knowledge"] = random.choice(["low", "medium"])
        else:
            agent["cricket_knowledge"] = random.choice(KNOWLEDGE_LEVELS)

        # Regional bias — inject into stance based on culture
        culture = agent.get("culture", "")
        regional_bias = REGIONAL_PLAYER_BIAS.get(culture, "the national team")

        # Influence score tuning by persona
        if persona in ("statistics nerd", "neutral analyst"):
            agent["influence_score"] = round(random.uniform(0.6, 0.9), 2)
        elif persona == "hardcore fan":
            agent["influence_score"] = round(random.uniform(0.4, 0.8), 2)
        elif persona == "emotional supporter":
            agent["influence_score"] = round(random.uniform(0.3, 0.6), 2)
        else:  # casual viewer
            agent["influence_score"] = round(random.uniform(0.1, 0.4), 2)

        # Update initial stance with cricket framing + regional bias
        bias_strength = "strongly supports" if agent["home_team_bias"] > 0.6 else "casually follows"
        agent["initial_stance"] = (
            f"As a {persona} ({agent['cricket_knowledge']} knowledge) who {bias_strength} "
            f"{regional_bias}, my take on '{topic}': "
            f"{agent.get('initial_stance', 'Excited to watch!')}"
        )

    return agents
