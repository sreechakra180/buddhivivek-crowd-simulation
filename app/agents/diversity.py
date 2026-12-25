import numpy as np
from typing import List, Dict
from app.agents.models import AgentSchema
from app.agents.generator import generate_agents
import logging

logger = logging.getLogger(__name__)

async def enforce_diversity(agents: List[AgentSchema]) -> Dict:
    political_leans = [a.political_lean for a in agents]
    opinion_spread = np.std(political_leans) if political_leans else 0.0
    
    injected_count = 0
    if opinion_spread < 0.3:
        # Generate contrarian agents (political_lean > 0.7 or < -0.7)
        logger.info(f"Opinion spread ({opinion_spread:.2f}) is low. Injecting contrarians.")
        
        # Determine which side needs more weight to balance
        avg_lean = np.mean(political_leans) if political_leans else 0.0
        target_lean = 0.8 if avg_lean < 0 else -0.8
        
        # Inject 10% more agents
        extra_count = max(2, int(len(agents) * 0.2))
        # For simplicity, we manually create them or call generator with specific instructions
        # Here we'll simulate the injection by generating a small batch
        extra_agents = await generate_agents(
            topic="Contrarian views on the current simulation topic", 
            count=extra_count, 
            domain="general"
        )
        for ea in extra_agents:
            # Force extreme lean if not already extreme
            if abs(ea.political_lean) < 0.7:
                ea.political_lean = target_lean
            agents.append(ea)
            injected_count += 1
            
        # Recompute spread
        political_leans = [a.political_lean for a in agents]
        opinion_spread = np.std(political_leans)

    cultures = {a.culture for a in agents}
    culture_spread = len(cultures) / len(agents) if agents else 0.0
    
    if culture_spread < 0.3:
        logger.warning(f"Culture spread ({culture_spread:.2f}) is low. Consider more diverse regional seeds.")

    diversity_report = {
        "opinion_spread": float(opinion_spread),
        "culture_spread": float(culture_spread),
        "total_agents": len(agents),
        "injected_count": injected_count
    }
    
    return agents, diversity_report
