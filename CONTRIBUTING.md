# Contributing to Buddhi

Thank you for your interest in extending Buddhi! Our goal is to make the simulation engine applicable to diverse domains ranging from marketing to geopolitics. Follow the instructions below to contribute a new domain module.

## Adding a New Domain Module

Buddhi adapts completely to different contexts (Sports, Finance, etc.) via its custom **Domain Modules**. When a simulation runs with a specific domain, the agents' professions, emotional biases, and knowledge spaces are tuned automatically.

To add a new domain, follow these 5 steps:

### Step 1: Create the Domain File
Create a new file under the domain directory: `app/simulation/domain/{domain_name}.py`

### Step 2: Implement the Context Injector
Implement the method `inject_{domain_name}_context(agents, topic) -> list`. This method must modify the raw generated agents and supply domain-specific fields (e.g., professions). Look at `finance.py` or `sports.py` directly for advanced examples. 

**Code Template:**
```python
from typing import List, Dict
from copy import deepcopy

def inject_mydomain_context(agents: List[Dict], topic: str) -> List[Dict]:
    """Inject domain-specific contexts into generic agents."""
    
    modified = deepcopy(agents)
    
    # Custom domain logic here
    # Example: Override professions based on emotional bias
    for agent in modified:
        if agent.get("emotion_bias") == "optimistic":
            agent["profession"] = "Domain Enthusiast"
        else:
            agent["profession"] = "Domain Skeptic"
            
        # Optional: Add custom domain state keys to profile
        profile = agent.get("profile", {})
        profile["domain_specialty"] = "General"
        agent["profile"] = profile
        
    return modified
```

### Step 3: Add to Domain Enum
Open `app/config.py` and ensure the new domain identifier is acceptable in whatever Enums or string definitions govern the API inputs (if strict validation is used).

### Step 4: Wire it in SimulationArena
Open `app/simulation/arena.py`, import your new injector function at the top, and wire it into the domain injection block inside `__init__` or `run()` equivalent setup hooks:

```python
from app.simulation.domain.mydomain import inject_mydomain_context

# Inside arena pipeline:
if domain == "mydomain":
    self.agents = inject_mydomain_context(self.agents, topic)
```

### Step 5: Write Tests
To maintain high coverage and guarantee stability, add at least **2 tests** validating your injection logic in `tests/test_simulation.py`.

Example:
1. Test that the professions are correctly overwritten for "mydomain".
2. Test that edge-case agents (e.g., missing data) are handled safely explicitly by your `{domain_name}.py` file.

Once tests pass with `pytest tests/ --cov=app`, open a pull request!
