def inject_science_context(agents, topic):
    """
    Science domain logic:
    - Scientists argue from data.
    - Research credibility and communicative translation.
    """
    for agent in agents:
        profession = agent.get("profession", "").lower()
        
        # Research credibility
        if any(sc in profession for sc in ["scientist", "researcher", "physicist", "chemist", "biologist"]):
             agent["research_credibility"] = 0.9
             agent["opinion_change_threshold"] = 0.8
             agent["initial_stance"] = f"Based on peer-reviewed data and clinical evidence, {agent['initial_stance']}"
        elif "communicator" in profession or "education" in profession:
             agent["is_bridge_agent"] = True
             agent["initial_stance"] = f"Translating complex data for the public, we see {agent['initial_stance']}"
        else:
             agent["research_credibility"] = 0.3
             
    return agents
