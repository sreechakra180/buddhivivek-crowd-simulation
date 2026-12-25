def inject_media_context(agents, topic):
    """
    Media domain logic:
    - Journalists spread information fastest.
    - Influencers at risk for misinformation.
    - reach_multiplier logic.
    """
    for agent in agents:
        profession = agent.get("profession", "").lower()
        
        # Influence boost and reach multiplier
        if any(j in profession for j in ["journalist", "anchor", "news"]):
            agent["influence_score"] = min(1.0, agent.get("influence_score", 0.1) + 0.3)
            agent["reach_multiplier"] = 7
            agent["verification_delay"] = 0.2
        elif "influencer" in profession or "blogger" in profession:
            agent["misinformation_risk"] = 0.6
            agent["reach_multiplier"] = 10
            agent["initial_stance"] = f"Hey everyone! Check this out - {agent['initial_stance']}"
        elif "editor" in profession:
            agent["verification_delay"] = 0.8
            agent["trust_multiplier"] = 1.2
            
    return agents
