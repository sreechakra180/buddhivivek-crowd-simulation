def inject_education_context(agents, topic):
    """
    Education domain logic:
    - Teachers prioritize student welfare, professors research.
    - Students debate from personal experience.
    - Pedagogy style and institution type logic.
    """
    for agent in agents:
        profession = agent.get("profession", "").lower()
        
        # Institution type
        if "school" in profession or "tutor" in profession:
            agent["institution_type"] = "school"
            agent["pedagogy_style"] = "traditional"
        elif "college" in profession or "university" in profession or "phd" in profession:
            agent["institution_type"] = "higher_ed"
            agent["pedagogy_style"] = "progressive"
        else:
            agent["institution_type"] = "none"
            agent["pedagogy_style"] = "experiential"
            
        # Role-based initial stance
        if any(role in profession for role in ["teacher", "professor", "principal"]):
            agent["initial_stance"] = f"From an academic standpoint, {agent['initial_stance']} (Prioritizing welfare)"
            agent["pedagogy_weight"] = 0.8
        elif "student" in profession:
            agent["initial_stance"] = f"From a student's perspective, {agent['initial_stance']} (Based on experience)"
            agent["pedagogy_weight"] = 0.4
        else:
            agent["pedagogy_weight"] = 0.6

    return agents
