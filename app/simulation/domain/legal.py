def inject_legal_context(agents, topic):
    """
    Legal domain logic:
    - Lawyers argue from precedent.
    - Judges weigh both sides.
    - Activists argue from rights.
    """
    for agent in agents:
        profession = agent.get("profession", "").lower()
        
        # Legal framework assignment
        if "corporate" in profession or "business" in profession:
            agent["legal_framework"] = "corporate"
        elif "criminal" in profession:
            agent["legal_framework"] = "criminal"
        elif "civil" in profession or "rights" in profession:
            agent["legal_framework"] = "constitutional"
        else:
            agent["legal_framework"] = "civil"
            
        # Role-based logic
        if any(law in profession for law in ["lawyer", "solicitor", "paralegal"]):
            agent["initial_stance"] = f"Based on legal precedent and statute, {agent['initial_stance']}"
            agent["precedent_weight"] = 0.9
        elif "judge" in profession:
             agent["initial_stance"] = f"After weighing the evidence on both sides, {agent['initial_stance']}"
             agent["impartiality_index"] = 0.8
        elif "activist" in profession:
             agent["initial_stance"] = f"Asserting individual rights and justice, {agent['initial_stance']}"
             agent["rights_focus"] = 0.9
             
    return agents
