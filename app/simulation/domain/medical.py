def inject_medical_context(agents, topic):
    """
    Medical domain logic:
    - Doctors get broad views, specialists get narrow expert views.
    - Medical authority affects initial weight.
    - Evidence-based reasoning for researchers.
    """
    for agent in agents:
        profession = agent.get("profession", "").lower()
        
        # Assign medical authority
        if any(doc in profession for doc in ["doctor", "physician", "surgeon", "specialist", "medical researcher", "administrator"]):
            agent["medical_authority"] = 0.9
            agent["evidence_based"] = True
            agent["initial_stance"] = f"My clinical experience shows that {agent['initial_stance']}"
            agent["medical_ethics_weight"] = 0.8
        elif any(nurse in profession for nurse in ["nurse", "pharmacist", "paramedic", "physiotherapist"]):
            agent["medical_authority"] = 0.6
            agent["evidence_based"] = True
            agent["medical_ethics_weight"] = 0.7
        else:
            agent["medical_authority"] = 0.2
            agent["evidence_based"] = False
            agent["medical_ethics_weight"] = 0.4

        # Specialists get narrow views
        if any(spec in profession for spec in ["cardiologist", "neurologist", "oncologist", "pediatrician"]):
             agent["initial_stance"] = f"From a specialist's perspective, {agent['initial_stance']}"

    return agents
