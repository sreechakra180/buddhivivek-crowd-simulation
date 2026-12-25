from app.llm import call_llm_groq, call_llm_json_groq, call_llm_nvidia, call_llm_json_nvidia
from app.config import settings
import logging
import random

logger = logging.getLogger("buddhi.router")

# Master profession registry — every human profession organized by domain
PROFESSION_REGISTRY = {
    "medical": [
        "General Physician", "Cardiologist", "Neurologist", "Psychiatrist",
        "Surgeon", "Pediatrician", "Oncologist", "Emergency Doctor",
        "Nurse", "Pharmacist", "Radiologist", "Physiotherapist",
        "Medical Researcher", "Hospital Administrator", "Paramedic"
    ],
    "education": [
        "School Teacher", "College Professor", "University Researcher",
        "School Principal", "Education Policy Maker", "Tutor",
        "Special Education Teacher", "Curriculum Designer", "School Counselor",
        "Student (Undergraduate)", "Student (Postgraduate)", "PhD Scholar"
    ],
    "technology": [
        "Software Engineer", "Data Scientist", "AI Researcher",
        "Cybersecurity Analyst", "Product Manager", "UX Designer",
        "DevOps Engineer", "Startup Founder", "Tech Investor", "CTO"
    ],
    "finance": [
        "Stock Trader", "Investment Banker", "Financial Analyst",
        "Retail Investor", "Venture Capitalist", "Economist",
        "Insurance Agent", "Tax Consultant", "Crypto Trader", "CFO"
    ],
    "law": [
        "Criminal Lawyer", "Corporate Lawyer", "Judge", "Public Prosecutor",
        "Legal Researcher", "Paralegal", "Human Rights Activist",
        "Policy Analyst", "Government Official", "Lobbyist"
    ],
    "sports": [
        "Professional Athlete", "Cricket Fan", "Football Fan",
        "Sports Coach", "Sports Journalist", "Sports Analyst",
        "Team Manager", "Fitness Trainer", "Sports Bettor", "Referee"
    ],
    "media": [
        "Journalist", "News Anchor", "Social Media Influencer",
        "Documentary Filmmaker", "Blogger", "Podcast Host",
        "PR Specialist", "Advertising Executive", "Editor", "Photographer"
    ],
    "science": [
        "Physicist", "Chemist", "Biologist", "Climate Scientist",
        "Astronomer", "Geologist", "Environmental Scientist",
        "Lab Researcher", "Science Communicator", "Science Policy Maker"
    ],
    "politics": [
        "Politician", "Political Analyst", "Voter (Urban)", "Voter (Rural)",
        "Political Journalist", "Party Worker", "Election Strategist",
        "Civil Servant", "Diplomat", "Activist"
    ],
    "business": [
        "Entrepreneur", "Small Business Owner", "CEO", "Marketing Manager",
        "Supply Chain Manager", "HR Manager", "Consultant",
        "Retail Shop Owner", "E-commerce Seller", "Business Journalist"
    ],
    "arts": [
        "Musician", "Painter", "Writer", "Actor", "Film Director",
        "Dancer", "Architect", "Fashion Designer", "Game Developer",
        "Art Critic"
    ],
    "agriculture": [
        "Farmer", "Agricultural Scientist", "Food Policy Expert",
        "Agri-Tech Entrepreneur", "Rural Worker", "Irrigation Engineer",
        "Veterinarian", "Food Safety Inspector", "Export Trader"
    ],
    "social": [
        "Social Worker", "NGO Volunteer", "Community Leader",
        "Religious Leader", "Retired Senior", "Homemaker",
        "Youth Activist", "Disability Rights Advocate", "Parent", "Student (School)"
    ],
    "general": [
        "Common Citizen", "Middle Class Worker", "Daily Wage Laborer",
        "Auto Driver", "Street Vendor", "Migrant Worker",
        "Government Employee", "Pensioner", "Unemployed Youth", "Housewife"
    ]
}

async def analyze_input(document: str) -> dict:
    """
    Analyze document using Groq (fast) or NVIDIA (fallback).
    Returns simulation configuration.
    """

    prompt = f"""You are BuddhiVivek's intelligent routing brain.
Analyze this document and decide the optimal simulation configuration.

DOCUMENT:
{document[:2000]}

AVAILABLE DOMAINS: {list(PROFESSION_REGISTRY.keys())}

Return ONLY this JSON (no explanation, no markdown):
{{
  "simulation_title": "short punchy title for this simulation (max 8 words)",
  "detected_category": "primary domain from available domains list",
  "complexity_score": 5,
  "recommended_agent_count": 100,
  "primary_domains": ["domain1", "domain2"],
  "profession_mix": {{
    "domain_name": 50,
    "domain_name": 50
  }},
  "key_stakeholders": ["Stakeholder 1", "Stakeholder 2"],
  "simulation_rationale": "one sentence: why these professions matter for this topic",
  "expected_controversy": "low | medium | high",
  "human_analogy": "one sentence comparing this simulation to a real human decision-making scenario"
}}

Rules:
- profession_mix values (integers) must sum to recommended_agent_count
- recommended_agent_count should be between 50 and 500
- Always include at least 2 domains
- Include general/social agents (15-20%) for every simulation
- For medical topics: prioritize medical + science + social
- For education topics: prioritize education + social + politics
- For financial topics: prioritize finance + business + technology
- For sports topics: prioritize sports + media + social
- For political topics: prioritize politics + media + social + law
- For technology topics: prioritize technology + business + finance
"""

    # Try Groq first (faster, free tier)
    try:
        raw_analysis = await call_llm_json_groq(
            system_prompt="You are BuddhiVivek's intelligent routing brain.",
            user_prompt=prompt,
            max_tokens=1024
        )
        if not isinstance(raw_analysis, dict):
            raise ValueError("Groq returned non-dict analysis")
        analysis = _ensure_analysis_defaults(raw_analysis)
    except Exception as e:
        logger.warning(f"Groq analysis failed: {e}. Falling back to NVIDIA.")
        # Fallback to NVIDIA
        try:
            raw_analysis = await call_llm_json_nvidia(
                system_prompt="You are BuddhiVivek's intelligent routing brain.",
                user_prompt=prompt,
                max_tokens=1024
            )
            if not isinstance(raw_analysis, dict):
                raise ValueError("NVIDIA returned non-dict analysis")
            analysis = _ensure_analysis_defaults(raw_analysis)
        except Exception as e2:
            logger.error(f"All LLM analysis failed: {e2}")
            analysis = _get_fallback_analysis()

    # Build actual profession list from the mix (now guaranteed to be a dict)
    try:
        selected_professions = _build_profession_list(analysis)
        
        # Secure numeric values
        try:
            agent_count = int(analysis.get("recommended_agent_count", 100))
        except (ValueError, TypeError):
            agent_count = 100
            
        analysis["recommended_agent_count"] = agent_count
        analysis["selected_professions"] = selected_professions[:agent_count]
        analysis["total_professions"] = len(set(analysis["selected_professions"]))
    except Exception as e3:
        logger.error(f"Post-processing analysis failed: {e3}")
        # Final safety net: override with fallback if processing broke
        analysis = _get_fallback_analysis()

    return analysis


def _ensure_analysis_defaults(analysis: dict) -> dict:
    """Ensure all required keys are present in analysis."""
    defaults = {
        "simulation_title": "BuddhiVivek Analysis",
        "detected_category": "general",
        "complexity_score": 5,
        "recommended_agent_count": 100,
        "primary_domains": ["general", "social"],
        "profession_mix": {"general": 80, "social": 20},
        "key_stakeholders": ["Common Citizen"],
        "simulation_rationale": "Generated analysis.",
        "expected_controversy": "medium",
        "human_analogy": "Community discussion scenario."
    }
    for key, value in defaults.items():
        if key not in analysis:
            analysis[key] = value
    return analysis


def _get_fallback_analysis() -> dict:
    """Return fallback analysis when all LLM calls fail."""
    return {
        "simulation_title": "General Simulation",
        "detected_category": "general",
        "complexity_score": 5,
        "recommended_agent_count": 100,
        "primary_domains": ["general", "social"],
        "profession_mix": {"general": 80, "social": 20},
        "key_stakeholders": ["Common Citizen"],
        "simulation_rationale": "Fallback analysis used.",
        "expected_controversy": "medium",
        "human_analogy": "Steady state discussion.",
        "selected_professions": ["Common Citizen"] * 80 + ["Social Worker"] * 20,
        "total_professions": 2
    }


def _build_profession_list(analysis: dict) -> list:
    """Build profession list from domain mix."""
    selected_professions = []
    for domain, count in analysis["profession_mix"].items():
        if domain in PROFESSION_REGISTRY:
            try:
                count = int(count)
            except (ValueError, TypeError):
                continue
            
            domain_professions = PROFESSION_REGISTRY[domain].copy()
            stakeholders_in_domain = [
                p for p in analysis.get("key_stakeholders", [])
                if p in domain_professions
            ]
            other_professions = [p for p in domain_professions if p not in stakeholders_in_domain]
            ordered = stakeholders_in_domain + other_professions

            if len(ordered) >= count:
                selected = random.sample(ordered, count)
            else:
                selected = ordered + random.choices(ordered, k=count - len(ordered))
            selected_professions.extend(selected)
    return selected_professions


async def get_quick_category(document: str) -> str:
    """Ultra-fast category detection using Groq."""
    try:
        content = await call_llm_groq(
            system_prompt="You are a categorization engine.",
            user_prompt=f"What is the primary category of this text? Reply with ONE word only from: medical education technology finance law sports media science politics business arts agriculture social general\n\nText: {document[:500]}",
            max_tokens=10,
            temperature=0,
            expect_json=False
        )
        return content.lower().strip()
    except Exception:
        # Fallback to NVIDIA
        try:
            content = await call_llm_nvidia(
                system_prompt="You are a categorization engine.",
                user_prompt=f"What is the primary category of this text? Reply with ONE word only from: medical education technology finance law sports media science politics business arts agriculture social general\n\nText: {document[:500]}",
                max_tokens=10,
                temperature=0,
                expect_json=False
            )
            return content.lower().strip()
        except Exception:
            return "general"
