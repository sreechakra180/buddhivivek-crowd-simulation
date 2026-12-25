import json
import re
from uuid import uuid4
from typing import List, Optional
from app.config import settings
from app.agents.models import AgentSchema
from pydantic import ValidationError
from app.llm import call_llm_json, call_llm_json_groq, call_llm_json_nvidia
import logging

logger = logging.getLogger("buddhi.agents")

GENERATOR_SYSTEM_PROMPT = """
You are a population demographics engine for BuddhiVivek social simulation.
Your task is to generate a diverse group of agents based on a given topic and domain.

Each agent must have these EXACT fields:
- id: string (valid UUID4)
- name: string (Indian names)
- age: integer (18-70)
- profession: string
- political_lean: float (-1.0 to 1.0)
- emotion_bias: string (one of: anxious, optimistic, skeptical, neutral, contrarian)
- culture: string (one of: Tamil Nadu, Maharashtra, Delhi, Bengal, Punjab, Telangana, Kerala, Gujarat)
- influence_score: float (0.1 to 1.0)
- initial_stance: string (their first opinion on the topic, 1-2 sentences)

Return ONLY a JSON array like this:
[{"id":"550e8400-e29b-41d4-a716-446655440000","name":"Rajesh Kumar","age":35,"profession":"Teacher","political_lean":0.2,"emotion_bias":"optimistic","culture":"Maharashtra","influence_score":0.6,"initial_stance":"This is important for our community."}]

Ensure diversity in age, profession, culture, and viewpoints.
"""

async def generate_agents(
    topic: str,
    count: int,
    domain: str,
    profession_list: Optional[List[str]] = None,
) -> List[AgentSchema]:
    """Generate diverse agents for simulation."""

    prompt = f"""Generate {count} diverse agents for this topic:

TOPIC: {topic[:150]}
DOMAIN: {domain}

Return a JSON array with exactly {count} agent objects."""

    async def attempt_generation(prompt: str):
        try:
            # Use NVIDIA API for agent generation per user request
            content = await call_llm_json_nvidia(
                system_prompt=GENERATOR_SYSTEM_PROMPT,
                user_prompt=prompt,
                max_tokens=2048,
            )

            # Handle if result is a dict instead of list
            if isinstance(content, dict):
                content = content.get("agents", [content])
            elif not isinstance(content, list):
                # Try to extract JSON array from string
                match = re.search(r'\[.*\]', str(content), re.DOTALL)
                if match:
                    content = json.loads(match.group())
                else:
                    content = [content]

        except Exception as e:
            logger.error(f"API call failed: {e}")
            return None

        try:
            agents = []
            valid_emotions = ["anxious", "optimistic", "skeptical", "neutral", "contrarian"]
            valid_cultures = ["Tamil Nadu", "Maharashtra", "Delhi", "Bengal", "Punjab", "Telangana", "Kerala", "Gujarat"]
            
            for i, item in enumerate(content):
                if not isinstance(item, dict):
                    continue

                # Ensure UUID: MUST be a valid UUID string
                item["id"] = str(uuid4())

                # Secure required fields
                if "name" not in item:
                    item["name"] = f"Agent {i+1}"
                
                # Robust type casting for numeric fields
                try: item["age"] = int(item.get("age", 25 + (i % 30)))
                except: item["age"] = 25 + (i % 30)
                
                try: item["political_lean"] = float(item.get("political_lean", 0.0))
                except: item["political_lean"] = 0.0
                
                try: item["influence_score"] = float(item.get("influence_score", 0.5))
                except: item["influence_score"] = 0.5
                
                # Enforce Literal constraints (case-insensitive mapping)
                raw_emotion = str(item.get("emotion_bias", "neutral")).lower()
                item["emotion_bias"] = raw_emotion if raw_emotion in valid_emotions else "neutral"
                
                # Loose match for culture (handle common LLM naming variations)
                raw_culture = str(item.get("culture", "Delhi")).strip()
                match_culture = next((c for c in valid_cultures if c.lower() == raw_culture.lower()), "Delhi")
                item["culture"] = match_culture

                if "profession" not in item:
                    item["profession"] = profession_list[i % len(profession_list)] if profession_list else "Worker"
                if "initial_stance" not in item:
                    item["initial_stance"] = f"As a {item['profession']}, I think this is an interesting topic."

                # Override profession if domain-specific list provided
                if profession_list:
                    item["profession"] = profession_list[i % len(profession_list)]

                # Clamp values to schema constraints
                item["age"] = max(18, min(70, item["age"]))
                item["political_lean"] = max(-1.0, min(1.0, item["political_lean"]))
                item["influence_score"] = max(0.1, min(1.0, item["influence_score"]))

                try:
                    agents.append(AgentSchema(**item))
                except Exception as ve:
                    logger.warning(f"Agent {i} schema validation failed ({ve}). Creating safe fallback.")
                    # Last resort: generate a safe synthetic agent for this slot
                    item["emotion_bias"] = "neutral"
                    item["culture"] = "Delhi"
                    try:
                        agents.append(AgentSchema(**item))
                    except:
                        pass # Should never happen with fixed values

            return agents if agents else None

        except Exception as e:
            logger.error(f"Failed to process agents array: {e}")
            return None

    agents = await attempt_generation(prompt)
    if agents is None:
        # Retry with simpler prompt
        simple_prompt = f"Generate {count} agents for {domain}. Return JSON array."
        logger.info(f"Retrying with simpler prompt...")
        agents = await attempt_generation(simple_prompt)

        if agents is None:
            # Last resort: generate synthetic agents
            logger.info("Generating synthetic agents as fallback...")
            agents = _generate_synthetic_agents(count, topic, domain, profession_list)

    # Enforce constraints
    cultures = {a.culture for a in agents}
    emotions = {a.emotion_bias for a in agents}
    ages = [a.age for a in agents]
    age_spread = max(ages) - min(ages) if ages else 0

    if len(cultures) < 3:
        logger.warning(f"Culture diversity low ({len(cultures)} < 3)")
    if len(emotions) < 3:
        logger.warning(f"Emotion diversity low ({len(emotions)} < 3)")
    if age_spread < 20:
        logger.warning(f"Age spread low ({age_spread} < 20)")

    logger.info(f"Generated {len(agents)} agents successfully")
    return agents


def _generate_synthetic_agents(
    count: int,
    topic: str,
    domain: str,
    profession_list: Optional[List[str]] = None,
) -> List[AgentSchema]:
    """Generate synthetic agents as fallback when LLM fails."""
    import random

    names = [
        "Rajesh Kumar", "Priya Sharma", "Amit Patel", "Sneha Reddy",
        "Vikram Singh", "Anita Desai", "Rahul Gandhi", "Meera Iyer",
        "Arjun Kapoor", "Deepa Menon", "Sanjay Gupta", "Kavita Joshi",
        "Manoj Verma", "Pooja Nair", "Suresh Pillai", "Ritu Kapoor",
    ]

    cultures = ["Tamil Nadu", "Maharashtra", "Delhi", "Bengal", "Punjab", "Telangana", "Kerala", "Gujarat"]
    emotions = ["anxious", "optimistic", "skeptical", "neutral", "contrarian"]

    default_professions = [
        "Teacher", "Engineer", "Doctor", "Student", "Farmer",
        "Business Owner", "Government Employee", "Journalist",
    ]

    agents = []
    for i in range(count):
        name = names[i % len(names)]
        culture = cultures[i % len(cultures)]
        emotion = emotions[i % len(emotions)]
        profession = profession_list[i % len(profession_list)] if profession_list else default_professions[i % len(default_professions)]

        agent = AgentSchema(
            id=str(uuid4()),
            name=name,
            age=20 + (i * 13) % 50,  # spreads 20 to 69, even in small groups
            profession=profession,
            political_lean=round((i - count/2) / (count/2), 2),
            emotion_bias=emotion,
            culture=culture,
            influence_score=round(0.3 + (i % 7) * 0.1, 2),
            initial_stance=f"As a {profession} from {culture}, I have thoughts on {topic[:50]}...",
        )
        agents.append(agent)

    logger.info(f"Generated {count} synthetic agents")
    return agents
