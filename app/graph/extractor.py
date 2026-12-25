import json
from uuid import uuid4
from typing import Dict, List
from app.config import settings
from app.llm import call_llm_json

class ExtractorError(Exception):
    """Raised when entity extraction fails after retries."""
    pass

EXTRACTOR_SYSTEM_PROMPT = (
    "You are a knowledge graph extraction engine. "
    "Extract all entities and relationships from the given text. "
    "Return only valid JSON, no explanation."
)

FULL_USER_PROMPT = """You must return ONLY a JSON object with keys 'entities' and 'relationships'. No other text.
Extract entities and relationships from this text: {text}

Return JSON in this exact format:
{{
  "entities": [
    {{"id": "uuid4", "name": "string", "type": "person|org|event|topic|location", "description": "string"}}
  ],
  "relationships": [
    {{"source_id": "string", "relation": "string", "target_id": "string", "weight": 0.5}}
  ]
}}"""

SIMPLIFIED_USER_PROMPT = """You must return ONLY a JSON object with keys 'entities' and 'relationships'. No other text.
From this text, extract key entities and how they relate.

Text: {text}

Return ONLY this JSON structure:
{{
  "entities": [{{"id": "unique_id", "name": "entity name", "type": "person", "description": "brief"}}],
  "relationships": [{{"source_id": "id1", "relation": "relates_to", "target_id": "id2", "weight": 0.5}}]
}}"""

def _validate_and_clean(data: Dict) -> Dict:
    """Validate extracted data and remove orphan relationships."""
    entities = data.get("entities", [])
    relationships = data.get("relationships", [])

    if not entities:
        raise ValueError("Entities list is empty")

    # Ensure every entity has an id
    for entity in entities:
        if "id" not in entity or not entity["id"]:
            entity["id"] = str(uuid4())

    # Build set of valid entity IDs
    valid_ids = {e["id"] for e in entities}

    # Filter out orphan relationships
    clean_relationships = [
        r for r in relationships
        if r.get("source_id") in valid_ids and r.get("target_id") in valid_ids
    ]

    # Clamp weights to 0-1
    for r in clean_relationships:
        r["weight"] = max(0.0, min(1.0, float(r.get("weight", 0.5))))

    return {
        "entities": entities,
        "relationships": clean_relationships,
        "entity_count": len(entities),
        "relation_count": len(clean_relationships),
    }

async def extract_entities(text: str) -> Dict:
    """Extract entities and relationships from text using NVIDIA NIM API."""
    # First attempt — full prompt
    try:
        data = await call_llm_json(
            system_prompt=EXTRACTOR_SYSTEM_PROMPT,
            user_prompt=FULL_USER_PROMPT.format(text=text),
            max_tokens=1024
        )
        return _validate_and_clean(data)
    except Exception as e:
        print(f"First extraction attempt failed: {e}")

    # Second attempt — simplified prompt
    try:
        data = await call_llm_json(
            system_prompt=EXTRACTOR_SYSTEM_PROMPT,
            user_prompt=SIMPLIFIED_USER_PROMPT.format(text=text),
            max_tokens=1024
        )
        return _validate_and_clean(data)
    except Exception as e:
        raise ExtractorError(f"Entity extraction failed after 2 attempts: {e}")
