import json
from typing import List, Dict, Optional
from app.db.redis_client import get_redis_client


def save_memory(agent_id: str, interaction: Dict):
    key = f"agent:{agent_id}:memory"
    interaction_json = json.dumps(interaction)
    try:
        client = get_redis_client()
        client.lpush(key, interaction_json)
        client.ltrim(key, 0, 4)
    except Exception as e:
        print(f"Redis error saving memory: {e}")


def get_memory(agent_id: str) -> List[Dict]:
    key = f"agent:{agent_id}:memory"
    try:
        client = get_redis_client()
        interactions = client.lrange(key, 0, -1)
        valid = []
        for item in interactions:
            try:
                valid.append(json.loads(item))
            except Exception:
                pass
        return valid
    except Exception as e:
        print(f"Redis error getting memory: {e}")
        return []


def clear_memory(simulation_id: str):
    try:
        client = get_redis_client()
        cursor = "0"
        while cursor != 0:
            cursor, keys = client.scan(cursor=cursor, match="agent:*:memory")
            if keys:
                client.delete(*keys)
    except Exception as e:
        print(f"Redis error clearing memory: {e}")
