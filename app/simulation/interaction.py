import json
from typing import List, Dict
from app.db.redis_client import get_redis_client


def log_influence(
    simulation_id: str,
    influencer_id: str,
    influenced_id: str,
    round_num: int,
    post_content: str,
) -> None:
    """Store an influence event in Redis sorted set."""
    try:
        key = f"sim:{simulation_id}:influence"
        event = json.dumps({
            "influencer_id": influencer_id,
            "influenced_id": influenced_id,
            "round_num": round_num,
            "post_content": post_content,
        })
        get_redis_client().zadd(key, {event: round_num})
    except Exception as e:
        print(f"Redis error logging influence: {e}")


def get_influence_graph(simulation_id: str) -> List[Dict]:
    """Return all influence events sorted by round."""
    try:
        key = f"sim:{simulation_id}:influence"
        raw_events = get_redis_client().zrangebyscore(key, "-inf", "+inf")
        valid = []
        for e in raw_events:
            try:
                valid.append(json.loads(e))
            except Exception:
                pass
        return valid
    except Exception as e:
        print(f"Redis error getting influence graph: {e}")
        return []


def get_top_influencers(simulation_id: str, top_n: int = 5) -> List[Dict]:
    """Return top N influencers by number of influence events."""
    events = get_influence_graph(simulation_id)
    counts: Dict[str, int] = {}
    for event in events:
        aid = event.get("influencer_id", "")
        counts[aid] = counts.get(aid, 0) + 1

    sorted_influencers = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [{"agent_id": aid, "influence_count": count} for aid, count in sorted_influencers]


def log_influence_from_action(
    simulation_id: str,
    poster_agent: Dict,
    all_agents: List[Dict],
    round_num: int,
    post_content: str,
) -> None:
    """Log influence targeting the 3 agents with closest political_lean."""
    poster_id = str(poster_agent.get("id", ""))
    poster_lean = poster_agent.get("political_lean", 0.0)

    candidates = [
        a for a in all_agents if str(a.get("id", "")) != poster_id
    ]
    candidates.sort(key=lambda a: abs(a.get("political_lean", 0.0) - poster_lean))
    closest = candidates[:3]

    for target in closest:
        target_id = str(target.get("id", ""))
        log_influence(simulation_id, poster_id, target_id, round_num, post_content)
