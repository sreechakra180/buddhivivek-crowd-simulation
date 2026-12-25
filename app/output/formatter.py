from datetime import datetime, timezone
from typing import Dict, List, Optional


def success_response(data: Dict, message: str = "success") -> Dict:
    """Wrap data in a standard success envelope.

    Returns:
        {success: True, data, message, error: None, timestamp}
    """
    return {
        "success": True,
        "data": data,
        "message": message,
        "error": None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def error_response(error: str, code: int = 400) -> Dict:
    """Wrap error in a standard error envelope.

    Returns:
        {success: False, data: None, message: None, error, code, timestamp}
    """
    return {
        "success": False,
        "data": None,
        "message": None,
        "error": error,
        "code": code,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def format_simulation_status(
    simulation: Dict, include_report: bool = False
) -> Dict:
    """Return a clean, public-facing simulation object.

    Strips internal Redis keys and raw influence logs.
    If include_report is True, embeds the full prediction report.
    """
    rounds_completed = simulation.get("rounds_completed", 0)
    total_rounds = simulation.get("rounds", simulation.get("total_rounds", rounds_completed))
    progress_pct = round((rounds_completed / total_rounds * 100) if total_rounds else 0, 1)

    result = {
        "id": simulation.get("simulation_id", simulation.get("id", "")),
        "status": simulation.get("status", "unknown"),
        "domain": simulation.get("domain", "general"),
        "agent_count": simulation.get("agent_count", 0),
        "rounds_completed": rounds_completed,
        "progress_pct": progress_pct,
        "created_at": simulation.get("created_at", ""),
        "estimated_completion": simulation.get("estimated_completion", ""),
        "live_state": simulation.get("live_state", None)
    }

    if include_report and "report" in simulation:
        result["report"] = simulation["report"]

    return result


def format_agent_list(agents: List[Dict]) -> List[Dict]:
    """Strip internal fields and return clean agent list.

    Removes: memory raw data, Redis keys, internal IDs, raw logs.
    Keeps: id, name, age, profession, culture, emotion_bias,
           influence_score, current_stance.
    """
    PUBLIC_KEYS = {
        "id", "name", "age", "profession", "culture",
        "emotion_bias", "influence_score", "current_stance",
        "initial_stance", "political_lean",
    }

    clean = []
    for agent in agents:
        filtered = {}
        for key in PUBLIC_KEYS:
            if key in agent:
                filtered[key] = agent[key]

        # Map initial_stance to current_stance if current_stance missing
        if "current_stance" not in filtered and "initial_stance" in filtered:
            filtered["current_stance"] = filtered.pop("initial_stance")

        clean.append(filtered)

    return clean


def format_benchmark(domain_stats: Dict) -> Dict:
    """Format benchmark stats for API response / charting.

    Rounds all floats to 2 decimal places, adds letter grade,
    formats accuracy_trend for chart consumption.
    """
    avg = domain_stats.get("avg_accuracy", 0.0)

    # Assign grade
    if avg > 0.8:
        grade = "A"
    elif avg >= 0.6:
        grade = "B"
    elif avg >= 0.4:
        grade = "C"
    else:
        grade = "D"

    # Format accuracy trend for charting
    raw_trend = domain_stats.get("accuracy_trend", [])
    formatted_trend = []
    for i, score in enumerate(raw_trend):
        formatted_trend.append({
            "index": i + 1,
            "score": round(float(score), 2),
        })

    return {
        "domain": domain_stats.get("domain", ""),
        "total_predictions": domain_stats.get("total_predictions", 0),
        "scored_count": domain_stats.get("scored_count", 0),
        "avg_accuracy": round(float(avg), 2),
        "accuracy_trend": formatted_trend,
        "grade": grade,
        "best_prediction_id": domain_stats.get("best_prediction_id"),
        "worst_prediction_id": domain_stats.get("worst_prediction_id"),
    }
