import json
import uuid
from typing import Dict, List, Optional
from datetime import datetime, timedelta, timezone
from sqlalchemy import select, func
from app.config import settings
from app.db.models import Prediction, Simulation
from app.db.session import get_sync_session
from app.llm import call_llm_json


def save_prediction(
    simulation_id: str,
    prediction: Dict,
    domain: str,
    resolve_days: int = 7,
) -> Dict:
    """Store a prediction in the PostgreSQL Prediction table.
    
    Args:
        simulation_id: UUID of the simulation.
        prediction: Dict with summary, confidence, key_narratives,
                    dissenting_views, predicted_outcome.
        domain: The simulation domain (finance, sports, etc.).
        resolve_days: Days until the prediction should be resolved.
        
    Returns:
        Dict with prediction id and resolve_at timestamp.
    """
    session = get_sync_session()
    try:
        pred = Prediction(
            id=uuid.uuid4(),
            simulation_id=uuid.UUID(simulation_id) if isinstance(simulation_id, str) else simulation_id,
            summary=prediction.get("summary", ""),
            confidence=prediction.get("confidence", 0.0),
            key_narratives=prediction.get("key_narratives", []),
            dissenting_views=prediction.get("dissenting_views", []),
            predicted_outcome=prediction.get("predicted_outcome", ""),
            actual_outcome=None,
            accuracy_score=None,
            resolve_at=datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=resolve_days),
        )
        session.add(pred)
        session.commit()
        session.refresh(pred)

        return {
            "prediction_id": str(pred.id),
            "simulation_id": simulation_id,
            "resolve_at": pred.resolve_at.isoformat(),
        }
    except Exception as e:
        session.rollback()
        raise e
    finally:
        session.close()


async def score_prediction(simulation_id: str, actual_outcome: str) -> Dict:
    """Score a prediction against the actual outcome using NVIDIA NIM API.
    
    Args:
        simulation_id: UUID of the simulation.
        actual_outcome: What actually happened.
        
    Returns:
        Dict with simulation_id, predicted_outcome, actual_outcome,
        accuracy_score, reasoning.
    """
    session = get_sync_session()
    try:
        sim_uuid = uuid.UUID(simulation_id) if isinstance(simulation_id, str) else simulation_id
        pred = session.query(Prediction).filter(
            Prediction.simulation_id == sim_uuid
        ).first()

        if not pred:
            raise ValueError(f"No prediction found for simulation {simulation_id}")

        predicted = pred.predicted_outcome or ""

        # Call LLM to score
        prompt = (
            f"Given predicted outcome: \"{predicted}\" and actual outcome: "
            f"\"{actual_outcome}\", score the accuracy from 0.0 to 1.0.\n\n"
            f"Return JSON: {{\"score\": float, \"reasoning\": \"string\"}}"
        )

        result = await call_llm_json(
            system_prompt="You are a prediction scoring engine. Return only valid JSON.",
            user_prompt=prompt,
            max_tokens=1024
        )

        score = max(0.0, min(1.0, float(result.get("score", 0.0))))
        reasoning = result.get("reasoning", "")

        # Update prediction row
        pred.actual_outcome = actual_outcome
        pred.accuracy_score = score
        session.commit()

        return {
            "simulation_id": simulation_id,
            "predicted_outcome": predicted,
            "actual_outcome": actual_outcome,
            "accuracy_score": score,
            "reasoning": reasoning,
        }
    except Exception as e:
        session.rollback()
        raise e
    finally:
        session.close()


def get_domain_accuracy(domain: str) -> Dict:
    """Get accuracy statistics for all scored predictions in a domain.
    
    Returns:
        Dict with domain, total_predictions, scored_count, avg_accuracy,
        accuracy_trend (last 10), best/worst prediction IDs.
    """
    session = get_sync_session()
    try:
        # Join with Simulation to filter by domain
        preds = (
            session.query(Prediction)
            .join(Simulation, Prediction.simulation_id == Simulation.id)
            .filter(Simulation.domain == domain)
            .all()
        )

        total = len(preds)
        scored = [p for p in preds if p.accuracy_score is not None]
        scored_count = len(scored)

        if scored_count == 0:
            return {
                "domain": domain,
                "total_predictions": total,
                "scored_count": 0,
                "avg_accuracy": 0.0,
                "accuracy_trend": [],
                "best_prediction_id": None,
                "worst_prediction_id": None,
            }

        scores = [p.accuracy_score for p in scored]
        avg_accuracy = round(sum(scores) / len(scores), 4)

        # Last 10 scores (sorted by resolve_at for trend)
        scored_sorted = sorted(scored, key=lambda p: p.resolve_at or datetime.min)
        accuracy_trend = [round(p.accuracy_score, 2) for p in scored_sorted[-10:]]

        # Best and worst
        best = max(scored, key=lambda p: p.accuracy_score)
        worst = min(scored, key=lambda p: p.accuracy_score)

        return {
            "domain": domain,
            "total_predictions": total,
            "scored_count": scored_count,
            "avg_accuracy": avg_accuracy,
            "accuracy_trend": accuracy_trend,
            "best_prediction_id": str(best.id),
            "worst_prediction_id": str(worst.id),
        }
    finally:
        session.close()


def get_overall_leaderboard() -> List[Dict]:
    """Return accuracy stats for all domains sorted by avg_accuracy descending."""
    session = get_sync_session()
    try:
        # Get all distinct domains
        domains = (
            session.query(Simulation.domain)
            .distinct()
            .all()
        )
        domain_list = [d[0] for d in domains if d[0]]
    finally:
        session.close()

    results = []
    for domain in domain_list:
        stats = get_domain_accuracy(domain)
        results.append(stats)

    results.sort(key=lambda x: x.get("avg_accuracy", 0.0), reverse=True)
    return results
