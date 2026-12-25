import json
import logging
from datetime import datetime
from celery import Celery
import asyncio
from app.config import settings
from app.llm import call_llm_json

logger = logging.getLogger(__name__)

# Celery app — initialized here but also re-exported from app.tasks
celery_app = Celery(
    "buddhi",
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
)


@celery_app.task(name="intelligence.flag_unresolved_predictions")
def flag_unresolved_predictions() -> int:
    """Flag all unresolved predictions past their resolve_at date.
    
    Queries Prediction rows where actual_outcome is None and
    resolve_at < now(). Updates status and logs warnings.
    
    Returns:
        Count of flagged predictions.
    """
    from app.db.session import get_sync_session
    from app.db.models import Prediction

    session = get_sync_session()
    try:
        now = datetime.utcnow()
        unresolved = (
            session.query(Prediction)
            .filter(
                Prediction.actual_outcome.is_(None),
                Prediction.resolve_at < now,
            )
            .all()
        )

        flagged_count = 0
        for pred in unresolved:
            logger.warning(
                f"Unresolved prediction: sim={pred.simulation_id}, "
                f"predicted='{pred.predicted_outcome}', "
                f"was due at {pred.resolve_at}"
            )
            flagged_count += 1

        session.commit()
        return flagged_count

    except Exception as e:
        session.rollback()
        logger.error(f"Error flagging unresolved predictions: {e}")
        return 0
    finally:
        session.close()


@celery_app.task(name="intelligence.auto_research_outcome")
def auto_research_outcome(simulation_id: str) -> dict:
    """Use Claude to research whether a prediction came true.
    
    If confidence > 0.8, auto-scores using score_prediction.
    Otherwise flags for manual review.
    
    Returns:
        Dict with research results and action taken.
    """
    from app.db.session import get_sync_session
    from app.db.models import Prediction
    from app.intelligence.benchmark import score_prediction

    session = get_sync_session()
    try:
        import uuid as _uuid
        sim_uuid = _uuid.UUID(simulation_id) if isinstance(simulation_id, str) else simulation_id
        pred = session.query(Prediction).filter(
            Prediction.simulation_id == sim_uuid
        ).first()

        if not pred:
            return {"error": f"No prediction found for simulation {simulation_id}"}

        predicted = pred.predicted_outcome or ""

        # Ask LLM to research the outcome
        prompt = (
            f"Reason about whether this prediction likely came true based on your general knowledge: \"{predicted}\"\n\n"
            f"Return JSON: {{\"found\": true/false, \"likely_outcome\": \"string\", "
            f"\"confidence\": 0.0-1.0, \"sources\": [\"list of source descriptions\"]}}"
            f"\n\n# TODO: integrate NewsAPI for real outcome verification."
        )

        result = asyncio.run(call_llm_json(
            system_prompt="You are a prediction research engine. Analyze if predictions came true based on your knowledge. Return only valid JSON.",
            user_prompt=prompt,
            max_tokens=1024
        ))

        confidence = float(result.get("confidence", 0.0))
        likely_outcome = result.get("likely_outcome", "")

        action_taken = "none"
        if confidence > 0.8 and likely_outcome:
            # Auto-score
            try:
                score_result = score_prediction(simulation_id, likely_outcome)
                action_taken = "auto_scored"
                result["score_result"] = score_result
            except Exception as e:
                logger.error(f"Auto-scoring failed: {e}")
                action_taken = "auto_score_failed"
        else:
            action_taken = "flagged_for_manual_review"
            logger.info(
                f"Prediction for sim {simulation_id} flagged for manual review "
                f"(confidence={confidence:.2f})"
            )

        result["action_taken"] = action_taken
        return result

    except Exception as e:
        logger.error(f"Error researching outcome for sim {simulation_id}: {e}")
        return {"error": str(e)}
    finally:
        session.close()
