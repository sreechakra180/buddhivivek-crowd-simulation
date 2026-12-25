from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from starlette.requests import Request
from app.output.formatter import success_response, error_response, format_benchmark
from app.intelligence.benchmark import (
    score_prediction,
    get_domain_accuracy,
    get_overall_leaderboard,
)

router = APIRouter()


class ScoreRequest(BaseModel):
    actual_outcome: str


@router.get("/")
async def get_leaderboard(request: Request):
    """Get accuracy stats for all domains sorted by avg_accuracy."""
    try:
        leaderboard = get_overall_leaderboard()
        formatted = [format_benchmark(d) for d in leaderboard]

        total_sims = sum(d.get("total_predictions", 0) for d in leaderboard)
        scored = [d for d in leaderboard if d.get("scored_count", 0) > 0]
        overall_avg = (
            round(sum(d["avg_accuracy"] for d in scored) / len(scored), 4)
            if scored else 0.0
        )
        best_domain = scored[0]["domain"] if scored else "N/A"

        return success_response({
            "leaderboard": formatted,
            "total_simulations": total_sims,
            "overall_accuracy": overall_avg,
            "best_performing_domain": best_domain,
        })
    except Exception as e:
        return error_response(str(e), code=500)


@router.get("/{domain}")
async def get_domain_stats(domain: str, request: Request):
    """Get accuracy stats for a specific domain."""
    try:
        stats = get_domain_accuracy(domain)
        return success_response(format_benchmark(stats))
    except Exception as e:
        return error_response(str(e), code=500)


@router.post("/{simulation_id}/score")
async def score_sim_prediction(
    simulation_id: str, body: ScoreRequest, request: Request
):
    """Score a prediction against actual outcome."""
    try:
        result = await score_prediction(simulation_id, body.actual_outcome)
        return success_response({
            "simulation_id": result["simulation_id"],
            "accuracy_score": result["accuracy_score"],
            "reasoning": result["reasoning"],
        })
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        return error_response(str(e), code=500)
