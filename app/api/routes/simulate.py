import uuid
import logging
from typing import Optional, Literal
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field, field_validator
from starlette.requests import Request
from app.output.formatter import success_response, error_response, format_simulation_status
from app.router import analyze_input, get_quick_category

logger = logging.getLogger("buddhi.api")

router = APIRouter()


# Request / Response Schemas

class SimulateRequest(BaseModel):
    document: str = Field(..., min_length=50)
    domain: str = "general"
    agent_count: int = Field(100, ge=10, le=1000)
    rounds: int = Field(50, ge=10, le=200)
    human_name: Optional[str] = None

    @field_validator("document")
    @classmethod
    def document_must_be_substantial(cls, v):
        if len(v.strip()) < 50:
            raise ValueError("Document must be at least 50 characters")
        return v.strip()


class RouterAnalyzeRequest(BaseModel):
    document: str = Field(..., min_length=50)


# In-memory simulation store (works without Redis)
_simulations = {}


# Routes

@router.post("/router/analyze")
async def quick_analyze(body: RouterAnalyzeRequest):
    """Perform a quick Groq analysis of the input document."""
    try:
        analysis = await analyze_input(body.document)
        return success_response(analysis)
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        return success_response({
            "simulation_title": "General Simulation",
            "detected_category": "general",
            "recommended_agent_count": 100,
            "primary_domains": ["general", "social"],
            "profession_mix": {"general": 80, "social": 20},
            "key_stakeholders": ["Common Citizen"],
            "simulation_rationale": "Analysis fallback.",
            "expected_controversy": "medium",
        })


@router.post("/")
async def create_simulation(body: SimulateRequest, request: Request, background_tasks: BackgroundTasks):
    """
    Start a new simulation.

    Works in two modes:
    1. With Redis/Celery: Background processing
    2. Without Redis: Synchronous execution (fallback)
    """
    simulation_id = str(uuid.uuid4())

    try:
        # Step 1: Quick category detection
        category = await get_quick_category(body.document)

        # Step 2: Full analysis with Groq
        analysis = await analyze_input(body.document)

        # Override user inputs with intelligent recommendations
        agent_count = analysis.get("recommended_agent_count", body.agent_count)
        domain = analysis.get("detected_category", body.domain)
        profession_list = analysis.get("selected_professions", [])

        # Store simulation record
        sim_record = {
            "simulation_id": simulation_id,
            "status": "pending",
            "domain": domain,
            "agent_count": agent_count,
            "rounds": body.rounds,
            "total_rounds": body.rounds,
            "document": body.document,
            "created_at": "",
            "estimated_completion": "",
            "rounds_completed": 0,
            "router_analysis": analysis,
            "simulation_title": analysis.get("simulation_title", "Untitled Simulation"),
        }
        _simulations[simulation_id] = sim_record

        # Step 3: Run simulation (auto-detects Redis/Celery availability)
        from app.tasks import run_simulation

        try:
            result = run_simulation(
                simulation_id=simulation_id,
                document=body.document,
                domain=domain,
                agent_count=agent_count,
                rounds=body.rounds,
                profession_list=profession_list,
                router_analysis=analysis,
                use_celery=True,  # Will fall back to sync if Celery unavailable
            )

            # If result has task_id, it's queued; otherwise we need to use background tasks for sync mode
            if isinstance(result, dict) and result.get("task_id"):
                # Celery mode - pending
                estimated_minutes = round(body.rounds * agent_count / 1000, 1)
                return success_response({
                    "simulation_id": simulation_id,
                    "status": "pending",
                    "estimated_minutes": estimated_minutes,
                    "category": category,
                    "simulation_title": analysis.get("simulation_title"),
                    "agent_count": agent_count,
                    "profession_mix": analysis.get("profession_mix"),
                    "rationale": analysis.get("simulation_rationale"),
                })
            else:
                # Sync mode implies it was returned immediately from run_simulation.
                # However, run_simulation_sync blocks the thread.
                # The ideal fix is that we never use run_simulation_sync in a blocking way for the web server.
                # So we push it to background_tasks here if it's not pending.
                from app.tasks import _run_simulation_pipeline
                background_tasks.add_task(
                    _run_simulation_pipeline,
                    simulation_id=simulation_id,
                    document=body.document,
                    domain=domain,
                    agent_count=agent_count,
                    rounds=body.rounds,
                    profession_list=profession_list,
                    router_analysis=analysis,
                )
                
                return success_response({
                    "simulation_id": simulation_id,
                    "status": "pending",
                    "category": category,
                    "simulation_title": analysis.get("simulation_title"),
                    "agent_count": agent_count,
                    "profession_mix": analysis.get("profession_mix"),
                    "rationale": analysis.get("simulation_rationale"),
                })

        except Exception as e:
            logger.error(f"Simulation dispatch failed: {e}", exc_info=True)
            # Try synchronous fallback using FastAPI BackgroundTasks
            try:
                from app.tasks import _run_simulation_pipeline
                background_tasks.add_task(
                    _run_simulation_pipeline,
                    simulation_id=simulation_id,
                    document=body.document,
                    domain=domain,
                    agent_count=agent_count,
                    rounds=body.rounds,
                    profession_list=profession_list,
                    router_analysis=analysis,
                )
                return success_response({
                    "simulation_id": simulation_id,
                    "status": "pending",
                    "estimated_minutes": round(body.rounds * agent_count / 1000, 1),
                    "category": category,
                    "simulation_title": analysis.get("simulation_title"),
                    "agent_count": agent_count,
                    "profession_mix": analysis.get("profession_mix"),
                    "rationale": analysis.get("simulation_rationale"),
                })
            except Exception as fallback_error:
                logger.error(f"Fallback simulation also failed: {fallback_error}", exc_info=True)
                _simulations[simulation_id]["status"] = "failed"
                _simulations[simulation_id]["error_message"] = str(fallback_error)
                raise HTTPException(status_code=500, detail=f"Simulation failed: {str(fallback_error)}")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to create simulation: {e}", exc_info=True)
        _simulations[simulation_id] = {
            "simulation_id": simulation_id,
            "status": "failed",
            "error_message": str(e),
        }
        raise HTTPException(status_code=500, detail=f"Failed to launch simulation: {str(e)}")


@router.get("/{simulation_id}")
async def get_simulation(simulation_id: str, request: Request):
    """Get a simulation's status and results."""
    sim = _simulations.get(simulation_id)
    if sim is None:
        raise HTTPException(status_code=404, detail="Simulation not found")

    status = sim.get("status", "unknown")
    if status == "failed":
        return error_response(
            sim.get("error_message", "Simulation failed"), code=500
        )

    include_report = status == "complete"
    return success_response(
        format_simulation_status(sim, include_report=include_report)
    )


@router.get("/")
async def list_simulations(
    request: Request,
    domain: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 20,
    offset: int = 0,
):
    """List all simulations with optional filters."""
    sims = list(_simulations.values())

    if domain:
        sims = [s for s in sims if s.get("domain") == domain]
    if status:
        sims = [s for s in sims if s.get("status") == status]

    total = len(sims)
    paginated = sims[offset:offset + limit]
    formatted = [format_simulation_status(s) for s in paginated]

    return success_response({
        "simulations": formatted,
        "total": total,
        "limit": limit,
        "offset": offset,
    })
