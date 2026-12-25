"""
BuddhiVivek Simulation Tasks - Works with or without Redis/Celery.

This module handles the full simulation pipeline with automatic fallback:
1. If Redis is available: Uses Celery for background processing
2. If Redis is unavailable: Runs simulation synchronously (fallback mode)
"""

import json
import logging
import asyncio
from typing import Optional, List
from app.config import settings

logger = logging.getLogger("buddhi.tasks")

# In-memory simulation store (fallback when Redis unavailable)
_simulation_store = {}


def _check_redis_connection() -> bool:
    """Check if Redis is available."""
    try:
        import redis as _redis
        redis_client = _redis.from_url(settings.REDIS_URL, decode_responses=True, socket_timeout=2)
        redis_client.ping()
        return True
    except Exception:
        return False


async def _run_simulation_pipeline(
    simulation_id: str,
    document: str,
    domain: str,
    agent_count: int,
    rounds: int,
    profession_list: Optional[List[str]] = None,
    router_analysis: Optional[dict] = None,
):
    """
    Async simulation pipeline - core implementation.
    """
    from app.api.routes.simulate import _simulations

    logger.info(f"[{simulation_id}] Starting simulation in LOCAL mode: {domain}, {agent_count} agents, {rounds} rounds")

    try:
        # Update status to running
        _simulations[simulation_id] = {
            "simulation_id": simulation_id,
            "status": "running",
            "domain": domain,
            "agent_count": agent_count,
            "rounds": rounds,
            "total_rounds": rounds,
            "document": document,
            "router_analysis": router_analysis or {},
            "rounds_completed": 0,
        }

        # Step 1: Extract entities from document
        from app.graph.extractor import extract_entities
        logger.info(f"[{simulation_id}] Extracting entities...")
        extracted = await extract_entities(document)
        logger.info(f"[{simulation_id}] Found {extracted['entity_count']} entities")

        # Step 2: Build knowledge graph
        from app.graph.builder import build_graph, graph_summary
        graph = build_graph(extracted)
        g_summary = graph_summary(graph)
        logger.info(f"[{simulation_id}] Graph built: {g_summary['node_count']} nodes")

        # Step 3: Generate agents
        from app.agents.generator import generate_agents
        from app.agents.diversity import enforce_diversity

        logger.info(f"[{simulation_id}] Generating {agent_count} agents...")
        agents = await generate_agents(document[:200], agent_count, domain, profession_list)
        agents_list, diversity_report = await enforce_diversity(agents)
        logger.info(f"[{simulation_id}] Generated {len(agents_list)} agents")

        # Step 4: Inject domain context
        agents_dicts = [a.model_dump() for a in agents_list]
        for a in agents_dicts:
            a["id"] = str(a["id"])

        # Apply domain-specific injections
        domain_injections = {
            "finance": ("app.simulation.domain.finance", "inject_finance_context"),
            "sports": ("app.simulation.domain.sports", "inject_sports_context"),
            "medical": ("app.simulation.domain.medical", "inject_medical_context"),
            "education": ("app.simulation.domain.education", "inject_education_context"),
            "legal": ("app.simulation.domain.legal", "inject_legal_context"),
            "media": ("app.simulation.domain.media", "inject_media_context"),
            "science": ("app.simulation.domain.science", "inject_science_context"),
        }

        if domain in domain_injections:
            module_name, func_name = domain_injections[domain]
            module = __import__(module_name, fromlist=[func_name])
            inject_func = getattr(module, func_name)
            agents_dicts = inject_func(agents_dicts, document[:200])
            logger.info(f"[{simulation_id}] Applied {domain} domain context")
            
        # Store agents early for UI streaming
        _simulations[simulation_id]["agents"] = agents_dicts

        # Step 5: Run simulation arena
        from app.simulation.arena import SimulationArena

        arena = SimulationArena(
            simulation_id=simulation_id,
            agents=agents_dicts,
            topic=document[:200],
            domain=domain,
            rounds=rounds,
            graph_summary=g_summary,
            router_analysis=router_analysis or {},
        )

        logger.info(f"[{simulation_id}] Running simulation arena...")
        sim_result = await arena.run()
        logger.info(f"[{simulation_id}] Simulation complete: {sim_result['rounds_completed']} rounds")

        # Step 6: Generate report
        from app.output.report import generate_report
        report = await generate_report(simulation_id, sim_result, agents_dicts, domain)
        logger.info(f"[{simulation_id}] Report generated (confidence: {report.get('confidence', 'N/A')})")

        # Update status to complete
        _simulations[simulation_id]["status"] = "complete"
        _simulations[simulation_id]["rounds_completed"] = sim_result["rounds_completed"]
        _simulations[simulation_id]["report"] = report
        _simulations[simulation_id]["agents"] = agents_dicts

        logger.info(f"[{simulation_id}] ✅ Pipeline complete!")
        return {"simulation_id": simulation_id, "status": "complete"}

    except Exception as e:
        logger.error(f"[{simulation_id}] Pipeline failed: {e}", exc_info=True)
        if simulation_id in _simulations:
            _simulations[simulation_id]["status"] = "failed"
            _simulations[simulation_id]["error_message"] = str(e)
        raise


def run_simulation_sync(
    simulation_id: str,
    document: str,
    domain: str,
    agent_count: int,
    rounds: int,
    profession_list: Optional[List[str]] = None,
    router_analysis: Optional[dict] = None,
) -> dict:
    """
    Run simulation synchronously (fallback mode - no Redis/Celery needed).

    This is the main entry point when Redis is not available.
    Runs the entire simulation pipeline in the current process.
    """
    # Check if we're already in an event loop
    try:
        loop = asyncio.get_running_loop()
        # We're in a loop - need to run differently
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(
                lambda: asyncio.run(_run_simulation_pipeline(
                    simulation_id, document, domain, agent_count, rounds, profession_list, router_analysis
                ))
            )
            return future.result()
    except RuntimeError:
        # No running loop - safe to use asyncio.run
        return asyncio.run(_run_simulation_pipeline(
            simulation_id, document, domain, agent_count, rounds, profession_list, router_analysis
        ))


# =============================================================================
# Celery Integration (Optional - only used when Redis is available)
# =============================================================================

celery_app = None

try:
    from celery import Celery
    from celery.schedules import crontab

    if _check_redis_connection():
        # Initialize Celery app with Redis broker
        celery_app = Celery(
            "buddhivivek",
            broker=settings.REDIS_URL,
            backend=settings.REDIS_URL,
        )

        celery_app.conf.update(
            task_serializer="json",
            accept_content=["json"],
            result_serializer="json",
            timezone="UTC",
            enable_utc=True,
            task_track_started=True,
            task_time_limit=3600,
            task_soft_time_limit=3300,
        )

        # Import feedback tasks to register them
        from app.intelligence.feedback import (  # noqa: E402
            flag_unresolved_predictions,
            auto_research_outcome,
        )

        celery_app.conf.beat_schedule = {
            "flag-unresolved-predictions-daily": {
                "task": "intelligence.flag_unresolved_predictions",
                "schedule": crontab(hour=0, minute=0),
            },
        }

        @celery_app.task(name="tasks.run_simulation", bind=True, max_retries=1)
        def run_simulation_celery(
            self,
            simulation_id: str,
            document: str,
            domain: str,
            agent_count: int,
            rounds: int,
            profession_list: Optional[List[str]] = None,
        ):
            """Celery task for simulation (only used when Redis is available)."""
            from app.api.routes.simulate import _simulations
            import redis as _redis

            redis_client = _redis.from_url(settings.REDIS_URL, decode_responses=True)

            try:
                if simulation_id in _simulations:
                    _simulations[simulation_id]["status"] = "running"

                logger.info(f"[{simulation_id}] Starting simulation via Celery: {domain}")

                # Run the same pipeline as sync mode
                result = run_simulation_sync(
                    simulation_id, document, domain, agent_count, rounds, profession_list,
                    router_analysis=_simulations.get(simulation_id, {}).get("router_analysis", {})
                )

                # Save to Redis
                try:
                    redis_client.set(
                        f"sim:{simulation_id}:report",
                        json.dumps(_simulations[simulation_id].get("report", {}), default=str),
                        ex=86400,
                    )
                except Exception as e:
                    logger.warning(f"[{simulation_id}] Could not save to Redis: {e}")

                return result

            except Exception as e:
                logger.error(f"[{simulation_id}] Celery task failed: {e}")
                if simulation_id in _simulations:
                    _simulations[simulation_id]["status"] = "failed"
                    _simulations[simulation_id]["error_message"] = str(e)
                raise

        logger.info("Celery initialized with Redis backend")
    else:
        logger.info("Redis not available - Celery disabled, using sync mode")

except ImportError:
    logger.info("Celery not installed - using sync mode")


# =============================================================================
# Main Entry Point
# =============================================================================

def run_simulation(
    simulation_id: str,
    document: str,
    domain: str,
    agent_count: int,
    rounds: int,
    profession_list: Optional[List[str]] = None,
    router_analysis: Optional[dict] = None,
    use_celery: bool = True,
):
    """
    Main entry point - automatically chooses Celery or sync mode.

    Args:
        simulation_id: Unique simulation identifier
        document: Input document/text to simulate
        domain: Domain category (sports, finance, etc.)
        agent_count: Number of agents to generate
        rounds: Number of simulation rounds
        profession_list: Optional list of professions for agents
        router_analysis: Optional analysis from router
        use_celery: Whether to try Celery (falls back to sync if unavailable)

    Returns:
        dict with simulation_id and status
    """
    # Check if Celery is available and Redis is connected
    if use_celery and celery_app is not None:
        try:
            # Dispatch Celery task
            result = run_simulation_celery.apply_async(
                args=[simulation_id, document, domain, agent_count, rounds, profession_list],
            )
            logger.info(f"[{simulation_id}] Dispatched to Celery: {result.id}")
            return {"simulation_id": simulation_id, "status": "pending", "task_id": result.id}
        except Exception as e:
            logger.warning(f"[{simulation_id}] Celery dispatch failed, falling back to sync: {e}")

    # Fallback: instead of running it synchronously here (which blocks the API request)
    # return a simple dict indicating it needs to be run in the background thread.
    return {"simulation_id": simulation_id, "status": "pending_sync"}
