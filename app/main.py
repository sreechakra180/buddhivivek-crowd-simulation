import logging
import traceback
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from starlette.status import HTTP_500_INTERNAL_SERVER_ERROR
from app.config import settings
from app.api.middleware import setup_middleware
from app.api.routes import simulate, agents, benchmark, inject

logger = logging.getLogger("buddhi")
logging.basicConfig(level=getattr(logging, settings.LOG_LEVEL, logging.INFO))

# Verify at least one LLM API key is available
def verify_llm_config():
    """Check that at least one LLM provider is configured."""
    has_groq = bool(settings.GROQ_API_KEY and settings.GROQ_API_KEY.startswith("gsk_"))
    has_nvidia = bool(settings.NVIDIA_API_KEY and settings.NVIDIA_API_KEY.startswith("nvapi-"))

    if not has_groq and not has_nvidia:
        logger.warning("No valid LLM API key found. Set GROQ_API_KEY or NVIDIA_API_KEY.")
        return False

    if has_groq:
        logger.info("Groq API configured ✓")
    if has_nvidia:
        logger.info("NVIDIA API configured ✓")

    return True

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown events."""
    # Verify LLM config
    verify_llm_config()

    # Test Redis via lazy client
    try:
        from app.db.redis_client import get_redis_client
        r = get_redis_client()
        r.ping()
        app.state.redis_ok = True
        logger.info("Redis connected ✓")
    except Exception as e:
        app.state.redis_ok = False
        logger.warning(f"Redis not available: {e}")

    # Test DB connection
    app.state.db_ok = False
    try:
        from app.db.session import _get_sync_engine
        engine = _get_sync_engine()
        with engine.connect() as conn:
            pass
        app.state.db_ok = True
        logger.info("PostgreSQL connected ✓")
    except Exception as e:
        logger.warning(f"PostgreSQL not available: {e}")

    logger.info("BuddhiVivek ready 🚀")
    yield

    # Shutdown
    logger.info("BuddhiVivek shutting down")

# Global exception handler
def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    tb = traceback.format_exc()
    # Map 'error' to 'detail' so frontend catch blocks (err.response.data.detail) work correctly
    return JSONResponse(
        status_code=HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False, 
            "detail": str(exc), 
            "error": str(exc), 
            "traceback": tb
        },
    )

app = FastAPI(
    title="BuddhiVivek API",
    description=(
        "BuddhiVivek (बुद्धिविवेक) - 'Wisdom and Discernment' - is an AI-powered social simulation engine. "
        "It generates thousands of diverse AI personas with unique cultural backgrounds, professions, and biases to act as a digital society. "
        "By dropping a news event or starting condition into this society, researchers can track how narratives form, opinions shift, and influence spreads."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
    openapi_tags=[
        {"name": "Simulation", "description": "Manage active simulations and core prediction loops"},
        {"name": "Agents", "description": "Inspect individual agents and their memory logs"},
        {"name": "Benchmark", "description": "Score predictions and view accuracy leaderboard"},
        {"name": "Injection", "description": "Insert human interactions into running simulations"},
    ]
)

# Register global exception handler
app.add_exception_handler(Exception, global_exception_handler)

# Mount middleware via setup helper (handles CORS, logging, auth)
setup_middleware(app)

# Mount routers
app.include_router(
    simulate.router,
    prefix="/api/v1/simulate",
    tags=["Simulations"],
)
app.include_router(
    agents.router,
    prefix="/api/v1/agents",
    tags=["Agents"],
)
app.include_router(
    benchmark.router,
    prefix="/api/v1/benchmark",
    tags=["Benchmarks"],
)
app.include_router(
    inject.router,
    prefix="/api/v1/inject",
    tags=["Human-in-the-Loop"],
)

# Root endpoints
@app.get("/", tags=["System"])
async def root():
    """API info and link to docs."""
    return {
        "name": "BuddhiVivek API",
        "version": "1.0.0",
        "description": "AI-powered social simulation engine (बुद्धिविवेक - Wisdom and Discernment)",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "simulate": "/api/v1/simulate",
            "agents": "/api/v1/agents/{simulation_id}",
            "benchmark": "/api/v1/benchmark",
            "inject": "/api/v1/inject",
        },
    }

@app.get("/health", tags=["System"])
async def health_check(request: Request):
    """Health check — reports DB and Redis connectivity."""
    redis_ok = getattr(request.app.state, "redis_ok", False)
    db_ok = getattr(request.app.state, "db_ok", False)
    return {
        "status": "ok",
        "db": db_ok,
        "redis": redis_ok,
        "version": "1.0.0",
    }

@app.get("/api/v1/demo", tags=["Demo"])
async def demo_scenarios():
    """Return pre-made cinematic demo scenarios for one-click testing."""
    return {
        "success": True,
        "scenarios": [
            {
                "title": "The CRISPR Ethics Debate",
                "domain": "science",
                "document": "A new breakthrough in CRISPR technology allows for hereditary germline editing. Scientists are divided on the existential risks versus the medical benefits for rare diseases.",
                "agent_count": 150,
                "rounds": 50
            },
            {
                "title": "Digital Currency Collapse",
                "domain": "finance",
                "document": "The world's largest stablecoin has lost its peg, causing a 40% market crash in 4 hours. Institutional investors are fleeing while retail traders are panic-selling.",
                "agent_count": 200,
                "rounds": 60
            },
            {
                "title": "AI in the Classroom",
                "domain": "education",
                "document": "A major university has replaced all teaching assistants with LLM-based tutors. Students report high satisfaction, but faculty unions are striking over job security and academic integrity.",
                "agent_count": 100,
                "rounds": 40
            },
            {
                "title": "Cybersecurity Bill 2026",
                "domain": "legal",
                "document": "The proposed Cyber-Sovereignty Act would allow the government to shut down specific social platforms during 'social unrest'. Privacy advocates are labeling it the 'Death of Web 3'.",
                "agent_count": 180,
                "rounds": 70
            },
            {
                "title": "The Martian Colony Vote",
                "domain": "politics",
                "document": "First-generation Martian colonists are voting on whether to declare independence from Earth-based corporate oversight. Tensions are rising over oxygen quotas and mineral rights.",
                "agent_count": 300,
                "rounds": 100
            }
        ]
    }
