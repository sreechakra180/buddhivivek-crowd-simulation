# BuddhiVivek (बुद्धिविवेक) - Quick Start Guide

> **BuddhiVivek** (बुद्धिविवेक) means "Wisdom and Discernment" in Sanskrit.

## What is BuddhiVivek?

BuddhiVivek is an AI-powered social simulation engine that models crowd behavior by generating thousands of diverse AI personas with unique cultural backgrounds, professions, and biases. Drop a news event into this society and watch how narratives form, opinions shift, and influence spreads.

---

## Quick Start (5 minutes)

### Step 1: API Keys Already Configured!

Your `.env` file already has the API keys configured:

- **Groq API** (Primary) - Fast, free tier for agent reasoning
- **NVIDIA API** (Fallback) - Backup provider

No setup needed - just start the server!

### Step 2: Install Dependencies

```bash
cd ""
pip install -r requirements.txt
```

### Step 3: Start Redis and Postgres (Docker)

```bash
docker run -d --name buddhi-redis -p 6379:6379 redis:7-alpine
docker run -d --name buddhi-postgres -e POSTGRES_USER=user -e POSTGRES_PASSWORD=password -e POSTGRES_DB=buddhivivek -p 5432:5432 postgres:15-alpine
```

### Step 4: Start the API Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Step 5: Open the Dashboard

```bash
cd dashboard
npm install
npm run dev
```

Open http://localhost:5173 in your browser.

---

## Test the API

### Start a Simulation

```bash
curl -X POST http://localhost:8000/api/v1/simulate ^
  -H "Content-Type: application/json" ^
  -d "{\"document\": \"India wins the T20 World Cup final against Pakistan in a thrilling last-ball finish. The crowd erupts as Virat Kohli hits the winning runs.\", \"domain\": \"sports\", \"agent_count\": 50, \"rounds\": 10}"
```

### Check Simulation Status

```bash
curl http://localhost:8000/api/v1/simulate/{simulation_id}
```

### Get Demo Scenarios

```bash
curl http://localhost:8000/api/v1/demo
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     BuddhiVivek Architecture                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐   │
│  │   Groq API   │ ──► │  Router/     │ ──► │   Agent      │   │
│  │  (Primary)   │     │  Analyzer    │     │  Generator   │   │
│  └──────────────┘     └──────────────┘     └──────────────┘   │
│         ▲                                        │              │
│         │                                        ▼              │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐   │
│  │  NVIDIA API  │ ◄── │   Fallback   │ ◄── │  Simulation  │   │
│  │  (Fallback)  │     │   Handler    │     │    Arena     │   │
│  └──────────────┘     └──────────────┘     └──────────────┘   │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              Domain Modules (Pluggable)                   │  │
│  │  Finance │ Sports │ Politics │ Education │ Medical │ ... │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## API Key Configuration

Your API keys are already set in `.env`:

```bash
# Groq (Primary - Fast)
GROQ_API_KEY=YOUR_KEY_HERE
GROQ_MODEL=llama-3.3-70b-versatile

# NVIDIA (Fallback)
NVIDIA_API_KEY=nvapi-xxx...
NVIDIA_MODEL=meta/llama-3.3-70b-instruct
```

### How It Works

1. **Auto-Detection**: The system automatically detects which API keys are valid
2. **Primary Route**: All agent reasoning goes through Groq (faster, free tier)
3. **Fallback**: If Groq fails, automatically switches to NVIDIA
4. **No Downtime**: Simulations continue even if one provider is down

---

## Common Issues

### "Failed to launch simulation"

**Cause**: Redis not running or LLM API key invalid

**Fix**:
```bash
# Check Redis
docker ps | grep redis

# Verify Groq API key
curl -X POST https://api.groq.com/openai/v1/chat/completions ^
  -H "Authorization: Bearer YOUR_KEY_HERE" ^
  -H "Content-Type: application/json" ^
  -d "{\"model\":\"llama-3.3-70b-versatile\",\"messages\":[{\"role\":\"user\",\"content\":\"test\"}]}"
```

### "No valid LLM API key found"

**Fix**: Check your `.env` file has valid keys:
```bash
GROQ_API_KEY=gsk_...  # Should start with gsk_
NVIDIA_API_KEY=nvapi_...  # Should start with nvapi_
```

---

## Production Deployment

### Docker Compose (All Services)

```bash
docker-compose up -d
```

### With Custom Transformer (GPU Required)

```bash
docker-compose --profile with-transformer up -d
```

---

## File Structure

```
MIROFISH ADVANCED/
├── app/
│   ├── main.py              # FastAPI entry point
│   ├── config.py            # Settings and API keys
│   ├── llm.py               # Groq/NVIDIA client (auto-routing)
│   ├── router.py            # Intelligent document analysis
│   ├── tasks.py             # Celery simulation pipeline
│   ├── agents/
│   │   ├── generator.py     # Agent persona creation
│   │   ├── behavior.py      # Agent decision making
│   │   └── diversity.py     # Opinion diversity enforcement
│   ├── simulation/
│   │   ├── arena.py         # Main simulation loop
│   │   └── domain/          # Domain-specific modules
│   ├── graph/
│   │   ├── extractor.py     # Entity extraction
│   │   └── builder.py       # Knowledge graph builder
│   └── intelligence/
│       ├── explainer.py     # Influence chain tracking
│       └── benchmark.py     # Prediction accuracy
│
├── buddhi_transformer/       # Custom 2B transformer (optional)
│   ├── model.py
│   ├── config.py
│   └── tokenizer.py
│
├── dashboard/                # React frontend
├── .env                      # API keys (already configured!)
└── requirements.txt          # Dependencies
```

---

## Next Steps

1. **Run a Simulation**: Use the dashboard or API to start your first simulation
2. **Customize Domains**: Add domain-specific logic in `app/simulation/domain/`
3. **Train Custom Model**: Follow `BUDDHI_BLUEPRINT.md` for transformer training
4. **Deploy to Production**: Use Docker Compose for production deployment

---

## Support

- API Docs: http://localhost:8000/docs
- Dashboard: http://localhost:5173
- Blueprint: See `BUDDHI_BLUEPRINT.md` for architecture details
