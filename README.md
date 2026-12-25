# BuddhiVivek: Crowd Simulation

Creates varied AI personas and simulates how opinions move through a crowd.

<!-- demo:start -->
[![Watch the demo of BuddhiVivek: Crowd Simulation](./demo-thumbnail.jpg)](https://drive.google.com/file/d/1UcyZGqquXIR9u7oTMOnFKdNUHru5Eb_z/view)

**[Watch the video on Google Drive](https://drive.google.com/file/d/1UcyZGqquXIR9u7oTMOnFKdNUHru5Eb_z/view)** (3:14, AI voice) · [Architecture](./ARCHITECTURE.md) · [Narration script](./DEMO_SCRIPT.md)

**Status:** Partial - all 59 tests pass; full simulation needs a key
<!-- demo:end -->

## The problem

It is hard to guess how a news story will spread. A simulated crowd with different backgrounds can show possible reactions before they happen.

## What it does

- Persona generator with diversity checks
- Rounds of agent interaction
- Seven topic areas from finance to sports
- Custom transformer with persona embeddings
- React dashboard and API

## How it works

```mermaid
flowchart LR
    n00["Event<br/>News or question"]
    n10["Router<br/>Picks a topic area"]
    n20["Persona generator<br/>Varied agents"]
    n30["Simulation arena<br/>Rounds of debate"]
    n40["Report<br/>Prediction and reasons"]
    n00 --> n10
    n10 --> n20
    n20 --> n30
    n30 --> n40
```

## Components

| Part | Where | What it does |
|---|---|---|
| API | `app/main.py` | FastAPI app |
| Agents | `app/agents/` | Personas, memory, diversity |
| Simulation | `app/simulation/` | Arena and topic areas |
| Custom model | `buddhi_transformer/model.py` | Transformer code |
| Dashboard | `dashboard/` | React client |
| Tests | `tests/` | Pytest suite |

## Design decisions

- Diversity is checked in code, not assumed
- Runs without Redis by falling back to direct calls

## Run it

```
pip install -r requirements.txt
python -m pytest tests
uvicorn app.main:app --port 8000
```

## Built with

Python, FastAPI, PyTorch, NetworkX, Celery, Redis, React

## Known limits

- A full simulation needs a Groq or NVIDIA key, so it was not run
- The transformer is untrained
- The tests use fixed answers instead of a language model
- The default NVIDIA model has been retired by its provider: set NVIDIA_MODEL to a current one

## Not in this repository

- API keys: copy `.env.example` to `.env`
