# Architecture: BuddhiVivek: Crowd Simulation

## Overview

It is hard to guess how a news story will spread. A simulated crowd with different backgrounds can show possible reactions before they happen. Creates varied AI personas and simulates how opinions move through a crowd.

## Diagram

```mermaid
flowchart LR
  n0["Event<br/><small>News or question</small>"]
  n1["Router<br/><small>Picks a topic area</small>"]
  n2["Persona generator<br/><small>Varied agents</small>"]
  n3["Simulation arena<br/><small>Rounds of debate</small>"]
  n4["Report<br/><small>Prediction and reasons</small>"]
  n0 --> n1
  n1 --> n2
  n2 --> n3
  n3 --> n4
```

## Components

| Component | Location | Responsibility |
|---|---|---|
| API | `app/main.py` | FastAPI app |
| Agents | `app/agents/` | Personas, memory, diversity |
| Simulation | `app/simulation/` | Arena and topic areas |
| Custom model | `buddhi_transformer/model.py` | Transformer code |
| Dashboard | `dashboard/` | React client |
| Tests | `tests/` | Pytest suite |

## Data flow

1. Send an event to the API
2. Classify the topic
3. Generate a diverse group of personas
4. Run interaction rounds with a language model
5. Write the prediction report

## Key design decisions

- Diversity is checked in code, not assumed
- Runs without Redis by falling back to direct calls

## Limitations and current status

**Status:** Partial - all 59 tests pass; full simulation needs a key

- A full simulation needs a Groq or NVIDIA key, so it was not run
- The transformer is untrained
- The tests use fixed answers instead of a language model
- The default NVIDIA model has been retired by its provider: set NVIDIA_MODEL to a current one
- When a model call fails, the agent is recorded as 'ignore', so a technical problem looks like a crowd that does not care
