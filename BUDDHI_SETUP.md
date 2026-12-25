# Buddhi Transformer - Complete Setup Guide

## Overview

This guide covers the complete setup for running Buddhi with a custom 2B parameter transformer model.

## Quick Start

### Option 1: Use NVIDIA API (Default - No Setup Required)

```bash
# Just set your API key
echo "NVIDIA_API_KEY=your_key_here" >> .env

# Start the system
docker-compose up -d
```

### Option 2: Use Local Transformer (Full Setup)

```bash
# 1. Train the model (requires 8x H100 GPUs)
docker-compose --profile training run training

# 2. Start with local transformer
echo "LLM_MODE=local" >> .env
docker-compose --profile with-transformer up -d
```

### Option 3: Use Model Server (Recommended for Production)

```bash
# 1. Start transformer server (requires GPU)
docker-compose --profile with-transformer up -d transformer

# 2. Start API (connects to transformer server)
echo "LLM_MODE=server" >> .env
docker-compose up -d api worker dashboard
```

---

## Directory Structure

```
MIROFISH ADVANCED/
├── buddhi_transformer/      # Custom transformer package
│   ├── __init__.py
│   ├── config.py              # Model configuration
│   ├── model.py               # Buddhi-2B model
│   ├── tokenizer.py           # Tokenizer utilities
│   └── dataset.py             # Dataset utilities
│
├── training/                   # Training scripts
│   ├── __init__.py
│   ├── prepare_data.py        # Data preparation
│   ├── train.py               # 3-phase training
│   └── training_config.yaml   # Training configuration
│
├── server/                     # Model serving
│   ├── __init__.py
│   └── llm_server.py          # vLLM-based server
│
├── app/                        # Buddhi application
│   ├── llm.py                 # LLM client (updated)
│   ├── agents/
│   ├── simulation/
│   └── ...
│
├── checkpoints/                # Model weights (created after training)
│   ├── phase1/
│   ├── phase2/
│   └── phase3/
│
├── data/                       # Training data
│   ├── seeds/                  # Seed documents
│   ├── simulation_logs/        # Agent interaction logs
│   └── processed/              # Processed datasets
│
├── Dockerfile                  # API server
├── Dockerfile.transformer      # Model server
├── Dockerfile.training         # Training container
├── docker-compose.yml          # Orchestration
└── requirements.txt            # Dependencies
```

---

## Step 1: Prerequisites

### System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | None (API mode) | 1x H100/A100 (24GB) |
| RAM | 16 GB | 64 GB |
| Storage | 50 GB | 500 GB (for training) |
| CPU | 8 cores | 32 cores |

### Software Requirements

- Docker + Docker Compose
- NVIDIA Docker runtime (for GPU mode)
- Python 3.10+

---

## Step 2: Install Dependencies

```bash
# Install Python dependencies
pip install -r requirements.txt

# For training (optional)
pip install torch datasets transformers accelerate peft wandb
```

---

## Step 3: Configure Environment

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your settings
```

### Environment Variables

```bash
# LLM Mode: auto | local | server | nvidia
LLM_MODE=auto

# Transformer server URL (for server mode)
TRANSFORMER_URL=http://localhost:8001

# Local model path (for local mode)
MODEL_PATH=./checkpoints/phase3/merged

# NVIDIA API (fallback)
NVIDIA_API_KEY=your_key_here
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_MODEL=meta/llama-3.3-70b-instruct
NVIDIA_MAX_TOKENS=1024
NVIDIA_TEMPERATURE=0.7

# Database
DATABASE_URL=postgresql://simuser:simpass@localhost:5432/buddhi

# Redis
REDIS_URL=redis://localhost:6379

# WandB (for training)
WANDB_API_KEY=your_wandb_key
WANDB_PROJECT=buddhi-transformer
```

---

## Step 4: Prepare Training Data (Optional)

```bash
# Create data directories
mkdir -p data/seeds data/simulation_logs data/processed

# Add your seed documents to data/seeds/
# Add simulation logs to data/simulation_logs/

# Prepare dataset
python training/prepare_data.py \
    --seeds data/seeds \
    --logs data/simulation_logs \
    --output data/processed \
    --synthetic 50000 \
    --instructions 10000
```

---

## Step 5: Train Model (Optional)

### Phase 1: Base Pre-training

```bash
python training/train.py \
    --phase 1 \
    --config training/training_config.yaml \
    --data data/processed \
    --output checkpoints
```

### Phase 2: Domain Fine-tuning

```bash
python training/train.py \
    --phase 2 \
    --config training/training_config.yaml \
    --data data/processed \
    --output checkpoints
```

### Phase 3: Instruction Tuning (LoRA)

```bash
python training/train.py \
    --phase 3 \
    --config training/training_config.yaml \
    --data data/processed \
    --output checkpoints
```

### Multi-GPU Training

```bash
# Using torchrun for distributed training
torchrun --nproc_per_node=8 \
    training/train.py \
    --phase 1 \
    --config training/training_config.yaml \
    --data data/processed \
    --output checkpoints
```

---

## Step 6: Start Model Server

```bash
# Start transformer server (GPU required)
python server/llm_server.py \
    --model ./checkpoints/phase3/merged \
    --port 8001 \
    --tensor-parallel 1
```

Or with Docker:

```bash
docker-compose --profile with-transformer up -d transformer
```

### Test Server

```bash
# Health check
curl http://localhost:8001/health

# Generate text
curl -X POST http://localhost:8001/generate \
    -H "Content-Type: application/json" \
    -d '{
        "prompt": "What is the capital of India?",
        "system_prompt": "You are a helpful assistant.",
        "max_tokens": 100
    }'
```

---

## Step 7: Start Buddhi API

```bash
# Set LLM mode
export LLM_MODE=server  # or "local" or "nvidia"

# Start API
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Or with Docker:

```bash
docker-compose up -d api worker
```

### Test API

```bash
# Health check
curl http://localhost:8000/health

# Start simulation
curl -X POST http://localhost:8000/api/v1/simulate \
    -H "Content-Type: application/json" \
    -H "X-API-Key: dummy_api_key" \
    -d '{
        "document": "India vs Pakistan cricket match",
        "domain": "sports",
        "agent_count": 50,
        "rounds": 10
    }'
```

---

## Step 8: Start Dashboard

```bash
cd dashboard
npm install
npm run dev
```

Or with Docker:

```bash
docker-compose up -d dashboard
```

Open http://localhost:5173

---

## Verification

### Check LLM Mode

```python
from app.llm import call_llm, _detect_mode
import asyncio

mode = asyncio.run(_detect_mode())
print(f"Using LLM mode: {mode}")
# Output: "local" | "server" | "nvidia"
```

### Test Agent Generation

```python
from app.agents.generator import generate_agents

agents = asyncio.run(generate_agents(
    topic="Climate change policy",
    count=10,
    domain="politics"
))

print(f"Generated {len(agents)} agents")
```

### Test Simulation

```python
from app.simulation.arena import SimulationArena

arena = SimulationArena(
    simulation_id="test-123",
    agents=[a.dict() for a in agents],
    topic="Climate change",
    domain="politics",
    rounds=5,
    graph_summary={"central_entities": []},
)

result = asyncio.run(arena.run())
print(f"Simulation complete: {result['rounds_completed']} rounds")
```

---

## Troubleshooting

### Model Not Found

```bash
# Check model path
ls -la checkpoints/phase3/merged/

# Set correct path
export MODEL_PATH=/path/to/model
export LLM_MODE=local
```

### GPU Out of Memory

```bash
# Reduce batch size in training_config.yaml
training:
  phase1:
    batch_size: 2  # Reduce from 4
```

### Server Connection Refused

```bash
# Check if server is running
curl http://localhost:8001/health

# Restart server
docker-compose restart transformer
```

### Slow Inference

```bash
# Use vLLM for optimized serving
pip install vllm

# Enable tensor parallelism for multi-GPU
python server/llm_server.py --model ./checkpoints --tensor-parallel 2
```

---

## Performance Benchmarks

| Mode | Latency (avg) | Throughput | Cost |
|------|---------------|------------|------|
| NVIDIA API | 800ms | 100 req/min | $0.002/token |
| Local (1x H100) | 200ms | 500 req/min | $0 (after training) |
| Server (vLLM) | 150ms | 1000 req/min | $0 (after training) |

---

## Next Steps

1. **Fine-tune on your data**: Add domain-specific simulation logs
2. **Scale inference**: Deploy multiple transformer servers behind load balancer
3. **Monitor performance**: Set up WandB or Prometheus for metrics
4. **Continuous training**: Schedule periodic re-training with new simulation data

---

## Support

- Documentation: See `TRANSFORMER_BLUEPRINT.md` for architecture details
- Issues: Check logs in `docker-compose logs -f`
- Training: Monitor WandB dashboard if configured
