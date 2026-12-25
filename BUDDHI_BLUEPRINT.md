# Buddhi Custom Transformer Blueprint

## Executive Summary

This document provides a complete technical blueprint for building a custom 2B parameter transformer model specifically optimized for the Buddhi (MiroFish-inspired) multi-agent social simulation system. The transformer replaces external LLM API calls with an in-house model fine-tuned on agent personas, memory structures, and social interaction patterns.

---

## Table of Contents

1. [MiroFish/Buddhi Setup](#step-1-mirofishbuddhi-setup)
2. [Transformer Architecture Specifications](#step-2-transformer-architecture)
3. [Training Strategy & Code](#step-3-training-strategy)
4. [Code Modifications for Integration](#step-4-integration-modifications)
5. [Deployment Pipeline](#step-5-deployment)

---

## Step 1: MiroFish/Buddhi Setup

### 1.1 Repository Clone & Environment

```bash
# Clone the repository
git clone https://github.com/666ghj/MiroFish.git
cd MiroFish

# Or for Buddhi (this codebase)
cd D:\all\projects\MIROFISH\ADVANCED

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 1.2 Current Architecture Analysis

The existing Buddhi system uses **NVIDIA NIM API** (Llama-3.3-70B-Instruct) for all agent reasoning:

```
Current Flow:
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│ Agent Event │ --> │ app/llm.py   │ --> │ NVIDIA NIM  │
│ (stimulus)  │     │ call_llm()   │     │ (70B model) │
└─────────────┘     └──────────────┘     └─────────────┘
                           │
                           v
                    ┌──────────────┐
                    │ JSON Response│
                    │ (action/decision)
                    └──────────────┘
```

**Key files using LLM:**
- `app/llm.py` - Central LLM client (OpenAI-compatible API)
- `app/agents/generator.py` - Agent persona generation
- `app/agents/behavior.py` - Agent action decisions
- `app/simulation/arena.py` - World state generation
- `app/intelligence/explainer.py` - Influence chain tracking
- `app/output/report.py` - Prediction report generation

### 1.3 Data Formats to Target

**Agent Schema** (`app/agents/models.py`):
```python
{
    "id": "uuid",
    "name": "string",
    "age": int,
    "profession": "string",
    "political_lean": float,      # -1.0 to 1.0
    "emotion_bias": "string",
    "culture": "string",
    "influence_score": float,
    "initial_stance": "string"
}
```

**Memory Structure** (`app/agents/memory.py`):
```python
{
    "round": int,
    "action": "post|repost|reply|ignore",
    "content": "string",
    "target_agent_id": "uuid",
    "timestamp": "string"
}
```

**Interaction Log** (`app/simulation/arena.py`):
```python
{
    "agent_id": "uuid",
    "agent_name": "string",
    "round": int,
    "action": "string",
    "content": "string",
    "confidence": float,
    "reasoning": "string"
}
```

---

## Step 2: Transformer Architecture

### 2.1 Core Specifications

| Component | Specification |
|-----------|---------------|
| **Model Size** | 2B parameters (decoder-only) |
| **Context Window** | 16,384 tokens |
| **Attention** | Grouped-Query Attention (GQA) |
| **Query Heads** | 32 |
| **KV Heads** | 4 (8:1 ratio) |
| **Hidden Dim** | 2048 |
| **Intermediate Dim** | 5632 (SwiGLU) |
| **Num Layers** | 24 |
| **Vocabulary** | 50,304 tokens |
| **Positional Encoding** | RoPE (θ=10,000) |
| **Normalization** | RMSNorm (ε=1e-6) |
| **Activation** | SwiGLU |

### 2.2 Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    Buddhi-2B Transformer                   │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Input Tokens                                                │
│       │                                                      │
│       ▼                                                      │
│  ┌──────────────────┐                                        │
│  │ Token Embeddings │ (50,304 × 2048)                        │
│  └────────┬─────────┘                                        │
│           │                                                  │
│           ▼                                                  │
│  ┌──────────────────┐                                        │
│  │ Persona Embed.   │ ← Special embedding for agent traits   │
│  └────────┬─────────┘                                        │
│           │                                                  │
│           ▼                                                  │
│  ┌──────────────────────────────────────────────────────┐   │
│  │              Transformer Block × 24                   │   │
│  │  ┌─────────────────────────────────────────────────┐  │   │
│  │  │  Input                                          │  │   │
│  │  │    │                                            │  │   │
│  │  │    ▼                                            │  │   │
│  │  │  ┌─────────────────┐                           │  │   │
│  │  │  │ RMSNorm         │                           │  │   │
│  │  │  └────────┬────────┘                           │  │   │
│  │  │           │                                     │  │   │
│  │  │           ▼                                     │  │   │
│  │  │  ┌─────────────────┐                           │  │   │
│  │  │  │ GQA Attention   │ (32Q, 4KV heads)           │  │   │
│  │  │  └────────┬────────┘                           │  │   │
│  │  │           │                                     │  │   │
│  │  │           ▼                                     │  │   │
│  │  │  ┌─────────────────┐                           │  │   │
│  │  │  │ + Residual      │                           │  │   │
│  │  │  └────────┬────────┘                           │  │   │
│  │  │           │                                     │  │   │
│  │  │           ▼                                     │  │   │
│  │  │  ┌─────────────────┐                           │  │   │
│  │  │  │ RMSNorm         │                           │  │   │
│  │  │  └────────┬────────┘                           │  │   │
│  │  │           │                                     │  │   │
│  │  │           ▼                                     │  │   │
│  │  │  ┌─────────────────┐                           │  │   │
│  │  │  │ SwiGLU FFN      │ (2048 → 5632 → 2048)       │  │   │
│  │  │  └────────┬────────┘                           │  │   │
│  │  │           │                                     │  │   │
│  │  │           ▼                                     │  │   │
│  │  │  ┌─────────────────┐                           │  │   │
│  │  │  │ + Residual      │                           │  │   │
│  │  │  └────────┬────────┘                           │  │   │
│  │  │           │                                     │  │   │
│  │  │           ▼                                     │  │   │
│  │  │  │ Output │                                    │  │   │
│  │  └─────────────────────────────────────────────────┘  │   │
│  └──────────────────────────────────────────────────────┘   │
│           │                                                  │
│           ▼                                                  │
│  ┌──────────────────┐                                        │
│  │ Memory Compression│ ← Specialized head for summarization  │
│  └────────┬─────────┘                                        │
│           │                                                  │
│           ▼                                                  │
│  ┌──────────────────┐                                        │
│  │ LM Head          │ (2048 × 50,304)                        │
│  └────────┬─────────┘                                        │
│           │                                                  │
│           ▼                                                  │
│  Output Logits → Softmax → Next Token                        │
└─────────────────────────────────────────────────────────────┘
```

### 2.3 Buddhi-Specialized Components

#### 2.3.1 Persona Embedding Layer

Separate embedding space for agent personality traits that gets concatenated with token embeddings:

```python
class PersonaEmbedding(nn.Module):
    """Embed agent persona traits into continuous vectors."""
    
    def __init__(self, config):
        super().__init__()
        # Political lean embedding (-1.0 to 1.0 → continuous vector)
        self.lean_embedding = nn.Linear(1, config.hidden_size // 4)
        
        # Emotion bias embedding (categorical)
        self.emotion_embedding = nn.Embedding(5, config.hidden_size // 4)
        
        # Culture embedding (categorical)
        self.culture_embedding = nn.Embedding(8, config.hidden_size // 4)
        
        # Age embedding (normalized 0-1)
        self.age_embedding = nn.Linear(1, config.hidden_size // 4)
        
        self.projection = nn.Linear(config.hidden_size, config.hidden_size)
        self.norm = RMSNorm(config.hidden_size)
        
    def forward(self, persona_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            persona_features: {
                'political_lean': (batch, 1),
                'emotion_id': (batch,),
                'culture_id': (batch,),
                'age_norm': (batch, 1)
            }
        Returns:
            persona_embed: (batch, hidden_size)
        """
        lean_emb = self.lean_embedding(persona_features['political_lean'])
        emotion_emb = self.emotion_embedding(persona_features['emotion_id'])
        culture_emb = self.culture_embedding(persona_features['culture_id'])
        age_emb = self.age_embedding(persona_features['age_norm'])
        
        combined = torch.cat([lean_emb, emotion_emb, culture_emb, age_emb], dim=-1)
        projected = self.projection(combined)
        return self.norm(projected)
```

#### 2.3.2 Memory Compression Head

Specialized attention mechanism for compressing agent memory chains:

```python
class MemoryCompressionHead(nn.Module):
    """Compress long agent memory sequences into fixed-size summaries."""
    
    def __init__(self, config):
        super().__init__()
        self.query = nn.Linear(config.hidden_size, config.hidden_size)
        self.key = nn.Linear(config.hidden_size, config.hidden_size)
        self.value = nn.Linear(config.hidden_size, config.hidden_size)
        self.output = nn.Linear(config.hidden_size, config.hidden_size)
        self.norm = RMSNorm(config.hidden_size)
        
        # Learnable summary tokens
        self.summary_tokens = nn.Parameter(torch.randn(1, 64, config.hidden_size))
        
    def forward(self, memory_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            memory_states: (batch, seq_len, hidden_size) - full memory sequence
        Returns:
            compressed: (batch, 64, hidden_size) - compressed summary
        """
        batch_size = memory_states.shape[0]
        summary = self.summary_tokens.expand(batch_size, -1, -1)
        
        q = self.query(summary)
        k = self.key(memory_states)
        v = self.value(memory_states)
        
        # Attention over memory
        scores = torch.matmul(q, k.transpose(-2, -1)) / (memory_states.shape[-1] ** 0.5)
        attn = torch.softmax(scores, dim=-1)
        compressed = torch.matmul(attn, v)
        
        compressed = self.output(compressed)
        return self.norm(compressed)
```

#### 2.3.3 GraphRAG Reasoning Module

Enhanced feed-forward network for knowledge graph traversal patterns:

```python
class GraphRAGReasoning(nn.Module):
    """FFN extension for reasoning over knowledge graph structures."""
    
    def __init__(self, config):
        super().__init__()
        # Standard SwiGLU path
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        
        # Graph reasoning path (entity-relation awareness)
        self.entity_proj = nn.Linear(config.hidden_size, config.intermediate_size // 4)
        self.relation_proj = nn.Linear(config.hidden_size, config.intermediate_size // 4)
        
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act = nn.SiLU()
        
    def forward(
        self, 
        hidden: torch.Tensor, 
        graph_context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            hidden: (batch, seq_len, hidden_size)
            graph_context: Optional (batch, num_entities, hidden_size) from GraphRAG
        """
        # Standard SwiGLU
        gate = self.act(self.gate_proj(hidden))
        up = self.up_proj(hidden)
        
        # Graph-enhanced path
        if graph_context is not None:
            # Project graph entities into FFN space
            entity_emb = self.entity_proj(graph_context.mean(dim=1))  # Pool entities
            relation_emb = self.relation_proj(graph_context.mean(dim=1))
            
            # Inject graph awareness
            graph_bias = torch.cat([entity_emb, relation_emb], dim=-1)
            graph_bias = F.pad(graph_bias, (0, config.intermediate_size - graph_bias.shape[-1]))
            up = up + graph_bias.unsqueeze(1)
        
        output = gate * up
        output = self.down_proj(output)
        return output
```

### 2.4 Full Model Implementation

```python
# buddhi_transformer/model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

@dataclass
class BuddhiConfig:
    vocab_size: int = 50304
    hidden_size: int = 2048
    intermediate_size: int = 5632
    num_hidden_layers: int = 24
    num_attention_heads: int = 32
    num_kv_heads: int = 4  # GQA: 8:1 ratio
    max_position_embeddings: int = 16384
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    pad_token_id: int = 0
    
    # Buddhi-specific
    num_emotions: int = 5
    num_cultures: int = 8
    memory_summary_tokens: int = 64


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        return self.weight * hidden_states


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position: int = 16384, theta: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_position = max_position
        
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, heads, seq_len, head_dim)
        freqs = torch.einsum("i,j->ij", position_ids.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)  # (1, 1, seq_len, 2*dim)
        cos_emb = emb.cos().unsqueeze(0)
        sin_emb = emb.sin().unsqueeze(0)
        return cos_emb, sin_emb


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor, 
    k: torch.Tensor, 
    cos: torch.Tensor, 
    sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: BuddhiConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_groups = config.num_attention_heads // config.num_kv_heads
        
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.k_proj = nn.Linear(config.hidden_size, config.num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(config.hidden_size, config.num_kv_heads * self.head_dim)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size)
        
        self.rotary_emb = RotaryEmbedding(self.head_dim, config.max_position_embeddings, config.rope_theta)
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        past_key_value: Optional[Tuple] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple]]:
        batch_size, seq_len, _ = hidden_states.shape
        
        # Project Q, K, V
        q = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0).expand(batch_size, -1)
        cos, sin = self.rotary_emb(q, position_ids)
        q, k = apply_rope(q, k, cos, sin)
        
        # Repeat KV for grouped query
        k = k.repeat_interleave(self.num_groups, dim=1)
        v = v.repeat_interleave(self.num_groups, dim=1)
        
        # Attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if attention_mask is not None:
            scores = scores + attention_mask
        attn_weights = torch.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        
        # Output projection
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        output = self.o_proj(attn_output)
        
        return output, (k, v) if use_cache else (output, None)


class SwiGLUFFN(nn.Module):
    def __init__(self, config: BuddhiConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act = nn.SiLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: BuddhiConfig):
        super().__init__()
        self.attn = GroupedQueryAttention(config)
        self.ffn = SwiGLUFFN(config)
        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        past_key_value: Optional[Tuple] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple]]:
        # Pre-norm attention
        normed = self.attn_norm(hidden_states)
        attn_out, cache = self.attn(normed, attention_mask, position_ids, use_cache, past_key_value)
        hidden_states = hidden_states + attn_out
        
        # Pre-norm FFN
        normed = self.ffn_norm(hidden_states)
        ffn_out = self.ffn(normed)
        hidden_states = hidden_states + ffn_out
        
        return hidden_states, cache


class BuddhiTransformer(nn.Module):
    """
    Buddhi-2B: A 2B parameter decoder-only transformer optimized for
    multi-agent social simulation tasks.
    """
    
    def __init__(self, config: BuddhiConfig):
        super().__init__()
        self.config = config
        
        # Standard embeddings
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        
        # Buddhi-specific: Persona embeddings
        self.persona_embedding = PersonaEmbedding(config)
        
        # Transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        
        # Buddhi-specific: Memory compression
        self.memory_compression = MemoryCompressionHead(config)
        
        # Output head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
    def forward(
        self,
        input_ids: torch.Tensor,
        persona_features: Optional[Dict[str, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        past_key_values: Optional[List[Tuple]] = None,
        return_memory_state: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for Buddhi transformer.
        
        Args:
            input_ids: (batch, seq_len) - token IDs
            persona_features: Dict with agent persona data for embedding
            attention_mask: (batch, seq_len) - causal mask
            position_ids: (batch, seq_len) - positions
            use_cache: Return KV cache for generation
            past_key_values: Previous KV cache for incremental decoding
            return_memory_state: Return compressed memory representation
            
        Returns:
            Dict with logits, (optional) past_key_values, (optional) memory_state
        """
        batch_size, seq_len = input_ids.shape
        
        # Token embeddings
        hidden = self.token_embedding(input_ids)
        
        # Add persona embeddings if provided
        if persona_features is not None:
            persona_emb = self.persona_embedding(persona_features)
            hidden = hidden + persona_emb.unsqueeze(1)
        
        # Generate position IDs if not provided
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        
        # Create causal attention mask if not provided
        if attention_mask is None:
            attention_mask = torch.triu(
                torch.ones((seq_len, seq_len), device=input_ids.device, dtype=torch.bool),
                diagonal=1
            )
            attention_mask = attention_mask.masked_fill(attention_mask, float('-inf'))
            attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq, seq)
        
        # Process through layers
        new_past_key_values = [] if use_cache else None
        
        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if past_key_values is not None else None
            hidden, cache = layer(
                hidden,
                attention_mask,
                position_ids,
                use_cache,
                past_kv,
            )
            if use_cache:
                new_past_key_values.append(cache)
        
        # Final normalization
        hidden = self.norm(hidden)
        
        # Output logits
        logits = self.lm_head(hidden)
        
        result = {"logits": logits}
        if use_cache:
            result["past_key_values"] = new_past_key_values
            
        if return_memory_state:
            # Compress full sequence into memory state
            result["memory_state"] = self.memory_compression(hidden)
        
        return result
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        persona_features: Optional[Dict[str, torch.Tensor]] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        pad_token_id: int = 0,
        eos_token_id: int = 2,
    ) -> torch.Tensor:
        """
        Autoregressive generation with persona conditioning.
        
        Args:
            input_ids: (batch, seq_len) - prompt tokens
            persona_features: Agent persona for conditioning
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            pad_token_id: Padding token ID
            eos_token_id: End-of-sequence token ID
            
        Returns:
            (batch, seq_len + new_tokens) - generated sequence
        """
        self.eval()
        
        generated = input_ids.clone()
        past_key_values = None
        
        for _ in range(max_new_tokens):
            # Forward pass
            outputs = self.forward(
                generated,
                persona_features=persona_features,
                use_cache=True,
                past_key_values=past_key_values,
            )
            
            # Get next token logits
            next_logits = outputs["logits"][:, -1, :]  # (batch, vocab)
            past_key_values = outputs.get("past_key_values")
            
            # Apply temperature
            next_logits = next_logits / temperature
            
            # Top-p sampling
            sorted_probs, sorted_indices = torch.sort(next_logits, dim=-1, descending=True)
            cum_probs = torch.cumsum(torch.softmax(sorted_probs, dim=-1), dim=-1)
            nucleus_mask = cum_probs <= top_p
            nucleus_mask[..., 1:] = nucleus_mask[..., :-1].clone()
            nucleus_mask[..., 0] = True
            
            # Restore original order
            filtered_logits = torch.full_like(next_logits, float('-inf'))
            filtered_logits.scatter_(1, sorted_indices, sorted_probs.where(nucleus_mask, torch.tensor(float('-inf'))))
            
            # Sample
            next_token = torch.multinomial(torch.softmax(filtered_logits, dim=-1), num_samples=1)
            
            # Check for EOS
            if (next_token == eos_token_id).all():
                break
                
            # Append to generated
            generated = torch.cat([generated, next_token], dim=-1)
        
        return generated
```

---

## Step 3: Training Strategy

### 3.1 Dataset Preparation

#### Phase 1: Base Pre-training (2 weeks on 8×H100)

```bash
# prepare_training_data.py

import os
import json
from pathlib import Path
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

def prepare_mirofish_dataset(
    seeds_dir: str,
    simulation_logs_dir: str,
    output_dir: str,
    tokenizer_name: str = "meta-llama/Llama-3.2-3B"
):
    """
    Prepare training data from MiroFish/Buddhi sources.
    
    Sources:
    - Seed documents (news, articles, domain-specific texts)
    - Simulation logs (agent interactions, influence chains)
    - Agent personas and memory structures
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    training_samples = []
    
    # 1. Process seed documents
    seeds_path = Path(seeds_dir)
    for doc_file in seeds_path.glob("*.txt"):
        with open(doc_file, "r", encoding="utf-8") as f:
            content = f.read()
        
        # Format as completion task
        sample = {
            "text": f"<|system|>You are analyzing a news article.<|end|>\n<|user|>Summarize the key points:<|end|>\n<|assistant|>{content}<|end|>",
            "source": "seed_document",
            "domain": "general"
        }
        training_samples.append(sample)
    
    # 2. Process simulation logs (agent interactions)
    logs_path = Path(simulation_logs_dir)
    for log_file in logs_path.glob("*.json"):
        with open(log_file, "r", encoding="utf-8") as f:
            log_data = json.load(f)
        
        # Extract agent reasoning patterns
        for entry in log_data.get("influence_log", []):
            agent_name = entry.get("agent_name", "Agent")
            action = entry.get("action", "ignore")
            content = entry.get("content", "")
            reasoning = entry.get("reasoning", "")
            
            if content and reasoning:
                sample = {
                    "text": f"<|system|>You are {agent_name}, an agent in a social simulation.<|end|>\n<|user|>What is your response to this situation?<|end|>\n<|assistant|>Action: {action}\nResponse: {content}\nReasoning: {reasoning}<|end|>",
                    "source": "simulation_log",
                    "domain": log_data.get("domain", "general")
                }
                training_samples.append(sample)
    
    # 3. Generate synthetic agent dialogues
    synthetic_dialogs = generate_synthetic_dialogs(num_samples=50000)
    training_samples.extend(synthetic_dialogs)
    
    # 4. Create instruction tuning data
    instruction_data = create_instruction_data(training_samples)
    
    # Tokenize and save
    def tokenize(sample):
        return tokenizer(sample["text"], truncation=True, max_length=16384)
    
    dataset = Dataset.from_list(training_samples)
    tokenized = dataset.map(tokenize, batched=True, num_proc=8)
    
    # Split
    train_test_split = tokenized.train_test_split(test_size=0.1)
    dataset_dict = DatasetDict({
        "train": train_test_split["train"],
        "test": train_test_split["test"]
    })
    
    dataset_dict.save_to_disk(output_dir)
    print(f"Saved {len(training_samples)} samples to {output_dir}")


def generate_synthetic_dialogs(num_samples: int) -> list:
    """Generate synthetic agent dialogues for diversity."""
    import random
    
    professions = ["teacher", "engineer", "doctor", "student", "artist", "lawyer", "journalist", "scientist"]
    cultures = ["Tamil Nadu", "Maharashtra", "Delhi", "Bengal", "Punjab", "Telangana", "Kerala", "Gujarat"]
    emotions = ["anxious", "optimistic", "skeptical", "neutral", "contrarian"]
    topics = [
        "cricket match results", "stock market trends", "election polling",
        "climate policy", "technology adoption", "healthcare reform"
    ]
    
    samples = []
    for _ in range(num_samples):
        profession = random.choice(professions)
        culture = random.choice(cultures)
        emotion = random.choice(emotions)
        topic = random.choice(topics)
        lean = random.uniform(-1.0, 1.0)
        
        lean_label = "progressive" if lean < -0.3 else ("conservative" if lean > 0.3 else "moderate")
        
        dialog = f"""<|system|>You are a {profession} from {culture} with {emotion} outlook. Political lean: {lean_label}.<|end|>
<|user|>What are your thoughts on {topic}?<|end|>
<|assistant|>As a {profession} from {culture}, I believe...<|end|>"""
        
        samples.append({
            "text": dialog,
            "source": "synthetic",
            "domain": "multi"
        })
    
    return samples


def create_instruction_data(base_samples: list) -> list:
    """Create instruction-tuning formatted samples."""
    instructions = [
        "Analyze this agent's reasoning pattern.",
        "Predict how this agent would respond.",
        "Summarize the influence chain.",
        "Identify the dominant narrative.",
        "Extract key entities and relationships."
    ]
    
    samples = []
    for sample in base_samples[:10000]:
        instruction = random.choice(instructions)
        samples.append({
            "text": f"<|instruction|>{instruction}<|end|>\n<|input|>{sample['text']}<|end|>\n<|output|>...",
            "source": "instruction",
            "domain": sample.get("domain", "general")
        })
    
    return samples


if __name__ == "__main__":
    prepare_mirofish_dataset(
        seeds_dir="data/seeds/",
        simulation_logs_dir="data/simulation_logs/",
        output_dir="data/processed/buddhi_train"
    )
```

### 3.2 Training Configuration

```yaml
# training_config.yaml

model:
  type: buddhi_transformer
  vocab_size: 50304
  hidden_size: 2048
  intermediate_size: 5632
  num_hidden_layers: 24
  num_attention_heads: 32
  num_kv_heads: 4
  max_position_embeddings: 16384
  rope_theta: 10000.0

training:
  # Phase 1: Base pre-training
  phase1:
    epochs: 3
    batch_size: 4
    gradient_accumulation_steps: 8
    learning_rate: 2e-4
    weight_decay: 0.1
    warmup_ratio: 0.1
    lr_scheduler: cosine
    max_grad_norm: 1.0
    
  # Phase 2: Domain fine-tuning
  phase2:
    epochs: 2
    batch_size: 8
    gradient_accumulation_steps: 4
    learning_rate: 1e-5
    weight_decay: 0.1
    warmup_ratio: 0.05
    
  # Phase 3: Instruction tuning
  phase3:
    epochs: 1
    batch_size: 16
    gradient_accumulation_steps: 2
    learning_rate: 5e-6

hardware:
  num_gpus: 8
  gpu_type: H100
  mixed_precision: bf16
  gradient_checkpointing: true
  fsdp:
    enabled: true
    sharding_strategy: FULL_SHARD
    cpu_offload: false

checkpointing:
  save_steps: 1000
  save_total_limit: 3
  evaluation_steps: 500
```

### 3.3 Training Script

```python
# train.py

import torch
import yaml
from pathlib import Path
from transformers import (
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    get_cosine_schedule_with_warmup,
)
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model

from buddhi_transformer.model import BuddhiTransformer, BuddhiConfig


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_model(config: dict) -> BuddhiTransformer:
    model_config = BuddhiConfig(**config["model"])
    model = BuddhiTransformer(model_config)
    
    # Initialize weights
    def init_weights(module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, std=0.02)
    
    model.apply(init_weights)
    return model


def train_phase1(model, train_dataset, eval_dataset, config):
    """Base pre-training on raw text data."""
    
    training_args = TrainingArguments(
        output_dir="./checkpoints/phase1",
        per_device_train_batch_size=config["training"]["phase1"]["batch_size"],
        per_device_eval_batch_size=config["training"]["phase1"]["batch_size"],
        gradient_accumulation_steps=config["training"]["phase1"]["gradient_accumulation_steps"],
        learning_rate=config["training"]["phase1"]["learning_rate"],
        weight_decay=config["training"]["phase1"]["weight_decay"],
        warmup_ratio=config["training"]["phase1"]["warmup_ratio"],
        lr_scheduler_type=config["training"]["phase1"]["lr_scheduler"],
        max_grad_norm=config["training"]["phase1"]["max_grad_norm"],
        num_train_epochs=config["training"]["phase1"]["epochs"],
        fp16=False,
        bf16=True,
        gradient_checkpointing=config["hardware"]["gradient_checkpointing"],
        save_steps=config["checkpointing"]["save_steps"],
        eval_steps=config["checkpointing"]["evaluation_steps"],
        evaluation_strategy="steps",
        save_total_limit=config["checkpointing"]["save_total_limit"],
        logging_steps=50,
        report_to=["wandb"],
        run_name="buddhi-2b-phase1",
    )
    
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )
    
    trainer.train()
    trainer.save_model("./checkpoints/phase1/final")
    
    return model


def train_phase2(model, domain_datasets, config):
    """Domain-specific fine-tuning."""
    
    # Domain-specific training arguments
    training_args = TrainingArguments(
        output_dir="./checkpoints/phase2",
        per_device_train_batch_size=config["training"]["phase2"]["batch_size"],
        gradient_accumulation_steps=config["training"]["phase2"]["gradient_accumulation_steps"],
        learning_rate=config["training"]["phase2"]["learning_rate"],
        num_train_epochs=config["training"]["phase2"]["epochs"],
        bf16=True,
        gradient_checkpointing=True,
        save_steps=500,
        eval_steps=200,
    )
    
    # Train on each domain
    for domain, dataset in domain_datasets.items():
        print(f"Training on domain: {domain}")
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["test"],
        )
        
        trainer.train()
        model.save_pretrained(f"./checkpoints/phase2/{domain}")


def train_phase3_lora(model, instruction_dataset, config):
    """Instruction tuning with LoRA for efficiency."""
    
    # LoRA configuration
    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    training_args = TrainingArguments(
        output_dir="./checkpoints/phase3",
        per_device_train_batch_size=config["training"]["phase3"]["batch_size"],
        gradient_accumulation_steps=config["training"]["phase3"]["gradient_accumulation_steps"],
        learning_rate=config["training"]["phase3"]["learning_rate"],
        num_train_epochs=config["training"]["phase3"]["epochs"],
        bf16=True,
        gradient_checkpointing=True,
        save_steps=200,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=instruction_dataset,
    )
    
    trainer.train()
    model.save_pretrained("./checkpoints/phase3/final")


if __name__ == "__main__":
    import torch.nn as nn
    
    config = load_config("training_config.yaml")
    
    # Load datasets
    train_data = load_from_disk("data/processed/buddhi_train/train")
    eval_data = load_from_disk("data/processed/buddhi_train/test")
    
    # Phase 1: Base training
    model = create_model(config)
    model = train_phase1(model, train_data, eval_data, config)
    
    # Phase 2: Domain fine-tuning
    domain_datasets = {
        "finance": load_from_disk("data/processed/finance"),
        "sports": load_from_disk("data/processed/sports"),
        "politics": load_from_disk("data/processed/politics"),
    }
    model = train_phase2(model, domain_datasets, config)
    
    # Phase 3: Instruction tuning
    instruction_data = load_from_disk("data/processed/instructions")
    model = train_phase3_lora(model, instruction_data, config)
    
    print("Training complete! Model saved to ./checkpoints/phase3/final")
```

---

## Step 4: Integration Modifications

### 4.1 Replace LLM Client

Modify `app/llm.py` to use the local transformer:

```python
# app/llm.py - MODIFIED

import torch
import json
import asyncio
from typing import Dict, Optional
from transformers import AutoTokenizer
from buddhi_transformer.model import BuddhiTransformer, BuddhiConfig

# Global model cache
_model = None
_tokenizer = None
_semaphore = None

def get_model():
    global _model, _tokenizer
    
    if _model is None:
        # Load model
        model_path = "/path/to/buddhi-2b/checkpoints/phase3/final"
        
        config = BuddhiConfig()
        _model = BuddhiTransformer(config)
        _model.load_state_dict(torch.load(f"{model_path}/pytorch_model.bin", map_location="cpu"))
        _model = _model.to("cuda" if torch.cuda.is_available() else "cpu")
        _model.eval()
        
        # Load tokenizer
        _tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")
        _tokenizer.pad_token = _tokenizer.eos_token
        
    return _model, _tokenizer


def extract_persona(agent_data: Dict) -> Dict[str, torch.Tensor]:
    """Extract persona features from agent data for model conditioning."""
    
    emotion_map = {"anxious": 0, "optimistic": 1, "skeptical": 2, "neutral": 3, "contrarian": 4}
    culture_map = {
        "Tamil Nadu": 0, "Maharashtra": 1, "Delhi": 2, "Bengal": 3,
        "Punjab": 4, "Telangana": 5, "Kerala": 6, "Gujarat": 7
    }
    
    return {
        "political_lean": torch.tensor([[agent_data.get("political_lean", 0.0)]]),
        "emotion_id": torch.tensor([emotion_map.get(agent_data.get("emotion_bias", "neutral"), 3)]),
        "culture_id": torch.tensor([culture_map.get(agent_data.get("culture", "Delhi"), 2)]),
        "age_norm": torch.tensor([[agent_data.get("age", 30) / 70.0]]),
    }


async def call_llm(
    system_prompt: str,
    user_prompt: str,
    agent_data: Optional[Dict] = None,
    max_tokens: int = 256,
    temperature: float = 0.7,
    expect_json: bool = True,
) -> str:
    """
    Call local Buddhi transformer instead of NVIDIA API.
    """
    global _semaphore
    if _semaphore is None:
        _semaphore = asyncio.Semaphore(4)  # Limit concurrent GPU access
    
    model, tokenizer = get_model()
    
    if expect_json:
        user_prompt = user_prompt + "\n\nReturn only valid JSON."
    
    # Format prompt
    formatted_prompt = f"<|system|>{system_prompt}<|end|>\n<|user|>{user_prompt}<|end|>\n<|assistant|>"
    
    # Tokenize
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    
    # Extract persona if agent data provided
    persona_features = None
    if agent_data is not None:
        persona_features = extract_persona(agent_data)
        persona_features = {k: v.to(model.device) for k, v in persona_features.items()}
    
    async with _semaphore:
        # Run inference on CPU thread if needed
        def generate():
            with torch.no_grad():
                outputs = model.generate(
                    inputs["input_ids"],
                    persona_features=persona_features,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=0.9,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            return outputs
        
        outputs = await asyncio.to_thread(generate)
    
    # Decode
    generated_ids = outputs[0, inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    
    # Strip markdown if present
    if response.startswith("```"):
        response = response.split("```")[1]
        if response.startswith("json"):
            response = response[4:]
        response = response.strip()
    
    return response


async def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    agent_data: Optional[Dict] = None,
    max_tokens: int = 256,
) -> Dict:
    """Call LLM and parse JSON response."""
    content = await call_llm(
        system_prompt,
        user_prompt,
        agent_data=agent_data,
        max_tokens=max_tokens,
        expect_json=True,
    )
    
    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        # Retry with stricter instruction
        content = await call_llm(
            system_prompt,
            user_prompt + "\n\nYou MUST return ONLY a JSON object. No explanation.",
            agent_data=agent_data,
            max_tokens=max_tokens,
            expect_json=False,
        )
        return json.loads(content)
```

### 4.2 Update Agent Generator

Modify `app/agents/generator.py`:

```python
# app/agents/generator.py - MODIFIED

import json
from uuid import uuid4
from typing import List, Optional
from app.config import settings
from app.agents.models import AgentSchema
from pydantic import ValidationError
from app.llm import call_llm_json

GENERATOR_SYSTEM_PROMPT = """
You are a population demographics engine for a social simulation. 
Generate diverse agents for Indian social contexts.

Each agent must have:
- Unique personality and background
- Realistic profession for their culture
- Varied political opinions (-1.0 to 1.0)
- Different emotional biases

Return a JSON array of agent objects.
"""

async def generate_agents(
    topic: str,
    count: int,
    domain: str,
    profession_list: Optional[List[str]] = None,
    seed_diversity: bool = True,  # NEW: Control diversity injection
) -> List[AgentSchema]:
    """Generate agents using local transformer with persona conditioning."""
    
    prompt = f"Generate {count} diverse agents for topic: '{topic}' in domain: '{domain}'."
    
    # Use batch generation for efficiency
    async def attempt_generation():
        try:
            # Generate all agents in single call for batch efficiency
            data = await call_llm_json(
                system_prompt=GENERATOR_SYSTEM_PROMPT,
                user_prompt=prompt,
                max_tokens=2048,  # Increased for multiple agents
            )
        except Exception as e:
            print(f"Generation failed: {e}")
            return None
            
        try:
            agents = []
            for i, item in enumerate(data):
                if "id" not in item:
                    item["id"] = str(uuid4())
                
                if profession_list:
                    item["profession"] = profession_list[i % len(profession_list)]
                    
                agents.append(AgentSchema(**item))
            return agents
        except (ValidationError, ValueError, TypeError) as e:
            print(f"Parse failed: {e}")
            return None

    agents = await attempt_generation()
    if agents is None:
        agents = await attempt_generation()
        if agents is None:
            raise RuntimeError("Agent generation failed after 2 attempts.")

    # Diversity validation
    if seed_diversity:
        validate_diversity(agents)

    return agents


def validate_diversity(agents: List[AgentSchema]) -> None:
    """Validate and report on agent diversity metrics."""
    cultures = {a.culture for a in agents}
    emotions = {a.emotion_bias for a in agents}
    ages = [a.age for a in agents]
    leans = [a.political_lean for a in agents}
    
    age_spread = max(ages) - min(ages) if ages else 0
    
    # Calculate opinion spread (standard deviation of political lean)
    import statistics
    opinion_spread = statistics.stdev(leans) if len(leans) > 1 else 0
    
    print(f"Diversity metrics:")
    print(f"  Cultures: {len(cultures)} unique (target: >=3)")
    print(f"  Emotions: {len(emotions)} unique (target: >=3)")
    print(f"  Age spread: {age_spread} (target: >=20)")
    print(f"  Opinion spread: {opinion_spread:.2f} (target: >=0.3)")
```

### 4.3 Update Behavior Module

```python
# app/agents/behavior.py - MODIFIED

import json
from typing import Dict
from app.llm import call_llm_json

DECISION_SYSTEM_PROMPT = """
You are an agent in a social simulation. Based on your persona and the current situation,
decide what action to take.

Actions available:
- post: Share new content
- repost: Share someone else's content
- reply: Respond to existing content
- ignore: Do nothing

Consider:
- Your political lean and cultural background
- Your emotional bias
- The current world state
- Your memory of past interactions

Return JSON with: action, content, confidence, reasoning
"""

async def decide_action(
    agent: Dict,
    world_post: str,
    memory: list,
) -> Dict:
    """
    Decide agent action using local transformer with full persona conditioning.
    """
    agent_id = str(agent.get("id", ""))
    
    # Format memory context
    memory_str = "\n".join([f"- {m}" for m in memory[-5:]]) if memory else "No recent memories."
    
    user_prompt = f"""
Agent Profile:
- Name: {agent.get('name', 'Unknown')}
- Age: {agent.get('age', 30)}
- Profession: {agent.get('profession', 'Unknown')}
- Political Lean: {agent.get('political_lean', 0.0)}
- Emotion Bias: {agent.get('emotion_bias', 'neutral')}
- Culture: {agent.get('culture', 'Unknown')}
- Influence Score: {agent.get('influence_score', 0.5)}

Current World State:
{world_post}

Your Recent Memory:
{memory_str}

What action do you take? Respond in JSON format.
"""

    # Call with full persona data for conditioning
    response = await call_llm_json(
        system_prompt=DECISION_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        agent_data=agent,  # Pass persona for embedding layer
        max_tokens=256,
    )
    
    return {
        "action": response.get("action", "ignore"),
        "content": response.get("content", ""),
        "confidence": float(response.get("confidence", 0.5)),
        "reasoning": response.get("reasoning", ""),
    }
```

---

## Step 5: Deployment

### 5.1 Model Serving with vLLM

```python
# serve.py - vLLM-based model server

from vllm import LLM, SamplingParams
from fastapi import FastAPI, Request
from pydantic import BaseModel
import uvicorn

app = FastAPI()

# Load model with vLLM for optimized inference
llm = LLM(
    model="./checkpoints/phase3/final",
    tensor_parallel_size=1,  # Use 1 GPU
    max_model_len=16384,
    gpu_memory_utilization=0.9,
)

class GenerationRequest(BaseModel):
    prompt: str
    persona: dict | None = None
    max_tokens: int = 256
    temperature: float = 0.7

@app.post("/generate")
async def generate(request: GenerationRequest):
    sampling_params = SamplingParams(
        temperature=request.temperature,
        max_tokens=request.max_tokens,
        top_p=0.9,
    )
    
    outputs = llm.generate([request.prompt], sampling_params)
    
    return {
        "success": True,
        "content": outputs[0].outputs[0].text,
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
```

### 5.2 Docker Deployment

```dockerfile
# Dockerfile.transformer

FROM nvidia/cuda:12.1-cudnn8-runtime-ubuntu22.04

WORKDIR /app

# Install Python
RUN apt-get update && apt-get install -y python3.10 python3-pip git

# Install dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt
RUN pip install vllm torch transformers accelerate

# Copy model weights
COPY checkpoints/ /app/checkpoints/

# Copy application code
COPY app/ /app/app/
COPY serve.py /app/

# Expose port
EXPOSE 8001

# Run server
CMD ["python3", "serve.py"]
```

### 5.3 docker-compose.yml Update

```yaml
# docker-compose.yml

version: '3.8'

services:
  # Existing services...
  
  postgres:
    image: postgres:15
    environment:
      POSTGRES_DB: buddhi
      POSTGRES_USER: simuser
      POSTGRES_PASSWORD: simpass
    volumes:
      - postgres_data:/var/lib/postgresql/data
    ports:
      - "5432:5432"

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"

  # New: Transformer model server
  transformer:
    build:
      context: .
      dockerfile: Dockerfile.transformer
    ports:
      - "8001:8001"
    volumes:
      - ./checkpoints:/app/checkpoints
    environment:
      - CUDA_VISIBLE_DEVICES=0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

  # Main API
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - TRANSFORMER_URL=http://transformer:8001
      - DATABASE_URL=postgresql://simuser:simpass@postgres:5432/buddhi
      - REDIS_URL=redis://redis:6379
    depends_on:
      - postgres
      - redis
      - transformer

  # Celery worker
  worker:
    build: .
    command: celery -A app.tasks worker --loglevel=info
    environment:
      - TRANSFORMER_URL=http://transformer:8001
      - DATABASE_URL=postgresql://simuser:simpass@postgres:5432/buddhi
      - REDIS_URL=redis://redis:6379
    depends_on:
      - postgres
      - redis
      - transformer

  # React dashboard
  dashboard:
    build:
      context: ./dashboard
      dockerfile: Dockerfile
    ports:
      - "5173:5173"
    depends_on:
      - api

volumes:
  postgres_data:
```

### 5.4 Performance Optimization

```python
# app/llm.py - Add batch processing

async def batch_call_llm(
    prompts: List[Tuple[str, str]],  # List of (system, user) tuples
    agent_data_list: Optional[List[Dict]] = None,
    max_tokens: int = 256,
    temperature: float = 0.7,
) -> List[str]:
    """
    Batch multiple LLM calls for GPU efficiency.
    Processes prompts in parallel on GPU.
    """
    model, tokenizer = get_model()
    
    # Tokenize all prompts
    formatted_prompts = [
        f"<|system|>{sys}<|end|>\n<|user|>{user}<|end|>\n<|assistant|>"
        for sys, user in prompts
    ]
    
    inputs = tokenizer(
        formatted_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=16384,
    ).to(model.device)
    
    # Extract persona features for batch
    if agent_data_list:
        persona_features = [extract_persona(a) for a in agent_data_list]
        # Batch persona features
        batch_persona = {
            "political_lean": torch.cat([p["political_lean"] for p in persona_features]),
            "emotion_id": torch.cat([p["emotion_id"] for p in persona_features]),
            "culture_id": torch.cat([p["culture_id"] for p in persona_features]),
            "age_norm": torch.cat([p["age_norm"] for p in persona_features]),
        }
    else:
        batch_persona = None
    
    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            persona_features=batch_persona,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
        )
    
    # Decode all responses
    responses = []
    for i, output in enumerate(outputs):
        prompt_len = inputs["input_ids"][i].shape[0]
        generated_ids = output[prompt_len:]
        text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        responses.append(text)
    
    return responses
```

---

## Training Timeline

| Phase | Duration | Hardware | Dataset | Goal |
|-------|----------|----------|---------|------|
| Phase 1: Pre-training | 2 weeks | 8×H100 | RedPajama + Buddhi seeds | Base language understanding |
| Phase 2: Domain FT | 1 week | 8×H100 | Domain-specific logs | Finance, sports, politics tuning |
| Phase 3: Instruction | 3 days | 4×H100 | Synthetic instructions | Follow agent reasoning format |
| Phase 4: RLHF (optional) | 1 week | 4×H100 | Human preference data | Align with human judgments |

---

## Evaluation Metrics

### Pre-training Evaluation
- Perplexity on held-out test set
- Next-token accuracy on agent dialogue patterns

### Fine-tuning Evaluation
- Action prediction accuracy (does agent choose correct action?)
- Persona consistency (does output match agent profile?)
- JSON validity rate (for structured outputs)

### Integration Evaluation
- End-to-end simulation quality (human evaluation)
- Response latency (<500ms per agent decision)
- GPU memory usage (<20GB for 2B model)

---

## Conclusion

This blueprint provides a complete path from MiroFish/Buddhi setup through custom transformer training and deployment. The 2B parameter model with Buddhi-specific modifications (persona embeddings, memory compression, GraphRAG reasoning) is optimized for multi-agent social simulation tasks while maintaining efficient inference for real-time applications.

Key advantages over external API:
1. **Cost**: No per-token API costs after initial training
2. **Latency**: Local inference <500ms vs API round-trip
3. **Customization**: Persona conditioning built into architecture
4. **Privacy**: All data stays on-premises
5. **Control**: Full control over model behavior and updates
