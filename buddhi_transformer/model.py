"""Buddhi Transformer Model Implementation."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union

from buddhi_transformer.config import BuddhiConfig


# ============================================================================
# Normalization Layers
# ============================================================================

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: (..., hidden_size)
        Returns:
            normalized: (..., hidden_size)
        """
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        return self.weight.float() * hidden_states


# ============================================================================
# Positional Embeddings
# ============================================================================

class RotaryEmbedding(nn.Module):
    """Rotary Positional Embeddings (RoPE)."""

    def __init__(
        self,
        dim: int,
        max_position: int = 16384,
        theta: float = 10000.0,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.dim = dim
        self.max_position = max_position

        # Compute inverse frequencies
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Cache for cos/sin tables
        self._cos_cache: Optional[torch.Tensor] = None
        self._sin_cache: Optional[torch.Tensor] = None

    def _update_cache(self, max_len: int, device: torch.device):
        """Precompute cos/sin cache for efficiency."""
        if self._cos_cache is not None and self._cos_cache.shape[0] >= max_len:
            return

        t = torch.arange(max_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)

        self._cos_cache = emb.cos().to(device)
        self._sin_cache = emb.sin().to(device)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, heads, seq_len, head_dim)
            position_ids: (batch, seq_len) or None
        Returns:
            cos, sin: (1, 1, seq_len, 2*dim)
        """
        batch_size, _, seq_len, _ = x.shape
        device = x.device

        self._update_cache(seq_len, device)

        if position_ids is None:
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)

        # Gather cos/sin for positions
        cos = self._cos_cache[position_ids].unsqueeze(1)  # (batch, 1, seq, 2*dim)
        sin = self._sin_cache[position_ids].unsqueeze(1)

        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary positional embeddings to queries and keys."""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# ============================================================================
# Persona Embeddings
# ============================================================================

class PersonaEmbedding(nn.Module):
    """
    Embed agent persona traits into continuous vectors.

    Concatenates embeddings for:
    - Political lean (continuous -1.0 to 1.0)
    - Emotion bias (categorical: 5 types)
    - Culture (categorical: 8 Indian regions)
    - Age (normalized 0-1)
    """

    def __init__(self, config: BuddhiConfig):
        super().__init__()
        self.config = config

        # Individual trait embeddings
        self.lean_embedding = nn.Linear(1, config.persona_hidden_size // 4)
        self.emotion_embedding = nn.Embedding(config.num_emotions, config.persona_hidden_size // 4)
        self.culture_embedding = nn.Embedding(config.num_cultures, config.persona_hidden_size // 4)
        self.age_embedding = nn.Linear(1, config.persona_hidden_size // 4)

        # Projection to hidden size
        self.projection = nn.Linear(config.persona_hidden_size, config.hidden_size)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout)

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
        return self.dropout(self.norm(projected))


# ============================================================================
# Attention Mechanisms
# ============================================================================

class GroupedQueryAttention(nn.Module):
    """
    Grouped-Query Attention (GQA).

    Uses 32 query heads and 4 KV heads (8:1 ratio) for efficiency.
    """

    def __init__(self, config: BuddhiConfig, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.num_gqa_groups = config.num_gqa_groups

        # Projections
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.k_proj = nn.Linear(config.hidden_size, config.num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(config.hidden_size, config.num_kv_heads * self.head_dim)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size)

        # RoPE
        self.rotary_emb = RotaryEmbedding(
            self.head_dim,
            config.max_position_embeddings,
            config.rope_theta,
        )

        # Dropout
        self.attn_dropout = nn.Dropout(config.attention_dropout)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        """Repeat KV heads for GQA."""
        batch_size, _, seq_len, _ = x.shape
        x = x.view(batch_size, self.num_kv_heads, 1, seq_len, self.head_dim)
        x = x.expand(-1, -1, self.num_gqa_groups, -1, -1).reshape(
            batch_size, self.num_heads, seq_len, self.head_dim
        )
        return x

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Args:
            hidden_states: (batch, seq_len, hidden_size)
            attention_mask: (batch, 1, seq_len, seq_len) or None
            position_ids: (batch, seq_len) or None
            use_cache: Return KV cache
            past_key_value: Previous (k, v) cache

        Returns:
            output: (batch, seq_len, hidden_size)
            cache: (k, v) or None
        """
        batch_size, seq_len, _ = hidden_states.shape

        # Project Q, K, V
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE
        cos, sin = self.rotary_emb(q, position_ids)
        q, k = apply_rope(q, k, cos, sin)

        # Handle KV cache
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        # Repeat KV for GQA
        k = self._repeat_kv(k)
        v = self._repeat_kv(v)

        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        if attention_mask is not None:
            scores = scores + attention_mask

        attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_weights = self.attn_dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)

        # Output projection
        output = self.o_proj(attn_output)

        # Cache
        cache = (k, v) if use_cache else None

        return output, cache


# ============================================================================
# Feed-Forward Networks
# ============================================================================

class SwiGLUFFN(nn.Module):
    """
    SwiGLU Feed-Forward Network.

    FFN(x) = down_proj(SiLU(gate_proj(x)) * up_proj(x))
    """

    def __init__(self, config: BuddhiConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.act(self.gate_proj(x))
        up = self.up_proj(x)
        output = gate * up
        output = self.down_proj(output)
        return self.dropout(output)


class GraphRAGReasoning(nn.Module):
    """
    GraphRAG-enhanced reasoning module.

    Extends SwiGLU FFN with entity/relation awareness for knowledge graph traversal.
    """

    def __init__(self, config: BuddhiConfig):
        super().__init__()
        self.config = config

        # Standard SwiGLU path
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size)

        # Graph reasoning path
        self.entity_proj = nn.Linear(config.hidden_size, config.intermediate_size // 4)
        self.relation_proj = nn.Linear(config.hidden_size, config.intermediate_size // 4)

        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(
        self,
        x: torch.Tensor,
        graph_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, hidden_size)
            graph_context: (batch, num_entities, hidden_size) or None

        Returns:
            output: (batch, seq_len, hidden_size)
        """
        # Standard SwiGLU
        gate = self.act(self.gate_proj(x))
        up = self.up_proj(x)

        # Graph-enhanced path
        if graph_context is not None:
            # Pool graph entities
            entity_emb = self.entity_proj(graph_context.mean(dim=1))  # (batch, hidden_size // 4)
            relation_emb = self.relation_proj(graph_context.mean(dim=1))

            # Project to intermediate size and broadcast
            graph_bias = torch.cat([entity_emb, relation_emb], dim=-1)  # (batch, hidden_size // 2)
            graph_bias = F.pad(graph_bias, (0, self.config.intermediate_size - graph_bias.shape[-1]))
            up = up + graph_bias.unsqueeze(1)

        output = gate * up
        output = self.down_proj(output)
        return self.dropout(output)


# ============================================================================
# Memory Compression
# ============================================================================

class MemoryCompressionHead(nn.Module):
    """
    Compress long agent memory sequences into fixed-size summaries.

    Uses learnable summary tokens that attend to the full sequence.
    """

    def __init__(self, config: BuddhiConfig):
        super().__init__()
        self.config = config
        self.num_summary_tokens = config.memory_summary_tokens

        # Learnable summary tokens
        self.summary_tokens = nn.Parameter(
            torch.randn(1, config.memory_summary_tokens, config.hidden_size)
        )

        # Attention over memory
        self.query = nn.Linear(config.hidden_size, config.hidden_size)
        self.key = nn.Linear(config.hidden_size, config.hidden_size)
        self.value = nn.Linear(config.hidden_size, config.hidden_size)

        # Output
        self.output_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, memory_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            memory_states: (batch, seq_len, hidden_size)

        Returns:
            compressed: (batch, num_summary_tokens, hidden_size)
        """
        batch_size = memory_states.shape[0]

        # Expand summary tokens
        summary = self.summary_tokens.expand(batch_size, -1, -1)

        # Attention over memory
        q = self.query(summary)
        k = self.key(memory_states)
        v = self.value(memory_states)

        scale = 1.0 / math.sqrt(memory_states.shape[-1])
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = F.softmax(scores, dim=-1)

        compressed = torch.matmul(attn, v)
        compressed = self.output_proj(compressed)

        return self.dropout(self.norm(compressed))


# ============================================================================
# Transformer Block
# ============================================================================

class TransformerBlock(nn.Module):
    """Single transformer block with pre-norm architecture."""

    def __init__(self, config: BuddhiConfig, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx

        self.attn = GroupedQueryAttention(config, layer_idx)
        self.ffn = SwiGLUFFN(config)

        # Optional GraphRAG reasoning for deeper layers
        if layer_idx >= config.num_hidden_layers // 2:
            self.graph_ffn = GraphRAGReasoning(config)
        else:
            self.graph_ffn = None

        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        graph_context: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        # Pre-norm attention
        normed = self.attn_norm(hidden_states)
        attn_out, cache = self.attn(
            normed,
            attention_mask,
            position_ids,
            use_cache,
            past_key_value,
        )
        hidden_states = hidden_states + attn_out

        # Pre-norm FFN
        normed = self.ffn_norm(hidden_states)
        if self.graph_ffn is not None and graph_context is not None:
            ffn_out = self.graph_ffn(normed, graph_context)
        else:
            ffn_out = self.ffn(normed)
        hidden_states = hidden_states + ffn_out

        return hidden_states, cache


# ============================================================================
# Buddhi Transformer
# ============================================================================

class BuddhiTransformer(nn.Module):
    """
    Buddhi-2B: A 2B parameter decoder-only transformer optimized for
    multi-agent social simulation tasks.

    Features:
    - Grouped-Query Attention for efficient inference
    - Persona embeddings for agent conditioning
    - Memory compression for long-context summarization
    - GraphRAG reasoning for knowledge graph traversal
    """

    def __init__(self, config: BuddhiConfig):
        super().__init__()
        self.config = config

        # Token embeddings
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)

        # Persona embeddings
        self.persona_embedding = PersonaEmbedding(config)

        # Transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(config, i) for i in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

        # Memory compression head
        self.memory_compression = MemoryCompressionHead(config)

        # Output head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights with normal distribution."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, std=self.config.initializer_range)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, std=self.config.initializer_range)

    def forward(
        self,
        input_ids: torch.Tensor,
        persona_features: Optional[Dict[str, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        graph_context: Optional[torch.Tensor] = None,
        return_memory_state: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for Buddhi transformer.

        Args:
            input_ids: (batch, seq_len) - token IDs
            persona_features: Dict with agent persona data
            attention_mask: (batch, 1, seq_len, seq_len) - causal mask
            position_ids: (batch, seq_len) - positions
            use_cache: Return KV cache for generation
            past_key_values: Previous KV cache
            graph_context: (batch, num_entities, hidden_size) for GraphRAG
            return_memory_state: Return compressed memory representation

        Returns:
            Dict with logits, (optional) past_key_values, (optional) memory_state
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Token embeddings
        hidden = self.token_embedding(input_ids)

        # Add persona embeddings if provided
        if persona_features is not None:
            persona_emb = self.persona_embedding(persona_features)
            hidden = hidden + persona_emb.unsqueeze(1)

        # Generate position IDs if not provided
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)

        # Create causal attention mask if not provided
        if attention_mask is None:
            # Causal mask: can only attend to previous positions
            causal_mask = torch.triu(
                torch.ones((seq_len, seq_len), device=device, dtype=torch.bool),
                diagonal=1
            )
            attention_mask = torch.where(
                causal_mask,
                torch.finfo(hidden.dtype).min,
                0.0
            ).unsqueeze(0).unsqueeze(0)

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
                graph_context,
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
            result["memory_state"] = self.memory_compression(hidden)

        return result

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        persona_features: Optional[Dict[str, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        repetition_penalty: float = 1.1,
    ) -> torch.Tensor:
        """
        Autoregressive generation with persona conditioning.

        Args:
            input_ids: (batch, seq_len) - prompt tokens
            persona_features: Agent persona for conditioning
            attention_mask: Optional attention mask
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling (optional)
            pad_token_id: Padding token ID
            eos_token_id: End-of-sequence token ID
            repetition_penalty: Penalty for repeated tokens

        Returns:
            (batch, seq_len + new_tokens) - generated sequence
        """
        self.eval()

        pad_token_id = pad_token_id or self.config.pad_token_id
        eos_token_id = eos_token_id or self.config.eos_token_id

        generated = input_ids.clone()
        past_key_values = None

        # Track generated tokens for repetition penalty
        generated_token_ids = set()

        for _ in range(max_new_tokens):
            # Forward pass
            outputs = self.forward(
                generated,
                persona_features=persona_features,
                attention_mask=attention_mask,
                use_cache=True,
                past_key_values=past_key_values,
            )

            # Get next token logits
            next_logits = outputs["logits"][:, -1, :]  # (batch, vocab)
            past_key_values = outputs.get("past_key_values")

            # Apply temperature
            next_logits = next_logits / temperature

            # Apply repetition penalty
            if repetition_penalty != 1.0:
                for i in range(next_logits.shape[0]):
                    for token_id in generated_token_ids:
                        if next_logits[i, token_id] < 0:
                            next_logits[i, token_id] *= repetition_penalty
                        else:
                            next_logits[i, token_id] /= repetition_penalty

            # Top-k filtering
            if top_k is not None:
                indices_to_remove = next_logits < torch.topk(next_logits, top_k)[0][..., -1, None]
                next_logits[indices_to_remove] = float('-inf')

            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_probs, sorted_indices = torch.sort(next_logits, dim=-1, descending=True)
                cum_probs = torch.cumsum(torch.softmax(sorted_probs, dim=-1), dim=-1)

                nucleus_mask = cum_probs <= top_p
                nucleus_mask[..., 1:] = nucleus_mask[..., :-1].clone()
                nucleus_mask[..., 0] = True

                filtered_logits = torch.full_like(next_logits, float('-inf'))
                filtered_logits.scatter_(
                    1,
                    sorted_indices,
                    sorted_probs.where(nucleus_mask, torch.tensor(float('-inf'), device=next_logits.device))
                )
                next_logits = filtered_logits

            # Sample
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Check for EOS
            if (next_token == eos_token_id).all():
                break

            # Track generated token
            for i in range(next_token.shape[0]):
                generated_token_ids.add(next_token[i].item())

            # Append to generated
            generated = torch.cat([generated, next_token], dim=-1)

        return generated

    def save_pretrained(self, path: str):
        """Save model weights and config."""
        import os
        os.makedirs(path, exist_ok=True)
        torch.save(self.state_dict(), f"{path}/pytorch_model.bin")
        self.config.save_pretrained(f"{path}/config.json")

    @classmethod
    def from_pretrained(cls, path: str, device: Optional[torch.device] = None) -> 'BuddhiTransformer':
        """Load model from pretrained weights."""
        config = BuddhiConfig.from_pretrained(f"{path}/config.json")
        model = cls(config)

        state_dict = torch.load(f"{path}/pytorch_model.bin", map_location='cpu', weights_only=True)
        model.load_state_dict(state_dict)

        if device is not None:
            model = model.to(device)

        return model
