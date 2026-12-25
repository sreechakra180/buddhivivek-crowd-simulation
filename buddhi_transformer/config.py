"""Configuration for BuddhiVivek Transformer."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class BuddhiConfig:
    """
    Configuration for BuddhiVivek-2B transformer.

    Architecture: Decoder-only transformer with BuddhiVivek-specific extensions.
    """

    # Core Architecture
    vocab_size: int = 50304
    hidden_size: int = 2048
    intermediate_size: int = 5632  # SwiGLU: 2.75 * hidden_size
    num_hidden_layers: int = 24
    num_attention_heads: int = 32
    num_kv_heads: int = 4  # GQA: 8:1 query-to-KV ratio
    head_dim: Optional[int] = None  # Auto-computed as hidden_size // num_attention_heads

    # Context & Position
    max_position_embeddings: int = 16384
    rope_theta: float = 10000.0
    rope_scaling: Optional[dict] = None  # For extended context

    # Normalization
    rms_norm_eps: float = 1e-6

    # Token IDs
    pad_token_id: int = 0
    eos_token_id: int = 2
    bos_token_id: int = 1

    # BuddhiVivek-Specific Extensions

    # Persona embeddings
    num_emotions: int = 5  # anxious, optimistic, skeptical, neutral, contrarian
    num_cultures: int = 8  # Indian regions
    persona_hidden_size: int = 512  # Size of persona embedding projection

    # Memory compression
    memory_summary_tokens: int = 64  # Number of summary tokens for memory compression
    memory_hidden_size: int = 1024

    # GraphRAG reasoning
    graph_entity_dim: int = 256
    graph_relation_dim: int = 256
    num_entity_types: int = 16
    num_relation_types: int = 32

    # Dropout
    attention_dropout: float = 0.0
    hidden_dropout: float = 0.0

    # Initialization
    initializer_range: float = 0.02

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

        # Validate GQA configuration
        assert self.num_attention_heads % self.num_kv_heads == 0, \
            "num_attention_heads must be divisible by num_kv_heads for GQA"

        # Validate hidden size
        assert self.hidden_size % self.num_attention_heads == 0, \
            "hidden_size must be divisible by num_attention_heads"

    @property
    def num_gqa_groups(self) -> int:
        """Number of GQA groups (query heads per KV head)."""
        return self.num_attention_heads // self.num_kv_heads

    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {
            k: v for k, v in self.__dict__.items() if not k.startswith('_')
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'BuddhiConfig':
        """Create config from dictionary."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def save_pretrained(self, path: str):
        """Save config to JSON file."""
        import json
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_pretrained(cls, path: str) -> 'BuddhiConfig':
        """Load config from JSON file."""
        import json
        with open(path, 'r') as f:
            d = json.load(f)
        return cls.from_dict(d)
