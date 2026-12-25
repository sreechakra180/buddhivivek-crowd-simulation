"""
BuddhiVivek Transformer - Custom 2B parameter transformer for multi-agent social simulation.

Optimized for:
- Agent persona conditioning
- Long-context memory compression
- Knowledge graph reasoning
- Structured JSON output
"""

from buddhi_transformer.config import BuddhiConfig
from buddhi_transformer.model import BuddhiTransformer
from buddhi_transformer.tokenizer import get_tokenizer

__version__ = "1.0.0"
__all__ = [
    "BuddhiConfig",
    "BuddhiTransformer",
    "get_tokenizer",
]
