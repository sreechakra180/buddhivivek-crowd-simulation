"""Smoke test: a tiny, untrained BuddhiVivek transformer. It proves the code runs; it does not predict anything."""
import torch

from buddhi_transformer.config import BuddhiConfig
from buddhi_transformer.model import BuddhiTransformer

torch.manual_seed(0)
config = BuddhiConfig(vocab_size=512, hidden_size=128, intermediate_size=352, num_hidden_layers=2, num_attention_heads=8, num_kv_heads=2, max_position_embeddings=256)
model = BuddhiTransformer(config).eval()
tokens = torch.randint(0, 512, (2, 16))
with torch.no_grad():
    output = model(tokens)
print("Tiny test model (random weights, not trained)")
print(f"  layers            : {config.num_hidden_layers}")
print(f"  parameters        : {sum(p.numel() for p in model.parameters()):,}")
print(f"  input tokens      : {tuple(tokens.shape)}")
print(f"  output logits     : {tuple(output['logits'].shape)}")
print(f"  all values finite : {bool(torch.isfinite(output['logits']).all())}")
full = BuddhiConfig()
print(f"\nPlanned full size: {full.num_hidden_layers} layers, hidden size {full.hidden_size} (never trained)")
