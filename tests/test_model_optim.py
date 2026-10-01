from __future__ import annotations

import torch

from mini_llm.config import ModelConfig
from mini_llm.model import Transformer


def test_basic_dense_transformer_forward_backward() -> None:
    cfg = ModelConfig(vocab_size=256, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128, max_seq_len=64)
    model = Transformer(cfg)
    x = torch.randint(0, 256, (16,))
    y = torch.randint(0, 256, (16,))
    out = model(x, labels=y)
    assert out["logits"].shape == (16, 256)
    out["loss"].backward()
    assert model.tok_embed.weight.grad is not None
