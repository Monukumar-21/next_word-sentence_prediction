from __future__ import annotations

import torch

from src.models.factory import build_model
from src.utils.config import ModelConfig


def test_model_forward_shapes() -> None:
    config = ModelConfig(embedding_dim=16, hidden_dim=32, num_layers=1, dropout=0.1)
    batch_size = 4
    seq_length = 6
    vocab_size = 40
    features = torch.randint(low=0, high=vocab_size, size=(batch_size, seq_length))

    for model_type in ["rnn", "lstm", "gru"]:
        model = build_model(model_type=model_type, vocab_size=vocab_size, model_config=config)
        logits = model(features)
        assert logits.shape == (batch_size, vocab_size)
        assert torch.isfinite(logits).all()
