from __future__ import annotations

from pathlib import Path

import torch

from src.inference.generator import NextWordGenerator
from src.models.factory import build_model
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.config import ModelConfig


def test_generator_loads_checkpoint_and_generates(tmp_path: Path) -> None:
    tokenizer = WordTokenizer()
    tokenizer.fit(["machine learning systems", "learning systems are useful"], min_frequency=1, max_vocab_size=100)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)

    model_config = ModelConfig(embedding_dim=8, hidden_dim=8, num_layers=1, dropout=0.1)
    model = build_model("lstm", vocab_size=tokenizer.vocab_size, model_config=model_config)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_type": "lstm",
        "model_config": vars(model_config),
        "vocab_size": tokenizer.vocab_size,
        "seq_length": 4,
        "tokenizer_path": str(tokenizer_path),
    }
    torch.save(checkpoint, tmp_path / "lstm_best.pt")

    generator = NextWordGenerator(model_dir=str(tmp_path), tokenizer_path=str(tokenizer_path), preferred_device="cpu")
    generator.load()

    result = generator.generate(
        seed_text="machine learning",
        model_type="lstm",
        max_words=3,
        temperature=1.0,
    )

    assert result["model"] == "lstm"
    assert len(result["next_words"]) <= 3
    assert result["generated_text"].startswith("machine learning")
