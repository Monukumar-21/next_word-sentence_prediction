from __future__ import annotations

from typing import Any

from src.inference.generator import NextWordGenerator


class PredictionService:
    def __init__(self, model_dir: str, tokenizer_path: str, preferred_device: str = "auto") -> None:
        self.generator = NextWordGenerator(
            model_dir=model_dir,
            tokenizer_path=tokenizer_path,
            preferred_device=preferred_device,
        )

    def load(self) -> None:
        self.generator.load()

    @property
    def available_models(self) -> list[str]:
        return self.generator.available_models

    def health(self) -> dict[str, Any]:
        return {
            "loaded_models": self.available_models,
            "model_count": len(self.available_models),
            "device": str(self.generator.device),
        }

    def predict(self, text: str, model: str, max_words: int, temperature: float) -> dict[str, Any]:
        return self.generator.generate(
            seed_text=text,
            model_type=model,
            max_words=max_words,
            temperature=temperature,
        )
