from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.models.factory import build_model
from src.preprocessing.text_cleaner import clean_text
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.config import ModelConfig
from src.utils.logger import get_logger


class NextWordGenerator:
    def __init__(
        self,
        model_dir: str = "models/checkpoints",
        tokenizer_path: str = "models/tokenizer.json",
        preferred_device: str = "auto",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.tokenizer_path = Path(tokenizer_path)
        self.preferred_device = preferred_device
        self.logger = get_logger(self.__class__.__name__)

        self.device = self._resolve_device()
        self.tokenizer: WordTokenizer | None = None
        self.models: dict[str, dict[str, Any]] = {}

    def _resolve_device(self) -> torch.device:
        if self.preferred_device == "cpu":
            return torch.device("cpu")
        if self.preferred_device == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load(self) -> None:
        if not self.tokenizer_path.exists():
            raise FileNotFoundError(f"Tokenizer not found at {self.tokenizer_path}")
        self.tokenizer = WordTokenizer.load(self.tokenizer_path)

        if not self.model_dir.exists():
            self.logger.warning("Model directory %s does not exist", self.model_dir)
            return

        checkpoint_paths = sorted(self.model_dir.glob("*_best.pt"))
        for checkpoint_path in checkpoint_paths:
            payload = torch.load(checkpoint_path, map_location=self.device)
            model_type = str(payload["model_type"])
            model_config = ModelConfig(**payload["model_config"])
            vocab_size = int(payload["vocab_size"])

            model = build_model(model_type=model_type, vocab_size=vocab_size, model_config=model_config)
            model.load_state_dict(payload["model_state_dict"])
            model.to(self.device)
            model.eval()

            self.models[model_type] = {
                "model": model,
                "seq_length": int(payload["seq_length"]),
                "checkpoint": str(checkpoint_path),
            }

        self.logger.info("Loaded models: %s", sorted(self.models.keys()))

    @property
    def available_models(self) -> list[str]:
        return sorted(self.models.keys())

    def _prepare_context(self, token_ids: list[int], seq_length: int) -> list[int]:
        assert self.tokenizer is not None
        context = token_ids[-seq_length:]
        if len(context) < seq_length:
            pad = [self.tokenizer.pad_id] * (seq_length - len(context))
            context = pad + context
        return context

    def _sample_token(self, logits: torch.Tensor, temperature: float) -> int:
        safe_temperature = max(temperature, 1e-6)
        probabilities = torch.softmax(logits / safe_temperature, dim=-1)
        return int(torch.multinomial(probabilities, num_samples=1).item())

    @torch.no_grad()
    def generate(
        self,
        seed_text: str,
        model_type: str,
        max_words: int,
        temperature: float,
    ) -> dict[str, Any]:
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer is not loaded.")
        if model_type not in self.models:
            raise ValueError(f"model_type={model_type} not loaded. Available={self.available_models}")
        if max_words <= 0:
            raise ValueError("max_words must be greater than zero.")

        cleaned_seed = clean_text(seed_text)
        if not cleaned_seed:
            raise ValueError("Input text became empty after cleaning.")

        model_info = self.models[model_type]
        model = model_info["model"]
        seq_length = int(model_info["seq_length"])

        seed_ids = self.tokenizer.encode(cleaned_seed, add_special_tokens=False)
        if not seed_ids:
            seed_ids = [self.tokenizer.unk_id]

        generated_ids: list[int] = []
        context_ids = seed_ids.copy()

        for _ in range(max_words):
            model_input = self._prepare_context(context_ids, seq_length)
            input_tensor = torch.tensor([model_input], dtype=torch.long, device=self.device)
            logits = model(input_tensor)[0]
            next_token_id = self._sample_token(logits, temperature=temperature)

            if next_token_id in {self.tokenizer.pad_id, self.tokenizer.bos_id}:
                continue
            if next_token_id == self.tokenizer.eos_id:
                break

            generated_ids.append(next_token_id)
            context_ids.append(next_token_id)

        next_words = self.tokenizer.decode(generated_ids).split()
        generated_text = cleaned_seed
        if next_words:
            generated_text = f"{cleaned_seed} {' '.join(next_words)}"

        return {
            "model": model_type,
            "seed_text": cleaned_seed,
            "next_words": next_words,
            "generated_text": generated_text,
            "device": str(self.device),
        }
