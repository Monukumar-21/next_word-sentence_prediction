from __future__ import annotations

import argparse

from src.inference.service import PredictionService
from src.utils.logger import configure_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run next-word inference from CLI.")
    parser.add_argument("--text", type=str, required=True, help="Seed text")
    parser.add_argument("--model", type=str, default="lstm", help="Model type: rnn, lstm, or gru")
    parser.add_argument("--max-words", type=int, default=5, help="How many words to generate")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--model-dir", type=str, default="models/checkpoints")
    parser.add_argument("--tokenizer-path", type=str, default="models/tokenizer.json")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()

    service = PredictionService(
        model_dir=args.model_dir,
        tokenizer_path=args.tokenizer_path,
        preferred_device=args.device,
    )
    service.load()
    output = service.predict(
        text=args.text,
        model=args.model,
        max_words=args.max_words,
        temperature=args.temperature,
    )
    print(output)


if __name__ == "__main__":
    main()
