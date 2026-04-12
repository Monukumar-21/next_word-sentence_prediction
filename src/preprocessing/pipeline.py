from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.preprocessing.sequence_builder import build_sequences, split_train_validation
from src.preprocessing.text_cleaner import clean_text
from src.preprocessing.tokenizer import WordTokenizer
from src.utils.config import ProjectConfig, load_project_config
from src.utils.io import ensure_directory, sha256_file, write_json
from src.utils.logger import configure_logging, get_logger


class DataPipeline:
    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.logger = get_logger(self.__class__.__name__)

    def _load_corpus(self) -> list[str]:
        raw_path = Path(self.config.data.raw_path)
        if not raw_path.exists():
            raise FileNotFoundError(f"Raw corpus not found: {raw_path}")

        lines = [line.strip() for line in raw_path.read_text(encoding="utf-8").splitlines()]
        documents = [line for line in lines if line]
        if not documents:
            raise ValueError("Raw corpus is empty.")
        return documents

    def _version_id(self, raw_hash: str) -> str:
        payload = {
            "raw_hash": raw_hash,
            "seq_length": self.config.data.seq_length,
            "min_frequency": self.config.data.min_frequency,
            "max_vocab_size": self.config.data.max_vocab_size,
        }
        serialized = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def run(self) -> dict[str, int | float | str]:
        corpus = self._load_corpus()
        cleaned = [clean_text(text) for text in corpus]
        cleaned = [text for text in cleaned if text]
        if not cleaned:
            raise ValueError("Corpus became empty after cleaning. Check text normalization rules.")

        tokenizer = WordTokenizer()
        tokenizer.fit(
            cleaned,
            min_frequency=self.config.data.min_frequency,
            max_vocab_size=self.config.data.max_vocab_size,
        )

        tokenized = [tokenizer.encode(text, add_special_tokens=True) for text in cleaned]
        inputs, targets = build_sequences(tokenized, seq_length=self.config.data.seq_length)
        train_inputs, train_targets, val_inputs, val_targets = split_train_validation(
            inputs=inputs,
            targets=targets,
            validation_split=self.config.data.validation_split,
            random_seed=self.config.data.random_seed,
        )

        processed_dir = ensure_directory(self.config.data.processed_dir)
        npz_path = processed_dir / "sequences.npz"
        np.savez(
            npz_path,
            train_inputs=train_inputs,
            train_targets=train_targets,
            val_inputs=val_inputs,
            val_targets=val_targets,
        )

        tokenizer_path = Path("models/tokenizer.json")
        tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(tokenizer_path)

        raw_hash = sha256_file(self.config.data.raw_path)
        metadata = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_version": self._version_id(raw_hash),
            "raw_corpus_path": self.config.data.raw_path,
            "raw_corpus_sha256": raw_hash,
            "num_documents": len(cleaned),
            "num_sequences": int(len(inputs)),
            "vocab_size": tokenizer.vocab_size,
            "seq_length": self.config.data.seq_length,
            "validation_split": self.config.data.validation_split,
            "tokenizer_path": str(tokenizer_path),
            "config_snapshot": self.config.to_dict(),
        }
        write_json(processed_dir / "metadata.json", metadata)

        self.logger.info(
            "Prepared dataset with %s sequences and vocab_size=%s",
            len(inputs),
            tokenizer.vocab_size,
        )

        return {
            "num_documents": len(cleaned),
            "num_sequences": int(len(inputs)),
            "train_samples": int(len(train_inputs)),
            "val_samples": int(len(val_inputs)),
            "vocab_size": tokenizer.vocab_size,
            "seq_length": self.config.data.seq_length,
            "dataset_version": metadata["dataset_version"],
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run text preprocessing pipeline.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config file path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    config = load_project_config(args.config)
    pipeline = DataPipeline(config)
    summary = pipeline.run()
    print(summary)


if __name__ == "__main__":
    main()
