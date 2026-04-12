from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from src.models.factory import build_model
from src.preprocessing.pipeline import DataPipeline
from src.training.dataset import load_processed_datasets
from src.training.trainer import Trainer
from src.utils.config import load_project_config
from src.utils.io import read_json, write_json
from src.utils.logger import configure_logging, get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train next-word prediction models.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config file path")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "rnn", "lstm", "gru"],
        help="Model to train",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    logger = get_logger("train")

    config = load_project_config(args.config)

    pipeline = DataPipeline(config)
    data_summary = pipeline.run()
    logger.info("Data preprocessing summary: %s", data_summary)

    train_dataset, val_dataset = load_processed_datasets(Path(config.data.processed_dir) / "sequences.npz")
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
    )

    metadata = read_json(Path(config.data.processed_dir) / "metadata.json")
    vocab_size = int(metadata["vocab_size"])
    tokenizer_path = str(metadata["tokenizer_path"])

    selected_models = config.model_types if args.model == "all" else [args.model]
    summary: dict[str, dict[str, float | int]] = {}

    for model_type in selected_models:
        logger.info("Starting training for model_type=%s", model_type)
        model = build_model(model_type=model_type, vocab_size=vocab_size, model_config=config.model)
        trainer = Trainer(
            model=model,
            model_type=model_type,
            training_config=config.training,
            model_config=config.model,
            vocab_size=vocab_size,
            seq_length=config.data.seq_length,
            tokenizer_path=tokenizer_path,
        )

        history = trainer.fit(train_loader=train_loader, val_loader=val_loader)
        best_val_loss = min(row["val_loss"] for row in history)
        summary[model_type] = {
            "epochs_ran": len(history),
            "best_val_loss": float(best_val_loss),
        }

    write_json("models/training_summary.json", summary)
    logger.info("Training complete. Summary=%s", summary)


if __name__ == "__main__":
    main()
