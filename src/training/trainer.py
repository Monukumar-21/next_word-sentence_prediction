from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_

from src.training.callbacks import EarlyStopping, ModelCheckpoint
from src.training.metrics import perplexity_from_loss, top_k_accuracy
from src.utils.io import write_json
from src.utils.logger import get_logger


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        model_type: str,
        training_config: Any,
        model_config: Any,
        vocab_size: int,
        seq_length: int,
        tokenizer_path: str,
        checkpoint_dir: str = "models/checkpoints",
    ) -> None:
        self.model = model
        self.model_type = model_type
        self.config = training_config
        self.model_config = model_config
        self.vocab_size = vocab_size
        self.seq_length = seq_length
        self.tokenizer_path = tokenizer_path
        self.logger = get_logger(f"Trainer[{model_type}]")

        use_cuda = bool(training_config.use_gpu and torch.cuda.is_available())
        self.device = torch.device("cuda" if use_cuda else "cpu")
        self.model.to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
        )

        self.use_amp = bool(training_config.use_amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.early_stopping = EarlyStopping(patience=training_config.early_stopping_patience)
        self.checkpoint = ModelCheckpoint(directory=checkpoint_dir, model_type=model_type)

    def _autocast_context(self):
        if self.device.type == "cuda":
            return torch.autocast(device_type="cuda", enabled=self.use_amp)
        return torch.autocast(device_type="cpu", enabled=False)

    def train_epoch(self, dataloader: torch.utils.data.DataLoader) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_top1 = 0.0
        total_top5 = 0.0

        for features, targets in dataloader:
            features = features.to(self.device)
            targets = targets.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)

            with self._autocast_context():
                logits = self.model(features)
                loss = self.criterion(logits, targets)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            clip_grad_norm_(self.model.parameters(), self.config.gradient_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            total_top1 += top_k_accuracy(logits.detach(), targets.detach(), k=1)
            total_top5 += top_k_accuracy(logits.detach(), targets.detach(), k=5)

        batch_count = max(1, len(dataloader))
        avg_loss = total_loss / batch_count
        return {
            "loss": avg_loss,
            "perplexity": perplexity_from_loss(avg_loss),
            "top1": total_top1 / batch_count,
            "top5": total_top5 / batch_count,
        }

    @torch.no_grad()
    def validate_epoch(self, dataloader: torch.utils.data.DataLoader) -> dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_top1 = 0.0
        total_top5 = 0.0

        for features, targets in dataloader:
            features = features.to(self.device)
            targets = targets.to(self.device)
            logits = self.model(features)
            loss = self.criterion(logits, targets)

            total_loss += loss.item()
            total_top1 += top_k_accuracy(logits, targets, k=1)
            total_top5 += top_k_accuracy(logits, targets, k=5)

        batch_count = max(1, len(dataloader))
        avg_loss = total_loss / batch_count
        return {
            "loss": avg_loss,
            "perplexity": perplexity_from_loss(avg_loss),
            "top1": total_top1 / batch_count,
            "top5": total_top5 / batch_count,
        }

    def fit(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
    ) -> list[dict[str, float | int]]:
        history: list[dict[str, float | int]] = []

        for epoch in range(1, self.config.epochs + 1):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.validate_epoch(val_loader)

            row = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_perplexity": train_metrics["perplexity"],
                "train_top1": train_metrics["top1"],
                "train_top5": train_metrics["top5"],
                "val_loss": val_metrics["loss"],
                "val_perplexity": val_metrics["perplexity"],
                "val_top1": val_metrics["top1"],
                "val_top5": val_metrics["top5"],
            }
            history.append(row)

            self.logger.info(
                "epoch=%s train_loss=%.4f val_loss=%.4f train_ppl=%.4f val_ppl=%.4f",
                epoch,
                row["train_loss"],
                row["val_loss"],
                row["train_perplexity"],
                row["val_perplexity"],
            )

            self.checkpoint.step(
                metric_value=row["val_loss"],
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                metadata={
                    "model_type": self.model_type,
                    "model_config": vars(self.model_config),
                    "vocab_size": self.vocab_size,
                    "seq_length": self.seq_length,
                    "tokenizer_path": self.tokenizer_path,
                },
            )

            if self.early_stopping.step(row["val_loss"]):
                self.logger.info("Early stopping triggered at epoch %s", epoch)
                break

        history_path = Path("models/checkpoints") / f"{self.model_type}_history.json"
        write_json(history_path, {"model_type": self.model_type, "history": history})
        return history
