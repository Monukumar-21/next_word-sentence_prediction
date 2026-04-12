from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_value = float("inf")
        self.wait_count = 0

    def step(self, metric_value: float) -> bool:
        improved = metric_value < (self.best_value - self.min_delta)
        if improved:
            self.best_value = metric_value
            self.wait_count = 0
            return False

        self.wait_count += 1
        return self.wait_count >= self.patience


class ModelCheckpoint:
    def __init__(self, directory: str | Path, model_type: str) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.model_type = model_type
        self.best_value = float("inf")
        self.path = self.directory / f"{model_type}_best.pt"

    def step(
        self,
        metric_value: float,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metadata: dict[str, Any],
    ) -> bool:
        if metric_value >= self.best_value:
            return False

        self.best_value = metric_value
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_val_loss": metric_value,
            **metadata,
        }
        torch.save(checkpoint, self.path)
        return True
