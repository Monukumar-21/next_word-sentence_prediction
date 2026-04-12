from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    def __init__(self, inputs: np.ndarray, targets: np.ndarray) -> None:
        self.inputs = inputs.astype(np.int64)
        self.targets = targets.astype(np.int64)

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor(self.inputs[index], dtype=torch.long)
        y = torch.tensor(self.targets[index], dtype=torch.long)
        return x, y


def load_processed_datasets(npz_path: str | Path) -> tuple[SequenceDataset, SequenceDataset]:
    data = np.load(npz_path)
    train_dataset = SequenceDataset(data["train_inputs"], data["train_targets"])
    val_dataset = SequenceDataset(data["val_inputs"], data["val_targets"])
    return train_dataset, val_dataset
