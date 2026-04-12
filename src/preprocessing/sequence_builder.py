from __future__ import annotations

import numpy as np


def build_sequences(tokenized_documents: list[list[int]], seq_length: int) -> tuple[np.ndarray, np.ndarray]:
    inputs: list[list[int]] = []
    targets: list[int] = []

    for document_ids in tokenized_documents:
        if len(document_ids) <= seq_length:
            continue

        for index in range(len(document_ids) - seq_length):
            inputs.append(document_ids[index : index + seq_length])
            targets.append(document_ids[index + seq_length])

    if not inputs:
        raise ValueError("No sequences were generated. Increase corpus size or decrease seq_length.")

    return np.asarray(inputs, dtype=np.int64), np.asarray(targets, dtype=np.int64)


def split_train_validation(
    inputs: np.ndarray,
    targets: np.ndarray,
    validation_split: float,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(inputs) != len(targets):
        raise ValueError("Inputs and targets must have the same length.")

    sample_count = len(inputs)
    indices = np.arange(sample_count)
    rng = np.random.default_rng(random_seed)
    rng.shuffle(indices)

    if sample_count <= 1:
        return inputs, targets, inputs.copy(), targets.copy()

    val_count = max(1, int(sample_count * validation_split))
    train_indices = indices[val_count:]
    val_indices = indices[:val_count]

    return inputs[train_indices], targets[train_indices], inputs[val_indices], targets[val_indices]
