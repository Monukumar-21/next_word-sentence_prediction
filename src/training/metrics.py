from __future__ import annotations

import math

import torch


def perplexity_from_loss(loss_value: float) -> float:
    return float(math.exp(min(loss_value, 20.0)))


def top_k_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int) -> float:
    top_k = logits.topk(k=min(k, logits.size(-1)), dim=-1).indices
    matches = (top_k == targets.unsqueeze(1)).any(dim=1)
    return matches.float().mean().item()
