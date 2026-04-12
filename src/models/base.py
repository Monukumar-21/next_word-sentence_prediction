from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn


class BaseLanguageModel(nn.Module, ABC):
    model_type: str = "base"

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_value = dropout

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.recurrent = self._build_recurrent()
        self.output = nn.Linear(hidden_dim, vocab_size)

    @abstractmethod
    def _build_recurrent(self) -> nn.Module:
        raise NotImplementedError

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeddings = self.dropout(self.embedding(input_ids))
        recurrent_output, _ = self.recurrent(embeddings)
        last_state = recurrent_output[:, -1, :]
        return self.output(self.dropout(last_state))
