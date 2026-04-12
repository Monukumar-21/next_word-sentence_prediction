from __future__ import annotations

from torch import nn

from src.models.base import BaseLanguageModel


class LSTMLanguageModel(BaseLanguageModel):
    model_type = "lstm"

    def _build_recurrent(self) -> nn.Module:
        recurrent_dropout = self.dropout_value if self.num_layers > 1 else 0.0
        return nn.LSTM(
            input_size=self.embedding_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=recurrent_dropout,
            batch_first=True,
        )
