from __future__ import annotations

from src.models.base import BaseLanguageModel
from src.models.gru import GRULanguageModel
from src.models.lstm import LSTMLanguageModel
from src.models.rnn import RNNLanguageModel
from src.utils.config import ModelConfig


MODEL_REGISTRY = {
    "rnn": RNNLanguageModel,
    "lstm": LSTMLanguageModel,
    "gru": GRULanguageModel,
}


def build_model(model_type: str, vocab_size: int, model_config: ModelConfig) -> BaseLanguageModel:
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported model_type={model_type}. Expected one of {list(MODEL_REGISTRY)}")

    model_cls = MODEL_REGISTRY[model_type]
    return model_cls(
        vocab_size=vocab_size,
        embedding_dim=model_config.embedding_dim,
        hidden_dim=model_config.hidden_dim,
        num_layers=model_config.num_layers,
        dropout=model_config.dropout,
    )
