from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    raw_path: str = "data/raw/sample_corpus.txt"
    processed_dir: str = "data/processed"
    seq_length: int = 6
    min_frequency: int = 1
    max_vocab_size: int = 10000
    validation_split: float = 0.2
    random_seed: int = 42


@dataclass
class ModelConfig:
    embedding_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.2


@dataclass
class TrainingConfig:
    batch_size: int = 64
    epochs: int = 15
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    early_stopping_patience: int = 3
    gradient_clip_norm: float = 1.0
    use_gpu: bool = True
    use_amp: bool = True
    num_workers: int = 0


@dataclass
class InferenceConfig:
    default_temperature: float = 1.0
    max_words_default: int = 5
    max_words_limit: int = 20


@dataclass
class ProjectConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    model_types: list[str] = field(default_factory=lambda: ["rnn", "lstm", "gru"])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ProjectConfig":
        return cls(
            data=DataConfig(**payload.get("data", {})),
            model=ModelConfig(**payload.get("model", {})),
            training=TrainingConfig(**payload.get("training", {})),
            inference=InferenceConfig(**payload.get("inference", {})),
            model_types=payload.get("model_types", ["rnn", "lstm", "gru"]),
        )


def load_project_config(config_path: str | None = None) -> ProjectConfig:
    if config_path is None:
        return ProjectConfig()

    path = Path(config_path)
    if not path.exists():
        return ProjectConfig()

    with path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    return ProjectConfig.from_dict(data)


def save_project_config(config: ProjectConfig, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config.to_dict(), stream, sort_keys=False)
