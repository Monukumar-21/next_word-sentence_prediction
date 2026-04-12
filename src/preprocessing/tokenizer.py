from __future__ import annotations

from collections import Counter
from pathlib import Path

from src.utils.io import read_json, write_json


SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]


class WordTokenizer:
    def __init__(self, token_to_id: dict[str, int] | None = None) -> None:
        self.token_to_id: dict[str, int] = token_to_id or {}
        self.id_to_token: dict[int, str] = {idx: token for token, idx in self.token_to_id.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    def fit(self, texts: list[str], min_frequency: int = 1, max_vocab_size: int = 10000) -> None:
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(text.split())

        candidates = [token for token, count in counter.items() if count >= min_frequency]
        candidates.sort(key=lambda token: (-counter[token], token))

        budget = max(0, max_vocab_size - len(SPECIAL_TOKENS))
        selected = candidates[:budget]
        vocabulary = SPECIAL_TOKENS + selected

        self.token_to_id = {token: idx for idx, token in enumerate(vocabulary)}
        self.id_to_token = {idx: token for token, idx in self.token_to_id.items()}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        token_ids = [self.token_to_id.get(token, self.unk_id) for token in text.split()]
        if add_special_tokens:
            return [self.bos_id, *token_ids, self.eos_id]
        return token_ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        tokens: list[str] = []
        for token_id in token_ids:
            token = self.id_to_token.get(token_id, "<unk>")
            if skip_special_tokens and token in SPECIAL_TOKENS:
                continue
            tokens.append(token)
        return " ".join(tokens)

    def save(self, path: str | Path) -> None:
        payload = {
            "token_to_id": self.token_to_id,
            "special_tokens": SPECIAL_TOKENS,
            "vocab_size": self.vocab_size,
        }
        write_json(path, payload)

    @classmethod
    def load(cls, path: str | Path) -> "WordTokenizer":
        payload = read_json(path)
        return cls(token_to_id=payload["token_to_id"])
