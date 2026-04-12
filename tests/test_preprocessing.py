from __future__ import annotations

from src.preprocessing.sequence_builder import build_sequences, split_train_validation
from src.preprocessing.text_cleaner import clean_text
from src.preprocessing.tokenizer import WordTokenizer


def test_clean_text_normalizes_and_removes_punctuation() -> None:
    cleaned = clean_text("Hello, WORLD!! It's NLP.")
    assert cleaned == "hello world it's nlp"


def test_tokenizer_roundtrip_preserves_known_tokens() -> None:
    tokenizer = WordTokenizer()
    tokenizer.fit(["machine learning", "learning systems"], min_frequency=1, max_vocab_size=50)

    encoded = tokenizer.encode("machine learning", add_special_tokens=True)
    decoded = tokenizer.decode(encoded)
    assert decoded == "machine learning"


def test_sequence_builder_and_split() -> None:
    tokenized = [[2, 10, 11, 12, 3], [2, 20, 21, 22, 3]]
    inputs, targets = build_sequences(tokenized, seq_length=2)
    assert inputs.shape[1] == 2
    assert len(inputs) == len(targets)

    train_x, train_y, val_x, val_y = split_train_validation(
        inputs=inputs,
        targets=targets,
        validation_split=0.25,
        random_seed=7,
    )
    assert len(train_x) + len(val_x) == len(inputs)
    assert len(train_y) + len(val_y) == len(targets)
