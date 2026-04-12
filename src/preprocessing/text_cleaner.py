from __future__ import annotations

import re
import unicodedata


TOKEN_PATTERN = re.compile(r"[a-z0-9']+")


def clean_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text.lower())
    tokens = TOKEN_PATTERN.findall(normalized)
    return " ".join(tokens)
