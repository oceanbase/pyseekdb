"""Load a Hugging Face tokenizer for the local embedding backends."""

from pathlib import Path
from typing import Any


def load_tokenizer(path: Path, max_length: int) -> Any:
    """Load a tokenizer with fixed-length truncation and padding."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
    if hasattr(tokenizer, "enable_truncation"):
        tokenizer.enable_truncation(max_length=max_length)
        tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=max_length)  # noqa: S106
        return tokenizer

    from tokenizers import Padding, Truncation

    tokenizer.truncation = Truncation(max_length=max_length)
    tokenizer.padding = Padding(pad_id=0, pad_token="[PAD]", length=max_length)  # noqa: S106
    return tokenizer.compile()
