"""Test the tokenizer configuration shared by the local embedding backends."""

from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers

from pyseekdb.utils.embedding_functions._tokenizer import load_tokenizer


def test_load_tokenizer_pads_and_truncates_at_the_requested_length(tmp_path: Path) -> None:
    path = tmp_path / "tokenizer.json"
    unknown = "[UNK]"
    model = models.WordLevel({"[PAD]": 0, unknown: 1, "one": 2, "two": 3, "three": 4}, unk_token=unknown)
    original = Tokenizer(model)
    original.pre_tokenizer = pre_tokenizers.Whitespace()
    original.save(str(path))

    tokenizer = load_tokenizer(path, max_length=4)

    padded = tokenizer.encode("one two")
    assert padded.ids == [2, 3, 0, 0]
    assert padded.attention_mask == [1, 1, 0, 0]

    truncated = tokenizer.encode("one two three one two")
    assert truncated.ids == [2, 3, 4, 2]
    assert truncated.attention_mask == [1, 1, 1, 1]
