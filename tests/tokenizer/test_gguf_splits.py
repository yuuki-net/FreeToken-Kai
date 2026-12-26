"""The GGUF pre-tokenizer names whose split rules Kai carries itself."""

from __future__ import annotations


def test_inkling2_cuts_digits_words_and_code_like_the_released_tokenizer():
    from tokenizers import Regex, pre_tokenizers

    from freetoken.models.gguf.tokenizer import _CUSTOM_SPLITS, _IGNORE_MERGES_PRE

    split = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(r), behavior="isolated") for r in _CUSTOM_SPLITS["inkling2"]])

    def cut(text):
        return [piece for piece, _ in split.pre_tokenize_str(text)]

    assert cut("12345678") == ["123", "456", "78"]
    assert cut("I'LL don't") == ["I'LL", " don't"]
    assert cut("//a.b/c\n\n  x") == ["//", "a", ".b", "/c", "\n\n", " ", " x"]
    assert "inkling2" in _IGNORE_MERGES_PRE
