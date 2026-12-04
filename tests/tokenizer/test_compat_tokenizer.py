"""A checkpoint whose tokenizer is repo code (Qwen4-35B-A3B: tokenization_qwen4.py, loaded with
trust_remote_code) is served from the standard tokenizer in its tokenizer-compat/ folder: no code
from the checkpoint runs, and nothing is asked on the server's terminal."""

from __future__ import annotations

import builtins
import json

import pytest

tokenizers = pytest.importorskip("tokenizers")

from freetoken.utils.hf import COMPAT_TOKENIZER_DIR, load_tokenizer  # noqa: E402

VOCAB = {"<unk>": 0, "hello": 1, "world": 2, "<|im_start|>": 3, "<|im_end|>": 4, "user": 5}
TEMPLATE = "{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} <|im_end|>{% endfor %}"


def _checkpoint(tmp_path, *, compat: bool):
    """The layout of the released repo: a tokenizer_config.json that names a class kept in a .py
    next to it, and (``compat``) the same vocabulary as a tokenizer.json one folder down."""
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "Qwen4Tokenizer",
        "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]},
    }))
    (tmp_path / "tokenization_qwen4.py").write_text("raise RuntimeError('checkpoint code must not run')\n")
    if compat:
        folder = tmp_path / COMPAT_TOKENIZER_DIR
        folder.mkdir()
        tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(VOCAB, unk_token="<unk>"))
        tok.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
        tok.save(str(folder / "tokenizer.json"))
        (folder / "tokenizer_config.json").write_text(json.dumps({
            "tokenizer_class": "TokenizersBackend", "eos_token": "<|im_end|>", "unk_token": "<unk>",
        }))
        (folder / "chat_template.jinja").write_text(TEMPLATE)
    return str(tmp_path)


@pytest.fixture
def no_prompt(monkeypatch):
    def refuse(*_a, **_k):
        raise AssertionError("the loader asked on the terminal")

    monkeypatch.setattr(builtins, "input", refuse)


def test_the_compat_folder_is_read_instead_of_the_repo_code(tmp_path, no_prompt):
    tok = load_tokenizer(_checkpoint(tmp_path, compat=True))
    assert tok.encode("hello world", add_special_tokens=False) == [1, 2]
    ids = tok.apply_chat_template([{"role": "user", "content": "hello"}], tokenize=True)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    assert list(ids) == [3, 5, 1, 4]  # the Jinja template next to the standard tokenizer


def test_without_a_compat_folder_the_first_error_is_the_one_shown(tmp_path, no_prompt):
    with pytest.raises(ValueError, match="trust_remote_code"):
        load_tokenizer(_checkpoint(tmp_path, compat=False))
