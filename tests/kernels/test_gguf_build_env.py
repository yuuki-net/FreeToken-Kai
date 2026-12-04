"""The GGUF extension's host compiler is its own build's: CXX / CC do not stay set for the
flashinfer ops the process builds afterwards (flashinfer's JIT reads CXX)."""

import os

import pytest

from freetoken.kernel import gguf


@pytest.fixture
def fresh_module(monkeypatch):
    gguf._module.cache_clear()
    monkeypatch.setattr(gguf, "_host_compiler", lambda: "clang++")
    monkeypatch.setattr(gguf, "_build_directory", lambda: "/nonexistent")
    yield
    gguf._module.cache_clear()


def _patch_load(monkeypatch, fn):
    import torch.utils.cpp_extension as ext

    monkeypatch.setattr(ext, "load", fn)


def test_the_build_sees_the_host_compiler_and_the_process_does_not_keep_it(fresh_module, monkeypatch):
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setenv("CC", "my-cc")
    seen = {}

    def load(**kwargs):
        seen["CXX"] = os.environ.get("CXX")
        seen["CC"] = os.environ.get("CC")
        seen["ccbin"] = kwargs["extra_cuda_cflags"][-1]
        return object()

    _patch_load(monkeypatch, load)
    gguf._module()
    assert "clang++" in seen["CXX"] and "clang" in seen["CC"]
    assert seen["ccbin"] == seen["CXX"]
    assert "CXX" not in os.environ
    assert os.environ["CC"] == "my-cc"


def test_a_failed_build_restores_them_too(fresh_module, monkeypatch):
    monkeypatch.setenv("CXX", "my-cxx")
    monkeypatch.delenv("CC", raising=False)

    def load(**kwargs):
        raise RuntimeError("build failed")

    _patch_load(monkeypatch, load)
    with pytest.raises(RuntimeError):
        gguf._module()
    assert os.environ["CXX"] == "my-cxx"
    assert "CC" not in os.environ
