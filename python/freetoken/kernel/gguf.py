"""Borrowed llama.cpp GGUF dequant/GEMM CUDA kernels, JIT-compiled on first use.

The ``.cu``/``.cuh`` under ``csrc/gguf/`` are vendored verbatim from sgl-kernel
(``csrc/quantization/gguf/``), which are themselves ports of llama.cpp. We compile
them through ``torch.utils.cpp_extension.load`` (the same toolchain sglang/vllm use)
into a torch-op module and expose the handful of ops the GGUF path needs. This is a
separate, torch-native extension that sits alongside FreeToken's tvm-ffi kernels.

All ops keep the weight in its native GGUF block layout (packed ``uint8`` rows) and
dequantize *inside* the kernel -- no bf16 copy of the weight is ever materialized.
"""

from __future__ import annotations

import functools
import os
import pathlib
import shutil

import torch

_CSRC = pathlib.Path(__file__).parent / "csrc" / "gguf"


def _host_compiler() -> str | None:
    """A host compiler nvcc + libtorch headers accept.

    The system default gcc can be too new for the torch headers (gcc 16 hard-errors),
    and on this toolchain even nvcc+gcc-13 trips a non-conformant ``typename
    decltype`` in ``List_inl.h`` once ``torch::Tensor`` is instantiated -- but nvcc
    with ``clang++`` as host compiles it cleanly. So prefer clang++, then fall back
    to an older gcc. Override with ``FREETOKEN_GGUF_HOST_CXX``.
    """
    override = os.environ.get("FREETOKEN_GGUF_HOST_CXX")
    if override:
        return override
    for cxx in ("clang++", "g++-13", "g++-14", "g++-15"):
        if shutil.which(cxx):
            return cxx
    return None


def _c_compiler_for(cxx: str) -> str:
    base = os.path.basename(cxx)
    if "clang" in base:
        return shutil.which("clang") or "clang"
    cc = base.replace("g++", "gcc")
    return shutil.which(cc) or cc


def _build_directory() -> str:
    """Where the extension is built: torch's default extensions root, in a directory of this
    torch version's own.

    Every venv on a machine shares torch's default ``<root>/py313_cu130/<name>``, and two torch
    versions read its ``lock`` file differently: torch 2.14 holds an OS lock on it and leaves
    the file behind, torch 2.11 takes the file's mere existence for a build in progress and
    waits for it to go, without a word, for ever. So after one run under 2.14, every 2.11 run
    on the machine hung at its first GGUF op (on two RTX 3060s: the published build's Q2_0
    server, in its decode graph capture, twice for 30 minutes). Apart, the versions also stop
    rebuilding each other's objects."""
    from torch.utils.cpp_extension import _get_build_directory

    root = os.path.dirname(_get_build_directory("freetoken_gguf_kernels", verbose=False))
    path = os.path.join(root, "freetoken_gguf_kernels-torch" + torch.__version__.split("+")[0])
    os.makedirs(path, exist_ok=True)
    return path


@functools.cache
def _module():
    from torch.utils.cpp_extension import load

    extra_cuda_cflags = ["-O3", "--expt-relaxed-constexpr"]
    host_cxx = _host_compiler()
    # CXX / CC are this build's alone. Left set, they pick the host compiler of every flashinfer
    # op the process builds afterwards (its JIT reads CXX, and writes it into the op's
    # build.ninja, so an op built under the other compiler is rebuilt): with nvcc 13.3 and
    # clang 21, flashinfer 0.6.18's norm.cu does not compile under clang, and a Qwen4-35B-A3B
    # server with --dense-quant q8_0 died in its decode graph capture on an RTX 2060.
    saved = {name: os.environ.get(name) for name in ("CXX", "CC")}
    if host_cxx is not None:
        # Point both nvcc's host pass (-ccbin) and torch's C++ compile (CXX) at a
        # libtorch/nvcc-compatible compiler. Force (not setdefault): the system
        # default (CXX unset -> g++) can be a gcc too new for the torch headers.
        cxx_path = shutil.which(host_cxx) or host_cxx
        extra_cuda_cflags += ["-ccbin", cxx_path]
        os.environ["CXX"] = cxx_path
        os.environ["CC"] = _c_compiler_for(cxx_path)

    # gguf_kernel.cu carries its own PYBIND11_MODULE (appended at the end), so a
    # plain `load` of the single source compiles + binds the ggml_* ops.
    try:
        return load(
            name="freetoken_gguf_kernels",
            sources=[str(_CSRC / "gguf_kernel.cu")],
            extra_include_paths=[str(_CSRC)],
            extra_cuda_cflags=extra_cuda_cflags,
            build_directory=_build_directory(),
            verbose=True,
        )
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


# ---- thin typed wrappers (signatures mirror sgl_kernel.quantization.gguf) ----


def ggml_dequantize(
    weight: torch.Tensor, quant_type: int, m: int, n: int, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Dequantize a packed GGUF weight ``[m, row_bytes]`` to a dense ``[m, n]`` tensor."""
    return _module().ggml_dequantize(weight, quant_type, m, n, dtype)


def ggml_mul_mat_vec_a8(
    weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int
) -> torch.Tensor:
    """MMVQ: small-batch GEMV with on-the-fly dequant. ``row`` = output features."""
    return _module().ggml_mul_mat_vec_a8(weight, x, quant_type, row)


def ggml_mul_mat_a8(
    weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int
) -> torch.Tensor:
    """MMQ: large-batch quantized matmul. ``row`` = output features."""
    return _module().ggml_mul_mat_a8(weight, x, quant_type, row)


def ggml_mul_mat_a8_splitk(
    weight: torch.Tensor, x: torch.Tensor, quant_type: int, row: int, nsplit: int
) -> torch.Tensor:
    """The dense Q8_0 MMQ split ``nsplit`` ways over K (fp32 partials + one reduce): more blocks
    for the few-row GEMMs of a verify window. ``quant_type`` must be Q8_0."""
    return _module().ggml_mul_mat_a8_splitk(weight, x, quant_type, row, nsplit)


def ggml_moe_a8(
    x: torch.Tensor,
    weight: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    quant_type: int,
    row: int,
    top_k: int,
    tokens: int,
) -> torch.Tensor:
    """MMQ grouped expert matmul over stacked experts ``weight[E, row, *]``."""
    return _module().ggml_moe_a8(
        x, weight, sorted_token_ids, expert_ids, num_tokens_post_padded,
        quant_type, row, top_k, tokens,
    )


def ggml_moe_a8_vec(
    x: torch.Tensor,
    weight: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    quant_type: int,
    row: int,
    tokens: int,
) -> torch.Tensor:
    """MMVQ grouped expert GEMV over stacked experts ``weight[E, row, *]``."""
    return _module().ggml_moe_a8_vec(x, weight, topk_ids, top_k, quant_type, row, tokens)


def ggml_moe_get_block_size(quant_type: int) -> int:
    return _module().ggml_moe_get_block_size(quant_type)


__all__ = [
    "ggml_dequantize",
    "ggml_mul_mat_vec_a8",
    "ggml_mul_mat_a8",
    "ggml_moe_a8",
    "ggml_moe_a8_vec",
    "ggml_moe_get_block_size",
]
