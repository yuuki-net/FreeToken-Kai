from __future__ import annotations

import ctypes
import functools
import os
from contextlib import contextmanager
from typing import TYPE_CHECKING

from .logger import init_logger

if TYPE_CHECKING:
    import torch

logger = init_logger(__name__)

_FLOAT_DTYPE_ALIASES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}


def float_dtype_name(name: str) -> str:
    """The lowercase full torch name for fp32 / fp16 / bf16; any other name is only lowercased."""
    name = name.lower()
    return _FLOAT_DTYPE_ALIASES.get(name, name)


def clear_cuda_error() -> None:
    """Drop the error a refused CUDA call left in this thread's error slot.

    Only ``cudaGetLastError`` resets that slot. ``cudaDeviceSynchronize`` -- what
    ``torch.cuda.synchronize()`` calls -- returns success for a non-sticky error and leaves it
    standing, so whatever touches CUDA next reports it instead, with the real culprit nowhere
    in the traceback. Two callers need this and both were found the hard way: a refused
    ``cudaHostRegister`` surfacing as "CUDA error: invalid argument" out of a 48 KB
    ``torch.full`` in ``OffloadMoeCache``, and a tile Triton refuses to load surfacing out of
    a tensor destructor as ``terminate called after throwing c10::AcceleratorError``.

    ``torch._C._cudart`` binds neither call, so go through libcudart (torch dlopens it
    RTLD_GLOBAL, so the symbol resolves by name) and fall back to spending the error on a
    throwaway launch, which clears the slot the same way -- by raising.
    """
    import torch

    if os.name == "posix":
        try:
            ctypes.CDLL(None).cudaGetLastError()
            return
        except (OSError, AttributeError):
            pass
    try:
        torch.empty(1, dtype=torch.int32, device="cuda").fill_(0)
    except RuntimeError:
        pass  # the launch check consumed it, which is the point


@contextmanager
def torch_dtype(dtype: torch.dtype):
    import torch  # real import when used

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)


def nvtx_annotate(name: str, layer_id_field: str | None = None):
    import torch.cuda.nvtx as nvtx

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(self, *args, **kwargs):
            display_name = name
            if layer_id_field and hasattr(self, layer_id_field):
                display_name = name.format(getattr(self, layer_id_field))
            with nvtx.range(display_name):
                return fn(self, *args, **kwargs)

        return wrapper

    return decorator


# a few per process, as vLLM does: a stream per layer only floods the profile
_aux_streams: dict[int, torch.cuda.Stream] = {}


def aux_stream(index: int = 0) -> torch.cuda.Stream:
    """Auxiliary CUDA stream ``index`` of the process, created on first use; ``aux_stream()`` is ``aux_stream(0)``.

    Branches that must run beside each other take different indices.
    """
    import torch

    stream = _aux_streams.get(index)
    if stream is None:
        stream = _aux_streams[index] = torch.cuda.Stream()
        _warm_blas_workspace(stream)
    return stream


def _warm_blas_workspace(stream: torch.cuda.Stream) -> None:
    """Kai: make ``stream``'s cuBLAS workspace now, outside any CUDA graph.

    torch keeps one cuBLAS workspace per (handle, stream) and makes it at the stream's first GEMM. For an aux stream
    that first GEMM is inside the first graph capture (``maybe_run_parallel`` only goes parallel while capturing), so
    the workspace (8 MiB) lands in that graph's private pool as a 20 MiB segment nothing else can use: measured +22 MiB
    of graph memory per process at Flash-Next widths, independent of the layer count. Under ``--pp-size`` that is VRAM
    the boot-time prefill chunk is solved against, so the chunk narrows (guides/88 §7.8). Made here, the workspace is an
    ordinary allocation, counted with the weights before the expert cache is sized, and its segment's rest stays usable.
    """
    import torch

    if torch.cuda.is_current_stream_capturing():
        return
    device = torch.device("cuda", torch.cuda.current_device())
    a = torch.zeros(16, 16, dtype=torch.bfloat16, device=device)
    bias = torch.zeros(16, dtype=torch.bfloat16, device=device)
    a.record_stream(stream)
    bias.record_stream(stream)
    with torch.cuda.stream(stream):
        torch.mm(a, a)
        torch.addmm(bias, a, a)  # the cuBLASLt path, where torch gives Lt its own workspace
    stream.synchronize()


def if_runs_in_parallel(stream: torch.cuda.Stream | None) -> bool:
    """Whether ``maybe_run_parallel`` with ``stream`` runs its two functions in parallel here: only with a stream and while a CUDA graph is captured, and where FREETOKEN_AUX_STREAM_PARALLEL allows it."""
    import torch

    from freetoken.env import ENV

    from .arch import is_rocm

    parallel = ENV.AUX_STREAM_PARALLEL.value
    if parallel is None:
        # ROCm has few HW queues (4 on gfx12xx) and extra streams slow the GPU down, so the aux branch stays serial there for now
        parallel = not is_rocm()
    return stream is not None and parallel and torch.cuda.is_current_stream_capturing()


def maybe_run_parallel(aux_fn, main_fn, start_event: torch.cuda.Event, done_event: torch.cuda.Event, stream: torch.cuda.Stream | None = None):
    """Return ``(aux_fn(), main_fn())``: ``aux_fn`` first, then ``main_fn``; where ``if_runs_in_parallel(stream)``, ``aux_fn`` runs in parallel on ``stream``.

    In parallel ``aux_fn`` starts after ``start_event`` recorded on the current stream, and the current stream waits for ``done_event`` recorded after it; ``main_fn`` must not write what ``aux_fn`` reads.
    The caller owns the two events and reuses them.
    """
    import torch

    if not if_runs_in_parallel(stream):
        aux_out = aux_fn()
        return aux_out, main_fn()
    start_event.record()
    with torch.cuda.stream(stream):
        start_event.wait()
        aux_out = aux_fn()
        done_event.record()
    main_out = main_fn()
    done_event.wait()
    return aux_out, main_out


def limit_torch_threads() -> None:
    """Run torch CPU ops on one thread while serving, unless OMP_NUM_THREADS is set."""
    import torch

    # after a multi-threaded CPU op the OpenMP workers spin, taking the scheduler's CPU and a container's CPU quota
    if os.environ.get("OMP_NUM_THREADS") or torch.get_num_threads() == 1:
        return
    logger.info_rank0(f"torch CPU threads: {torch.get_num_threads()} -> 1 for serving (set OMP_NUM_THREADS to override)")
    torch.set_num_threads(1)
