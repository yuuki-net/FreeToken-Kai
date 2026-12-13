"""Kai: the aux stream's cuBLAS workspace is made outside CUDA graphs (utils/torch_utils.py::_warm_blas_workspace)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _graph_bytes(fn, stream) -> int:
    """Reserved bytes one capture of ``fn`` adds, in a pool of its own."""
    torch.cuda.synchronize()
    before = torch.cuda.memory_reserved()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    torch.cuda.synchronize()
    grown = torch.cuda.memory_reserved() - before
    del graph
    return grown


def test_parallel_branch_costs_no_workspace_in_the_graph_pool():
    from freetoken.utils.torch_utils import aux_stream, maybe_run_parallel

    x = torch.randn(5, 2560, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(640, 2560, device="cuda", dtype=torch.bfloat16)
    w2 = torch.randn(640, 2560, device="cuda", dtype=torch.bfloat16)
    events = (torch.cuda.Event(), torch.cuda.Event())
    stream = aux_stream()
    capture = torch.cuda.Stream()

    def serial():
        return x @ w1.t(), x @ w2.t()

    def parallel():
        return maybe_run_parallel(lambda: x @ w1.t(), lambda: x @ w2.t(), *events, stream)

    # the capture stream's own workspace is made by a first capture, outside the comparison
    _graph_bytes(serial, capture)
    serial_bytes = _graph_bytes(serial, capture)
    parallel_bytes = _graph_bytes(parallel, capture)
    # without the warm-up the aux stream's workspace takes a 20 MiB segment of the parallel graph's pool
    assert parallel_bytes - serial_bytes < 8 << 20, (serial_bytes, parallel_bytes)
