"""(Kai) --kv-cache-dtype q8_0/q4_0 through the QSA backend on Qwen3.8-Flash-Next.

Upstream's fused pre-attention kernel (qsa_prepare, #1021) writes K/V into the 16-bit slab itself.
A quantized pool has no such slab: the backend has the kernel hand back the 16-bit rows and stores
them with the pool's own store_kv. These tests run one QSA layer over a prefill past the index
budget (sparse selection) and a few decode steps, on a 16-bit pool and on a quantized one with the
same weights and inputs. A store that never happened leaves the quantized pages empty and the
outputs far apart; the quantization error alone keeps them close.
"""

from __future__ import annotations

import pytest
import torch

from .common import Fixture, parsed_config, requires_cuda

QSA_LAYER = 3
LENGTH = 3000  # past the 2048 index budget
DECODE_STEPS = 4


def _fixture(monkeypatch, config, kv_quant):
    import freetoken.kvcache as kvcache

    if kv_quant is not None:
        original = kvcache.create_kvcache_pool
        monkeypatch.setattr(kvcache, "create_kvcache_pool", lambda *a, **k: original(*a, **k, kv_quant=kv_quant))
    fixture = Fixture(config, num_pages=128)
    monkeypatch.undo()
    assert getattr(fixture.pool, "kv_quant", None) is kv_quant
    return fixture


def _run(fixture, x):
    attn = fixture.layer(QSA_LAYER, seed=5)
    req = fixture.req(0, 0, LENGTH)
    outs = [attn.forward(x[:LENGTH], fixture.batch([req], "prefill"))]
    for position in range(LENGTH, LENGTH + DECODE_STEPS):
        fixture.step(req)
        outs.append(attn.forward(x[position : position + 1], fixture.batch([req], "decode")))
    return outs


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


@requires_cuda
@pytest.mark.parametrize("name, floor", [("Q8_0", 0.999), ("Q4_0", 0.98)])
def test_quantized_kv_matches_the_16bit_pool(monkeypatch, name, floor):
    from freetoken.kvcache import kv_quant as kvq

    spec = getattr(kvq, name)
    config = parsed_config()
    torch.manual_seed(0)
    x = torch.randn(LENGTH + DECODE_STEPS, config.hidden_size, device="cuda", dtype=torch.bfloat16) * 0.5

    want = _run(_fixture(monkeypatch, config, None), x)
    got = _run(_fixture(monkeypatch, config, spec), x)
    for step, (g, w) in enumerate(zip(got, want)):
        assert torch.isfinite(g).all(), f"step {step}"
        assert _cos(g, w) > floor, f"step {step}: cosine {_cos(g, w):.5f}"
