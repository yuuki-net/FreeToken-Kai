"""Kai: the deferred hyper-connection combine (upstream #1017) written into the residual it replaces.

#1017 moved each layer's MoE combine into the next layer's mix. As upstream wrote it, every mix of a
prefill made a new ``[T, hc*hidden]`` residual while the caller still held the old one, and the loop
kept the layer before's MoE output alive through the whole next layer: 30 KiB per token more prefill
transient on Qwen3.8-Flash-Next, which ``--prefill-chunk-budget`` turned into an 18% narrower chunk
on an RTX 3060 pair (guides/88 §7). ``own`` / ``inplace`` and the one-item list hand-over undo that.
Same kernels, same order of operations: the values must not move by a bit.
"""

from __future__ import annotations

import gc

import pytest
import torch

from .common import Fixture, fill_weights, parsed_config, requires_cuda

LENGTH = 1024


@requires_cuda
def test_combine_norm_into_the_residual_equals_a_new_one():
    from freetoken.kernel.triton.hc import hc_combine_norm

    gen = torch.Generator(device="cuda").manual_seed(3)
    T, hc, hidden = 300, 4, 256
    R = torch.randn(T, hc * hidden, device="cuda", dtype=torch.bfloat16, generator=gen)
    y = torch.randn(T, hidden, device="cuda", dtype=torch.bfloat16, generator=gen)
    s = torch.randn(T, hc, device="cuda", dtype=torch.bfloat16, generator=gen)
    w = torch.randn(hidden, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.1
    out, rn = hc_combine_norm(R, y, s, w, 1e-6, hc)
    R2 = R.clone()
    out2, rn2 = hc_combine_norm(R2, y, s, w, 1e-6, hc, out=R2)
    assert out2.data_ptr() == R2.data_ptr()
    assert torch.equal(out2, out)
    assert torch.equal(rn2, rn)


def _layers(config, fixture, specs):
    from freetoken.kvcache.linear_state_pool import LinearStatePool
    from freetoken.models.qwen4_exp.model import Qwen4ExpDecoderLayer
    from freetoken.utils.torch_utils import torch_dtype

    group = config.linear_attention_group()
    fixture.ctx.linear_state_pool = LinearStatePool(group, 8, fixture.dtype, fixture.device, tp_size=1)
    layers = []
    for layer_id, seed in specs:
        with torch.device(fixture.device), torch_dtype(fixture.dtype):
            layer = Qwen4ExpDecoderLayer(config, layer_id)
        fill_weights(layer, seed, fixture.device)
        if layer._is_linear:
            with torch.no_grad():
                layer.linear_attn.A_log.uniform_(0.0, 2.0)
                layer.linear_attn.dt_bias.uniform_(-1.0, 1.0)
        layers.append(layer)
    return layers


def _batch(fixture, table_idx, length):
    req = fixture.req(table_idx, 0, length)
    req.linear_slot_idx = None
    req.mamba_ping_pong = None
    req.uid = table_idx
    batch = fixture.batch([req], "prefill")
    batch.input_ids = torch.zeros(length, dtype=torch.int32, device=fixture.device)
    batch.fla_metadata = None
    batch.spec_verify = False
    return batch


def _chain(layers, fixture, batch, R, owned: bool):
    """The model loop as Qwen4ExpModel.forward runs it (owned) or as upstream wrote it."""
    with fixture.ctx.forward_batch(batch):
        pending = None
        for k, layer in enumerate(layers):
            if owned:
                handed, pending = [pending], None
                R, pending = layer.forward(R, batch, None, handed, own=k > 0)
            else:
                R, pending = layer.forward(R, batch, None, pending)
        return layers[-1].combine(R, pending)


@requires_cuda
@pytest.mark.parametrize("pieces", [False, True])
def test_owned_residual_chain_equals_the_upstream_one(pieces):
    """GDN, QSA, GDN, QSA layers with hyper-connections and a real MoE: bit-identical either way, pieces included."""
    from freetoken.models.prefill_pieces import plan_prefill_pieces

    config = parsed_config()
    fixture = Fixture(config, num_pages=512)
    layers = _layers(config, fixture, ((0, 21), (3, 22), (0, 23), (3, 24)))
    width = config.qwen4_args.hc_count * config.hidden_size
    R0 = torch.randn(3000, width, device=fixture.device, dtype=fixture.dtype) * 0.5

    if not pieces:
        ref = _chain(layers, fixture, _batch(fixture, 1, 3000), R0.clone(), owned=False)
        got = _chain(layers, fixture, _batch(fixture, 2, 3000), R0.clone(), owned=True)
        assert torch.equal(got, ref)
        return

    pool = fixture.ctx.linear_state_pool

    def run(table_idx, owned):
        batch = _batch(fixture, table_idx, 3000)
        with fixture.ctx.forward_batch(batch):
            plan = plan_prefill_pieces(batch, 3, fixture.backend, fixture.device, pool)
            R, pending = R0.clone(), None
            for k, layer in enumerate(layers):
                if owned:
                    handed, pending = [pending], None
                    R, pending = layer.forward_pieces(R, batch, plan, fixture.ctx, None, handed, own=k > 0)
                else:
                    R, pending = layer.forward_pieces(R, batch, plan, fixture.ctx, None, pending)
            return layers[-1].combine(R, pending)

    assert torch.equal(run(4, True), run(3, False))


@requires_cuda
def test_owned_chain_holds_no_more_than_one_residual():
    """The point of all this: at Flash-Next's width (hidden 2560, 4 streams) the owned chain's prefill transient is
    smaller than upstream's by at least one residual plus one MoE output per token (measured: 173 -> 143 KiB)."""
    config = parsed_config(
        hidden=2560, num_q=16, num_kv=2, num_experts=16, num_experts_per_tok=10, moe_intermediate_size=640,
        shared_expert_intermediate_size=640, linear_num_key_heads=16, linear_num_value_heads=32,
        linear_key_head_dim=128, linear_value_head_dim=128, hc_lowrank=32,
    )
    fixture = Fixture(config, num_pages=512)
    layers = _layers(config, fixture, ((0, 31), (3, 32), (0, 33), (3, 34)))
    width = config.qwen4_args.hc_count * config.hidden_size
    R0 = torch.randn(LENGTH, width, device=fixture.device, dtype=fixture.dtype) * 0.5
    # warm both paths (kernels, lazily allocated workspaces), and let what earlier tests left go first
    for table_idx, owned in ((1, False), (2, True)):
        _chain(layers, fixture, _batch(fixture, table_idx, LENGTH), R0.clone(), owned)
    gc.collect()

    def peak(table_idx, owned):
        batch = _batch(fixture, table_idx, LENGTH)
        R = R0.clone()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = _chain(layers, fixture, batch, R, owned)
        torch.cuda.synchronize()
        del out
        return torch.cuda.max_memory_allocated() - base

    upstream, owned = peak(3, False), peak(4, True)
    row = config.hidden_size * 2  # one bf16 [hidden] row
    saved = (upstream - owned) / LENGTH
    assert saved >= (config.qwen4_args.hc_count + 1) * row, (upstream / LENGTH / 1024, owned / LENGTH / 1024)
