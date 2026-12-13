"""Kai: the deferred hyper-connection combine (upstream #1017) written into the residual it replaces.

#1017 moved each layer's MoE combine into the next layer's mix. As upstream wrote it, every mix of a
prefill made a new ``[T, hc*hidden]`` residual while the caller still held the old one, and the loop
kept the layer before's MoE output alive through the whole next layer: 30 KiB per token more prefill
transient on Qwen3.8-Flash-Next, which ``--prefill-chunk-budget`` turned into an 18% narrower chunk
on an RTX 3060 pair (guides/88 §7). ``own`` / ``inplace`` and the one-item list hand-over undo that,
the PLE layer's combine and sum included (its out-of-place combine alone kept 20 KiB per token).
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


def _full_model(hidden: int, experts: int):
    """Qwen4ExpForCausalLM with 3 layers (PLE on layer 1, no QSA) and the GDN mixer stubbed, as test_skeleton builds it."""
    from types import SimpleNamespace

    from freetoken.kvcache.linear_state_pool import LinearStatePool
    from freetoken.layers import BaseOP, LinearReplicated
    from freetoken.models.qwen4_exp import model as model_module
    from freetoken.models.qwen4_exp.attention import TorchDenseQSAReference
    from freetoken.models.qwen4_exp.config import parse_config
    from freetoken.models.qwen4_exp.ple import GpuResidentTable
    from freetoken.utils.torch_utils import torch_dtype

    from .common import hash_constants, hf_config
    from .test_skeleton import _fresh_ctx

    class Stub(BaseOP):
        def __init__(self, config, layer_id, prefix=""):
            self.out_proj = LinearReplicated(config.hidden_size, config.hidden_size, has_bias=False)

        def forward(self, x):
            return self.out_proj.forward(x)

    hf = hf_config(
        num_layers=3, head_dim=64, num_kv=1, index_head_dim=64, index_heads=2, budget=16, hidden=hidden,
        max_position=1 << 16, rope_theta=10000.0, hc_lowrank=256, ple_embed_dim=hidden, heads_per_ngram=8,
        num_experts=experts, num_experts_per_tok=8, moe_intermediate_size=640, shared_expert_intermediate_size=640,
    )
    hf.model_type = "qwen4_exp"
    config = parse_config(hf)
    args = config.qwen4_args
    device, dtype = torch.device("cuda"), torch.bfloat16
    build = model_module.build_linear_mixer
    model_module.build_linear_mixer = Stub
    try:
        with torch.device(device), torch_dtype(dtype):
            model = model_module.Qwen4ExpForCausalLM(config)
    finally:
        model_module.build_linear_mixer = build
    fill_weights(model, 9, device)
    multipliers, sizes, offsets = hash_constants(args)
    rows = int((offsets.to(torch.int64) + sizes.to(torch.int64)).max())
    gen = torch.Generator(device=device).manual_seed(10)
    table = torch.randn(rows, args.ngram_head_dim, generator=gen, device=device, dtype=dtype) * 0.05
    for ple in model.model.ple_layers:
        ple.ple_embedding.layer_multipliers.copy_(multipliers)
        ple.ple_embedding.ngram_heads_vocab_sizes.copy_(sizes)
        ple.ple_embedding.ngram_heads_offsets.copy_(offsets)
        ple.ple_embedding.attach_table(GpuResidentTable(table, dtype=dtype))
    pool = LinearStatePool(config.linear_attention_group(), 4, dtype, device, slot_states=config.slot_states)
    ctx = _fresh_ctx(attn_backend=TorchDenseQSAReference(config, 4, LENGTH + 8, device, dtype), linear_state_pool=pool)
    ids = torch.randint(3, min(config.vocab_size, 200), (LENGTH,), dtype=torch.int64, generator=torch.Generator().manual_seed(4))

    def batch():
        req = SimpleNamespace(extend_len=LENGTH, cached_len=0, table_idx=1, linear_slot_idx=None, input_ids=ids)
        positions = torch.arange(LENGTH, device=device)
        last = torch.tensor([LENGTH - 1], device=device)
        return SimpleNamespace(
            padded_reqs=[req], reqs=[req], size=1, is_prefill=True, is_decode=False,
            input_ids=ids.to(device), positions=positions, get_attn_positions=lambda: positions, mm_embeds=None,
            features=None, attn_metadata=SimpleNamespace(get_last_indices=lambda bs: last[:bs]),
        )

    return model, ctx, batch


def _upstream_layers(monkeypatch):
    """Every layer as upstream wrote it: nothing owned, so each combine (and the PLE sum) makes a new residual."""
    from freetoken.models.qwen4_exp.model import Qwen4ExpDecoderLayer

    for name in ("forward", "forward_pieces"):
        original = getattr(Qwen4ExpDecoderLayer, name)

        def unowned(self, *args, _original=original, **kwargs):
            kwargs["own"] = False
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(Qwen4ExpDecoderLayer, name, unowned)


@requires_cuda
def test_full_model_with_ple_owned_equals_upstream(monkeypatch):
    model, ctx, batch = _full_model(hidden=256, experts=8)
    with ctx.forward_batch(b := batch()):
        owned = model.forward().clone()
    residual = model.model._last_residual.clone()
    with monkeypatch.context() as m:
        _upstream_layers(m)
        with ctx.forward_batch(b := batch()):
            upstream = model.forward().clone()
    assert torch.equal(owned, upstream)
    assert torch.equal(model.model._last_residual, residual)


@requires_cuda
def test_full_model_with_ple_holds_one_residual_less(monkeypatch):
    """At Flash-Next's width the whole model's prefill transient (what --prefill-chunk-budget measures) is smaller
    than upstream's by at least one residual per token (measured: 210.8 -> 190.8 KiB, 190.8 before the merge)."""
    model, ctx, batch = _full_model(hidden=2560, experts=16)

    def peak():
        b = batch()
        torch.cuda.synchronize()
        held = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with ctx.forward_batch(b):
            out = model.forward()
        torch.cuda.synchronize()
        del out
        return torch.cuda.max_memory_allocated() - held

    peak()  # warm
    owned = peak()
    with monkeypatch.context() as m:
        _upstream_layers(m)
        peak()
        upstream = peak()
    row = model.model.hc_count * 2560 * 2
    assert (upstream - owned) / LENGTH >= row, (upstream / LENGTH / 1024, owned / LENGTH / 1024)
