"""The pipeline (layer-split) engine on the models after qwen4_exp: qwen3_5_moe (Ornith /
Qwen3.6-35B-A3B) and gpt_oss. Placement and state-dict layout per rank, the draft head on the
head-owning rank, the gpt-oss expert-bank window. CPU only, meta-device models."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch


def _pp(monkeypatch, rank, size, start, end, num_layers):
    import freetoken.distributed.info as info_mod

    monkeypatch.setattr(info_mod, "_TP_INFO", None)
    monkeypatch.setattr(info_mod, "_PP_INFO", None)
    info_mod.set_tp_info(0, 1)
    if size > 1:
        info_mod.set_pp_info(rank=rank, size=size, start=start, end=end, num_layers=num_layers)


def _meta_build(cls, cfg):
    from freetoken.layers import set_rope_device

    set_rope_device(torch.device("cpu"))
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            return cls(cfg)
    finally:
        torch.set_default_dtype(prev)


# ----------------------------------------------------------------------------------
# qwen3_5_moe: 8 layers, full attention at 3 and 7, offload experts
# ----------------------------------------------------------------------------------


def _qwen35(num_layers=8):
    pytest.importorskip("freetoken.models.qwen3_5_moe.model")
    from tests.models.qwen3_5_moe.test_spec_mtp import _parsed

    return replace(_parsed(num_layers), moe_strategy="offload")


def test_qwen35_window_keeps_one_full_layer_per_rank():
    from freetoken.models.config import window_model_config

    full = _qwen35()
    lo = window_model_config(full, 0, 4)
    hi = window_model_config(full, 4, 8, extra_full_layer=8)
    full_lo = next(g for g in lo.attention_groups if g.name == "full")
    full_hi = next(g for g in hi.attention_groups if g.name == "full")
    assert full_lo.layer_ids == (3,) and full_hi.layer_ids == (7, 8)
    lin_lo = lo.linear_attention_group()
    assert lin_lo is not None and lin_lo.layer_ids == (0, 1, 2)
    assert lo.num_moe_layers == 4 and hi.num_moe_layers == 4
    assert hi.mtp_layer_id == 8 and lo.mtp_layer_id is None
    with pytest.raises(ValueError):
        window_model_config(full, 0, 3)  # no full-attention layer before layer 3


def test_qwen35_first_rank_owns_embedding_and_its_layers(monkeypatch):
    from freetoken.models.config import window_model_config
    from freetoken.models.pipeline import RemoteLayer
    from freetoken.models.qwen3_5_moe.model import Qwen3_5MoeForCausalLM
    from freetoken.moe.offload_cache import iter_offload_moe_layers

    full = _qwen35()
    _pp(monkeypatch, 0, 2, 0, 4, 8)
    model = _meta_build(Qwen3_5MoeForCausalLM, window_model_config(full, 0, 4))
    assert model.model.pp_first and not model.model.pp_last
    assert model.model.embed_tokens is not None and model.lm_head is None and model.model.norm is None
    assert model.mtp is None and model.pp_hidden_width == 64
    layers = model.model.layers.op_list
    assert all(isinstance(layers[i], RemoteLayer) for i in range(4, 8))
    keys = set(model.state_dict())
    assert "model.embed_tokens.weight" in keys and "lm_head.weight" not in keys
    assert {int(k.split(".")[2]) for k in keys if k.startswith("model.layers.")} == {0, 1, 2, 3}
    # the offload cache sees rank-local MoE layer ids
    assert sorted(l.layer_id for l in iter_offload_moe_layers(model)) == [0, 1, 2, 3]


def test_qwen35_last_rank_owns_head_norm_and_draft_head(monkeypatch):
    from freetoken.models.config import window_model_config
    from freetoken.models.qwen3_5_moe.model import Qwen3_5MoeForCausalLM
    from freetoken.moe.offload_cache import iter_offload_moe_layers

    full = _qwen35()
    _pp(monkeypatch, 1, 2, 4, 8, 8)
    model = _meta_build(Qwen3_5MoeForCausalLM, window_model_config(full, 4, 8, extra_full_layer=8))
    assert not model.model.pp_first and model.model.pp_last
    assert model.model.embed_tokens is None and model.lm_head is not None and model.model.norm is not None
    assert model.mtp is not None and model.mtp.embed_tokens is not None  # its own copy of the table
    assert getattr(model.mtp.embed_tokens, "host_resident", False)
    assert model.host_resident_prefixes == ("mtp.embed_tokens.",)
    keys = set(model.state_dict())
    assert "model.embed_tokens.weight" not in keys and "mtp.embed_tokens.weight" in keys
    assert {int(k.split(".")[2]) for k in keys if k.startswith("model.layers.")} == {4, 5, 6, 7}
    # 4 local decoder MoE layers + the head's, all rank-local
    assert sorted(l.layer_id for l in iter_offload_moe_layers(model)) == [0, 1, 2, 3, 4]
    # the loader duplicates the target embedding for the head's copy
    t = torch.zeros(2, 2)
    out = model.remap_loaded_weight("model.embed_tokens.weight", t, model.state_dict())
    assert [k for k, _ in out] == ["model.embed_tokens.weight", "mtp.embed_tokens.weight"]


def test_qwen35_single_process_is_first_and_last(monkeypatch):
    from freetoken.models.qwen3_5_moe.model import Qwen3_5MoeForCausalLM

    _pp(monkeypatch, 0, 1, 0, 8, 8)
    model = _meta_build(Qwen3_5MoeForCausalLM, _qwen35())
    assert model.model.pp_first and model.model.pp_last
    assert model.model.embed_tokens is not None and model.lm_head is not None
    assert model.host_resident_prefixes == ()


# ----------------------------------------------------------------------------------
# gpt_oss: 4 layers, sliding / full alternating, MXFP4 offload experts
# ----------------------------------------------------------------------------------


def _gpt_oss(num_layers=4):
    pytest.importorskip("freetoken.models.gpt_oss.model")
    from freetoken.models.gpt_oss.config import parse_config

    hf = SimpleNamespace(
        num_hidden_layers=num_layers, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        hidden_size=128, vocab_size=256, intermediate_size=64, hidden_act="silu", rms_norm_eps=1e-5,
        tie_word_embeddings=False, num_local_experts=4, num_experts_per_tok=2,
        layer_types=tuple("sliding_attention" if i % 2 == 0 else "full_attention" for i in range(num_layers)),
        sliding_window=128, rope_theta=150000.0, max_position_embeddings=4096,
        quantization_config={"quant_method": "mxfp4"}, attention_bias=True,
        swiglu_limit=7.0, hidden_act_alpha=1.702, model_type="gpt_oss", architectures=["GptOssForCausalLM"],
    )
    return replace(parse_config(hf), moe_strategy="offload")


def test_gpt_oss_window_keeps_both_attention_kinds():
    from freetoken.models.config import window_model_config

    full = _gpt_oss()
    lo = window_model_config(full, 0, 2)
    names = {g.name: g.layer_ids for g in lo.attention_groups}
    assert names == {"swa": (0,), "full": (1,)}
    assert lo.num_moe_layers == 2
    with pytest.raises(ValueError):
        window_model_config(full, 0, 1)  # a sliding-only window has no full layer


def test_gpt_oss_ranks_split_the_stack(monkeypatch):
    from freetoken.models.config import window_model_config
    from freetoken.models.gpt_oss.model import GptOssForCausalLM
    from freetoken.models.pipeline import RemoteLayer
    from freetoken.moe.offload_cache import iter_offload_moe_layers

    full = _gpt_oss()
    _pp(monkeypatch, 0, 2, 0, 2, 4)
    first = _meta_build(GptOssForCausalLM, window_model_config(full, 0, 2))
    assert first.model.embed_tokens is not None and first.lm_head is None and first.model.norm is None
    assert first.pp_hidden_width == 128
    assert all(isinstance(first.model.layers.op_list[i], RemoteLayer) for i in (2, 3))
    assert sorted(l.layer_id for l in iter_offload_moe_layers(first)) == [0, 1]

    _pp(monkeypatch, 1, 2, 2, 4, 4)
    last = _meta_build(GptOssForCausalLM, window_model_config(full, 2, 4))
    assert last.model.embed_tokens is None and last.lm_head is not None and last.model.norm is not None
    keys = set(last.state_dict())
    assert {int(k.split(".")[2]) for k in keys if k.startswith("model.layers.")} == {2, 3}
    assert "lm_head.weight" in keys and "model.embed_tokens.weight" not in keys
    assert sorted(l.layer_id for l in iter_offload_moe_layers(last)) == [0, 1]


def test_bank_pieces_are_filtered_to_this_ranks_layers(monkeypatch):
    """The readers yield every layer's experts; a pipeline rank keeps its own window and
    renumbers it from zero, because its banks only hold that many layers."""
    from freetoken.moe.expert_banks import _local_pieces

    cfg = _gpt_oss()
    pieces = [(layer, 0, 2, {"gate_up": layer}) for layer in range(4)]

    _pp(monkeypatch, 1, 2, 2, 4, 4)
    kept = list(_local_pieces(cfg, iter(pieces)))
    assert [(bank_layer, piece["gate_up"]) for bank_layer, _, _, piece in kept] == [(0, 2), (1, 3)]

    _pp(monkeypatch, 0, 1, 0, 4, 4)
    kept = list(_local_pieces(cfg, iter(pieces)))
    assert [(bank_layer, piece["gate_up"]) for bank_layer, _, _, piece in kept] == [
        (0, 0), (1, 1), (2, 2), (3, 3)
    ]


def test_nvfp4_reader_leaves_bank_ids_global(monkeypatch):
    """The reader skips the layers another rank serves, but the id it yields stays global:
    _local_pieces is the one place that re-bases it. Windowing in both left every rank past
    the first with empty banks (12288 rows missing on rank 1 of a 48-layer Flash-Next)."""
    pytest.importorskip("freetoken.models.qwen4_exp.weight")
    from freetoken.models.nvfp4_banks import _bank_layer
    from freetoken.models.qwen4_exp.weight import nvfp4_expert_spec
    from freetoken.moe.expert_banks import _local_pieces

    # since upstream #759 the spec takes the expert tensor names from the installed QuantConfig
    import freetoken.layers.quantization.configs as configs_mod
    from freetoken.layers.quantization import QuantConfig, set_quant_config
    from tests.models.qwen4_exp.common import RADIXARK_NVFP4

    monkeypatch.setattr(configs_mod, "_QUANT_CONFIG", configs_mod._QUANT_CONFIG)
    set_quant_config(QuantConfig.from_hf(SimpleNamespace(quantization_config=RADIXARK_NVFP4)))
    cfg = SimpleNamespace(num_layers=48, num_moe_layers=24, first_k_dense_replace=0)
    spec = nvfp4_expert_spec("", cfg)

    _pp(monkeypatch, 1, 2, 24, 48, 48)
    assert _bank_layer(spec, 24, cfg) == 24  # global, not re-based here
    assert _bank_layer(spec, 47, cfg) == 47
    assert _bank_layer(spec, 23, cfg) is None  # rank 0 serves it; this rank never reads it
    pieces = [(_bank_layer(spec, layer, cfg), 0, 1, {}) for layer in (24, 25, 47)]
    assert [p[0] for p in _local_pieces(cfg, iter(pieces))] == [0, 1, 23]

    _pp(monkeypatch, 0, 1, 0, 48, 48)
    assert _bank_layer(spec, 24, SimpleNamespace(num_layers=48, num_moe_layers=48, first_k_dense_replace=0)) == 24


def test_gpt_oss_swa_pool_maps_only_local_layers(monkeypatch):
    """The hybrid SWA pool of a pipeline rank backs its own layers (global ids) and leaves the
    other ranks' layers unmapped; a single process still rejects a missing layer."""
    from freetoken.kvcache.hybrid_swa_pool import HybridSWAKVCache
    from freetoken.models.config import window_model_config

    full = _gpt_oss()
    _pp(monkeypatch, 1, 2, 2, 4, 4)
    cfg = window_model_config(full, 2, 4)
    pool = HybridSWAKVCache(
        groups=cfg.kv_cache_group_specs(), num_layers=4, num_full_pages=8, page_size=1,
        dtype=torch.bfloat16, device=torch.device("cpu"),
    )
    assert pool.layers_mapping[0] is None and pool.layers_mapping[1] is None
    assert pool.group_of(2) == "swa" and pool.group_of(3) == "full"
    assert pool.k_cache(3).shape[0] == 8
    _pp(monkeypatch, 0, 1, 0, 4, 4)
    with pytest.raises(ValueError):
        HybridSWAKVCache(
            groups=cfg.kv_cache_group_specs(), num_layers=4, num_full_pages=8, page_size=1,
            dtype=torch.bfloat16, device=torch.device("cpu"),
        )


# ----------------------------------------------------------------------------------
# muse_glimmer: dense, sliding x3 + full, separate LM head
# ----------------------------------------------------------------------------------


def _muse():
    from freetoken.models.muse_glimmer.config import parse_config
    from tests.models.test_muse_glimmer import _hf_config

    return parse_config(_hf_config(8))


def test_muse_glimmer_ranks_split_the_stack(monkeypatch):
    from freetoken.models.config import window_model_config
    from freetoken.models.muse_glimmer.model import MuseGlimmerForConditionalGeneration
    from freetoken.models.pipeline import RemoteLayer

    full = _muse()
    whole = None
    parts = []
    for rank, (start, end) in enumerate([(0, 8), (0, 4), (4, 8)]):
        _pp(monkeypatch, max(0, rank - 1), 1 if rank == 0 else 2, start, end, 8)
        model = _meta_build(MuseGlimmerForConditionalGeneration, full if rank == 0 else window_model_config(full, start, end))
        if rank == 0:
            whole = set(model.state_dict())
        else:
            parts.append(model)
    first, last = parts
    assert (first.model.pp_first, first.model.pp_last, last.model.pp_first, last.model.pp_last) == (True, False, False, True)
    assert first.pp_hidden_width == last.pp_hidden_width == full.hidden_size
    assert all(isinstance(first.model.layers.op_list[i], RemoteLayer) == (i >= 4) for i in range(8))
    a, b = set(first.state_dict()), set(last.state_dict())
    assert a | b == whole and not a & b
    assert "model.embed_tokens.weight" in a and {"lm_head.weight", "model.norm.weight"} <= b


def test_muse_glimmer_last_rank_keeps_the_embedding_for_a_draft(monkeypatch):
    from freetoken.models.config import window_model_config
    from freetoken.models.muse_glimmer.model import MuseGlimmerForConditionalGeneration

    cfg = replace(window_model_config(_muse(), 4, 8), draft_embed=True)
    _pp(monkeypatch, 1, 2, 4, 8, 8)
    last = _meta_build(MuseGlimmerForConditionalGeneration, cfg)
    assert "model.embed_tokens.weight" in last.state_dict()


def test_embed_weights_host_moves_only_the_tables_a_rank_has(monkeypatch):
    from types import SimpleNamespace

    from freetoken.engine.engine import _host_embedding_keys
    from freetoken.models.config import window_model_config
    from freetoken.models.muse_glimmer.model import MuseGlimmerForConditionalGeneration

    config = SimpleNamespace(embed_weights="host", is_pp=True)
    table = {"model.embed_tokens.weight"}
    for rank, (start, end), draft, want in ((0, (0, 4), False, table), (1, (4, 8), False, set()), (1, (4, 8), True, table)):
        _pp(monkeypatch, rank, 2, start, end, 8)
        cfg = replace(window_model_config(_muse(), start, end), draft_embed=draft)
        assert _host_embedding_keys(_meta_build(MuseGlimmerForConditionalGeneration, cfg), config) == want
