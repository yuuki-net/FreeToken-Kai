"""The console's recommended flags (webui/recommend.py) for the hosts this fork is measured on.

Each case fixes the host (GPUs, RAM, cores) and a checkpoint's config.json plus weight size, and
pins what comes out. A rule change that moves one of these has to be a decision, not an accident."""

from __future__ import annotations

import json

import pytest

from freetoken.webui import recommend as rec

GiB = 1 << 30


def _model(tmp_path, name, *, weight_gib, **config):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps(config))
    with open(d / "model.safetensors", "wb") as fh:  # sparse: only the size is read
        fh.truncate(int(weight_gib * GiB))
    return str(d)


def _host(monkeypatch, gpus, ram_gib, cores):
    monkeypatch.setattr(rec, "gpus", lambda: [
        {"index": i, "name": name, "total_bytes": int(vram * GiB), "free_bytes": int(vram * GiB), "compute_cap": cap}
        for i, (name, vram, cap) in enumerate(gpus)
    ])
    monkeypatch.setattr(rec, "host_memory", lambda: {"total": int(ram_gib * GiB), "available": int(ram_gib * GiB * 0.6)})
    monkeypatch.setattr(rec, "physical_cores", lambda: cores)


def _flags(result) -> dict:
    return {n["flag"]: n["value"] for n in result["notes"]}


GDN_MOE = dict(
    model_type="qwen3_5_moe", num_hidden_layers=40, num_experts=256, hidden_size=2048, moe_intermediate_size=512,
    num_key_value_heads=2, head_dim=256, max_position_embeddings=262144, vision_config={"depth": 27},
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10,
    quantization_config={"quant_method": "modelopt"},
)


def test_rtx_2060_small_moe(tmp_path, monkeypatch):
    _host(monkeypatch, [("NVIDIA GeForce RTX 2060", 6, 7.5)], ram_gib=24, cores=12)
    f = _flags(rec.recommend(_model(tmp_path, "Ornith", weight_gib=20, **GDN_MOE)))
    assert f["--dtype"] == "float16"  # Turing has no bf16
    assert f["--moe-strategy"] == "hybrid" and f["--moe-cpu-layers"] == "auto"
    assert f["--moe-cpu-threads"] == "8"
    assert "--moe-cache-auto" in f and "--moe-bank-ram" not in f  # 20 GiB of weights fit in 24 GiB of RAM
    assert f["--kv-cache-dtype"] == "q8_0"
    assert f["--kv-reserve-tokens"] == f["--max-seq-len-override"] == "16384"
    assert "--host-embedding" in f and f["--mm-encoder-weights"] == "cpu"
    assert "--pp-size" not in f and "--gpu" not in f


def test_two_rtx_3060_big_moe_over_ram(tmp_path, monkeypatch):
    _host(monkeypatch, [("NVIDIA GeForce RTX 3060", 12, 8.6)] * 2, ram_gib=64, cores=16)
    big = dict(GDN_MOE, model_type="qwen3_5_moe", num_hidden_layers=48, num_experts=512, hidden_size=4096,
               moe_intermediate_size=1024, vision_config=None)
    f = _flags(rec.recommend(_model(tmp_path, "Flash-Next", weight_gib=70, **big)))
    assert "--dtype" not in f  # Ampere has bf16
    assert "--moe-strategy" not in f  # 12 GiB is not the hybrid tier
    assert f["--moe-bank-ram"] == "44G"  # 70 GiB does not fit 64 GiB: 70% of RAM
    assert f["--kv-reserve-tokens"] == "65536"
    assert "--host-embedding" not in f and "--mm-encoder-weights" not in f


def test_resident_weights_over_one_card_split_across_both(tmp_path, monkeypatch):
    _host(monkeypatch, [("NVIDIA GeForce RTX 3060", 12, 8.6)] * 2, ram_gib=128, cores=16)
    dense_heavy = dict(GDN_MOE, num_experts=8, vision_config=None)  # experts small, the rest large
    f = _flags(rec.recommend(_model(tmp_path, "Heavy", weight_gib=40, **dense_heavy)))
    assert f["--pp-size"] == "2" and f["--gpu"] == "0,1"


def test_small_model_on_two_cards_uses_one(tmp_path, monkeypatch):
    _host(monkeypatch, [("NVIDIA GeForce RTX 3060", 12, 8.6)] * 2, ram_gib=64, cores=16)
    f = _flags(rec.recommend(_model(tmp_path, "Small", weight_gib=4, **GDN_MOE)))
    assert f["--gpu"] == "0" and "--pp-size" not in f


def test_measured_prefill_and_dense_flags(tmp_path, monkeypatch):
    _host(monkeypatch, [("NVIDIA GeForce RTX 3060", 12, 8.6)] * 2, ram_gib=128, cores=8)
    flash = dict(GDN_MOE, model_type="qwen4_exp", num_hidden_layers=48, num_experts=512, hidden_size=2560,
                 moe_intermediate_size=640, vision_config=None)
    f = _flags(rec.recommend(_model(tmp_path, "Flash-Next", weight_gib=135, **flash)))
    assert f["--pp-size"] == "2"
    assert f["--prefill-mixer-pieces"] == "2" and f["--dense-quant"] == "q8_0"  # Ampere: no fp8 tensor cores
    assert "--moe-expert-gguf" not in f  # no Q2_0 GGUF next to it
    # split across 12 GB cards: what a night's search on two RTX 3060s found (2026-10-13). The KV cache stays at
    # 16 bits (q8_0 ran prompt processing at 258 tok/s, 16-bit at 579), 131k of context costs nothing, and a
    # prefill chunk takes 75% of the free VRAM (555 -> 662 tok/s; 90% was slower, and killed the server with Q2_0)
    assert "--kv-cache-dtype" not in f and f["--kv-reserve-tokens"] == f["--max-seq-len-override"] == "131072"
    assert f["--prefill-chunk-budget"] == "0.75"
    assert "16 bits" in next(n["why_en"] for n in rec.recommend(str(tmp_path / "Flash-Next"))["notes"] if n["flag"] == "--kv-reserve-tokens")
    assert "--spec-mtp" not in f  # this fixture's checkpoint has no MTP head
    with_head = _flags(rec.recommend(_model(tmp_path, "Flash-Next-mtp", weight_gib=135, mtp_num_hidden_layers=1, **flash)))
    assert with_head["--spec-mtp"] == "3" and "--spec-min-p" not in with_head and "--spec-draft-head-quant" not in with_head
    _host(monkeypatch, [("NVIDIA GeForce RTX 3070", 8, 8.6)] * 2, ram_gib=128, cores=8)
    small = _flags(rec.recommend(str(tmp_path / "Flash-Next-mtp")))  # smaller cards: not measured, nothing of it is proposed
    assert small["--kv-cache-dtype"] == "q8_0" and "--prefill-chunk-budget" not in small and "--spec-mtp" not in small
    assert small["--kv-reserve-tokens"] == "16384"

    _host(monkeypatch, [("NVIDIA GeForce RTX 4090", 24, 8.9)] * 2, ram_gib=128, cores=8)
    f = _flags(rec.recommend(_model(tmp_path, "Flash-Next-ada", weight_gib=135, **flash)))
    assert f["--dense-quant"] == "fp8"  # Ada and newer keep fp8

    _host(monkeypatch, [("NVIDIA GeForce RTX 2060", 6, 7.5)], ram_gib=24, cores=12)
    f = _flags(rec.recommend(_model(tmp_path, "Ornith", weight_gib=20, **GDN_MOE)))
    assert f["--prefill-mixer-pieces"] == "2" and "--dense-quant" not in f


def test_qwen4_35b_a3b_is_proposed_as_a_35b_a3b_not_as_flash_next(tmp_path, monkeypatch):
    # model_type qwen4_moe: what follows from the architecture (the embedding table in RAM on a small card, the
    # mixer pieces on one card) is proposed; what was measured on Flash-Next alone is not carried over
    q4 = dict(GDN_MOE, model_type="qwen4_moe", max_position_embeddings=1048576, mtp_num_hidden_layers=1)
    _host(monkeypatch, [("NVIDIA GeForce RTX 2060", 6, 7.5)], ram_gib=24, cores=12)
    f = _flags(rec.recommend(_model(tmp_path, "Qwen4-35B-A3B", weight_gib=44, **q4)))
    assert "--host-embedding" in f and f["--prefill-mixer-pieces"] == "2" and f["--mm-encoder-weights"] == "cpu"
    assert "--dense-quant" not in f and "--spec-mtp" not in f
    _host(monkeypatch, [("NVIDIA GeForce RTX 3060", 12, 8.6)] * 2, ram_gib=64, cores=8)
    f = _flags(rec.recommend(str(tmp_path / "Qwen4-35B-A3B")))
    assert "--dense-quant" not in f and "--spec-mtp" not in f and "--prefill-chunk-budget" not in f


def test_no_pieces_for_a_qwen35_moe_split_across_cards(tmp_path, monkeypatch):
    # the pieces run on one GPU for qwen3_5_moe; only Flash-Next has them under --pp-size
    _host(monkeypatch, [("NVIDIA GeForce RTX 3060", 12, 8.6)] * 2, ram_gib=128, cores=16)
    heavy = dict(GDN_MOE, num_experts=8, vision_config=None)
    f = _flags(rec.recommend(_model(tmp_path, "Heavy", weight_gib=40, **heavy)))
    assert f["--pp-size"] == "2" and "--prefill-mixer-pieces" not in f


def test_dense_model_on_a_large_card_keeps_its_own_limit(tmp_path, monkeypatch):
    _host(monkeypatch, [("NVIDIA RTX 6000", 48, 8.9)], ram_gib=128, cores=32)
    dense = dict(model_type="llama", num_hidden_layers=32, hidden_size=4096, num_attention_heads=32,
                 num_key_value_heads=8, max_position_embeddings=32768)
    f = _flags(rec.recommend(_model(tmp_path, "Dense", weight_gib=16, **dense)))
    assert f["--kv-reserve-tokens"] == "32768"  # the 131072 tier, capped by the checkpoint
    for moe_flag in ("--moe-cache-auto", "--moe-strategy", "--kv-cache-dtype", "--moe-bank-ram", "--prefill-mixer-pieces", "--dense-quant"):
        assert moe_flag not in f


@pytest.mark.parametrize("vram, tier", [(6, "16384"), (8, "16384"), (12, "65536"), (16, "65536"), (24, "131072")])
def test_context_tier_follows_the_smallest_card(tmp_path, monkeypatch, vram, tier):
    _host(monkeypatch, [("GPU", vram, 8.6)], ram_gib=64, cores=8)
    f = _flags(rec.recommend(_model(tmp_path, f"M{vram}", weight_gib=4, **GDN_MOE)))
    assert f["--kv-reserve-tokens"] == tier


def test_no_gpu_still_answers(tmp_path, monkeypatch):
    _host(monkeypatch, [], ram_gib=32, cores=4)
    result = rec.recommend(_model(tmp_path, "NoGpu", weight_gib=4, **GDN_MOE))
    f = _flags(result)
    assert f["--moe-cpu-threads"] == "2" and "--dtype" not in f
    assert result["flags"][:2] == ["--moe-strategy", "hybrid"]


def test_every_note_says_why(tmp_path, monkeypatch):
    _host(monkeypatch, [("NVIDIA GeForce RTX 2060", 6, 7.5)], ram_gib=24, cores=12)
    result = rec.recommend(_model(tmp_path, "Ornith", weight_gib=20, **GDN_MOE))
    assert all(n["why"] and n["why_en"] for n in result["notes"])
    # flags is the same list, spelled for the command line
    spelled = []
    for n in result["notes"]:
        spelled += [n["flag"]] + ([n["value"]] if n["value"] is not None else [])
    assert spelled == result["flags"]


def test_kv_counts_only_full_attention_layers_of_a_gdn_hybrid():
    assert rec.kv_layers(GDN_MOE) == 10
    assert rec.kv_layers({"num_hidden_layers": 32, "num_layers": 32}) == 32


def test_unknown_model_name_is_refused(tmp_path, monkeypatch):
    _host(monkeypatch, [("GPU", 12, 8.6)], ram_gib=64, cores=8)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(ValueError):
        rec.recommend("no-such-model-folder")


def test_host_embedding_is_recommended_for_flash_next_on_a_small_card(tmp_path, monkeypatch):
    # qwen4_exp builds a host table for --host-embedding since the model reads the mark
    _host(monkeypatch, [("NVIDIA GeForce RTX 2060", 6, 7.5)], ram_gib=160, cores=12)
    flash = dict(GDN_MOE, model_type="qwen4_exp", num_hidden_layers=48, num_experts=512, hidden_size=2560,
                 moe_intermediate_size=640, vision_config=None)
    f = _flags(rec.recommend(_model(tmp_path, "Flash-Next", weight_gib=135, **flash)))
    assert "--host-embedding" in f


FLASH_NEXT = dict(GDN_MOE, model_type="qwen4_exp", num_hidden_layers=48, num_experts=512, hidden_size=2560,
                  moe_intermediate_size=640, vision_config=None,
                  layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 12)


def test_flash_next_on_one_12gb_card(tmp_path, monkeypatch):
    # the automatic expert-cache plan refuses to start here; the explicit one-layer cache with a
    # capped q4_0 KV runs as fast as two cards (guides/23, 2026-09-19)
    _host(monkeypatch, [("NVIDIA GeForce RTX 3060", 12, 8.6)], ram_gib=128, cores=8)
    f = _flags(rec.recommend(_model(tmp_path, "Flash-Next", weight_gib=135, **FLASH_NEXT)))
    assert "--pp-size" not in f and "--moe-cache-auto" not in f
    assert f["--moe-cache-size"] == "512" and "--disable-moe-prefill-overlap" in f
    assert f["--moe-strategy"] == "hybrid" and f["--moe-cpu-layers"] == "auto"
    assert f["--kv-cache-dtype"] == "q4_0"
    ctx = rec.ONE_CARD_CONTEXT
    assert f["--max-seq-len-override"] == str(ctx) and f["--num-tokens"] == str(ctx + 8192)
    assert "--kv-reserve-tokens" not in f
    assert "--host-embedding" in f and f["--memory-ratio"] == "0.95"
    assert f["--dense-quant"] == "fp8" and f["--prefill-mixer-pieces"] == "2"  # one card: the measured configuration


def test_the_q2_gguf_next_to_the_checkpoint_proposes_the_fast_tier(tmp_path, monkeypatch):
    _host(monkeypatch, [("NVIDIA GeForce RTX 3060", 12, 8.6)] * 2, ram_gib=128, cores=8)
    model = _model(tmp_path, "Qwen3.8-Flash-Next-NVFP4", weight_gib=135, **FLASH_NEXT)
    g = tmp_path / "Qwen3.8-Flash-Next-GSQ-RCO-GGUF" / "Q2_0"
    g.mkdir(parents=True)
    (g / "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf").write_bytes(b"")
    (g / "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf").write_bytes(b"")
    f = _flags(rec.recommend(model))
    assert f["--moe-expert-gguf"].endswith("Q2_0-00001-of-00002.gguf")
    # two RTX 3060s, the fastest of 34 configurations (2026-10-13): a fixed 4-token window (min-p and 5 tokens
    # generate alike and cost a tenth of prompt processing), the 4-bit draft head, a 75% chunk, 131k of context
    assert f["--reasoning-budget"] == "6000" and f["--spec-mtp"] == "4" and "--spec-min-p" not in f
    assert f["--spec-draft-head-quant"] == "q4_0" and f["--dense-quant"] == "q8_0"
    assert f["--prefill-chunk-budget"] == "0.75" and f["--kv-reserve-tokens"] == "131072"
    assert "--kv-cache-dtype" not in f  # 16-bit with either experts: 245 -> 660 tok/s of prompt processing with the GGUF's
    # asked for the checkpoint's own experts (the benchmark measures either): as if the GGUF were not there
    g.rename(tmp_path / "elsewhere")
    without = rec.recommend(model)["flags"]
    (tmp_path / "elsewhere").rename(g)
    assert rec.recommend(model, experts="checkpoint")["flags"] == without and "--moe-expert-gguf" not in without
    assert rec.recommend(model, experts="q2")["flags"] == rec.recommend(model)["flags"]
    # one card: three layers of Q2_0 slots, otherwise the configuration that measured (fp8 dense, no MTP, overlap off)
    _host(monkeypatch, [("NVIDIA GeForce RTX 3060", 12, 8.6)], ram_gib=128, cores=8)
    f = _flags(rec.recommend(model))
    assert f["--moe-cache-size"] == str(3 * 512) and "--disable-moe-prefill-overlap" in f and "--moe-prefill-overlap" not in f
    assert f["--dense-quant"] == "fp8" and "--spec-mtp" not in f and "--spec-draft-head-quant" not in f and "--moe-expert-gguf" in f
    assert f["--prefill-chunk-budget"] == "0.5"  # 0.75 ran out of VRAM in a later chunk of a 25k-token prompt
    # the fast tier is not forced on a card with fp8 tensor cores' draft head
    _host(monkeypatch, [("NVIDIA GeForce RTX 4090", 24, 8.9)] * 2, ram_gib=128, cores=8)
    f = _flags(rec.recommend(model))
    assert "--spec-draft-head-quant" not in f and f["--dense-quant"] == "fp8" and "--moe-expert-gguf" in f


def test_two_cards_keep_the_pipeline_and_the_automatic_plan(tmp_path, monkeypatch):
    _host(monkeypatch, [("NVIDIA GeForce RTX 3060", 12, 8.6)] * 2, ram_gib=128, cores=8)
    f = _flags(rec.recommend(_model(tmp_path, "Flash-Next", weight_gib=135, **FLASH_NEXT)))
    assert f["--pp-size"] == "2" and "--moe-cache-auto" in f
    assert "--num-tokens" not in f and "--moe-cache-size" not in f and f["--memory-ratio"] == "0.85"


def test_the_one_card_flags_parse(tmp_path, monkeypatch):
    # every flag the recommendation writes must be one ft serve takes, with no conflicting pair
    import pytest
    pytest.importorskip("freetoken.server.args")
    from freetoken.server.args import parse_args

    _host(monkeypatch, [("NVIDIA GeForce RTX 3060", 12, 8.6)], ram_gib=128, cores=8)
    path = _model(tmp_path, "Flash-Next", weight_gib=135, **dict(FLASH_NEXT, architectures=["Qwen4ExpForConditionalGeneration"],
                                                                 torch_dtype="bfloat16"))
    r = rec.recommend(path)
    assert "--num-tokens" in r["flags"]
    args, _ = parse_args(["--model", path, "--tool-call-parser", "llama3", "--reasoning-parser", "off", *r["flags"]], False)
    assert args.moe_cache_size == 512 and args.moe_cache_auto is False and args.num_token_override == rec.ONE_CARD_CONTEXT + 8192
