"""A launch profile the console can propose for THIS host and THIS model.

Not a tuner: it reads what the machine has (GPUs, VRAM, RAM, cores, the model's own config) and
writes down the settings this fork's own measurements point to, each with the reason it is there.
Nothing is applied — the editor shows the flags and the person decides.

stdlib + the torch-free model reader only: the manager imports this."""

from __future__ import annotations

import json
import math
import os
import subprocess

from .models import is_gguf, q2_gguf_for, resolve_model

GiB = 1 << 30
# Qwen3.8-Flash-Next on one card whose VRAM the non-expert weights nearly fill (a 3060 12 GB):
# the context the KV is capped at. 262k fits but leaves prefill too little (72 tok/s) and a 250k
# prompt ended in "CUDA driver error: device not ready"; 128k runs prefill at 190 (guides/23)
ONE_CARD_CONTEXT = 131072


# ------------------------------------------------------------------ the host
def gpus() -> list[dict]:
    """[{index, name, total_bytes, free_bytes}] from nvidia-smi; [] when there is no GPU."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            found.append({"index": int(parts[0]), "name": parts[1],
                          "total_bytes": int(float(parts[2])) * (1 << 20), "free_bytes": int(float(parts[3])) * (1 << 20),
                          "compute_cap": float(parts[4]) if len(parts) > 4 and parts[4] else None})
        except ValueError:
            continue
    return found


def host_memory() -> dict:
    out = {}
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                k, v = line.split(":", 1)
                key = {"MemTotal": "total", "MemAvailable": "available"}.get(k)
                if key:
                    out[key] = int(v.split()[0]) * 1024
    except (OSError, ValueError):
        pass
    return out


# bytes per stored parameter, scales included: a 4-bit checkpoint is not 0.5 bytes/param on disk
BYTES_PER_PARAM = {"nvfp4": 0.58, "modelopt": 0.58, "mxfp4": 0.53, "awq": 0.6, "gptq": 0.6, "fp8": 1.06, None: 2.0}


def physical_cores() -> int:
    """Cores, not threads: the CPU expert workers get no benefit from the second thread of a core."""
    try:
        with open("/proc/cpuinfo") as fh:
            text = fh.read()
    except OSError:
        return os.cpu_count() or 4
    pairs = set()
    phys = core = None
    for line in text.splitlines():
        if line.startswith("physical id"):
            phys = line.split(":")[1].strip()
        elif line.startswith("core id"):
            core = line.split(":")[1].strip()
            pairs.add((phys, core))
    return len(pairs) or (os.cpu_count() or 4)


# ------------------------------------------------------------------ the model
def model_facts(path: str) -> dict:
    """What the checkpoint says about itself, plus the size of its weights on disk."""
    facts: dict = {"weight_bytes": 0}
    if os.path.isdir(path):
        for name in os.listdir(path):
            if name.endswith((".safetensors", ".gguf", ".bin")):
                try:
                    facts["weight_bytes"] += os.stat(os.path.join(path, name)).st_size
                except OSError:
                    pass
    try:
        with open(os.path.join(path, "config.json")) as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        return facts
    text = cfg.get("text_config") or {}
    get = lambda key, default=None: cfg.get(key, text.get(key, default))  # noqa: E731
    quant = cfg.get("quantization_config") or text.get("quantization_config") or {}
    layer_types = get("layer_types") or []
    facts.update({
        "layer_types": layer_types,
        "hidden_size": get("hidden_size"),
        "moe_intermediate_size": get("moe_intermediate_size") or get("intermediate_size"),
        "model_type": cfg.get("model_type"),
        "architecture": (cfg.get("architectures") or [None])[0],
        "num_layers": get("num_hidden_layers"),
        "num_experts": get("num_experts") or get("n_routed_experts") or get("num_local_experts"),
        "num_kv_heads": get("num_key_value_heads"),
        "head_dim": get("head_dim") or (get("hidden_size") and get("num_attention_heads")
                                        and get("hidden_size") // get("num_attention_heads")),
        "max_context": get("max_position_embeddings"),
        "quant": quant.get("quant_method") or quant.get("quant_algo"),
        "vision": bool(cfg.get("vision_config") or text.get("vision_config")),
        "mtp": bool(get("mtp_num_hidden_layers")) or _has_mtp_weights(path),
    })
    return facts


def _has_mtp_weights(path: str) -> bool:
    """A checkpoint that ships its MTP head says so in its weight index, whatever its config calls it."""
    try:
        with open(os.path.join(path, "model.safetensors.index.json")) as fh:
            return any(k.startswith("mtp.") or ".mtp." in k for k in json.load(fh).get("weight_map", {}))
    except (OSError, ValueError):
        return False


def kv_layers(facts: dict) -> int:
    """Layers that hold a KV cache. A GDN hybrid keeps one every few layers (the rest carry a
    recurrent state instead), so counting every layer overstates the KV cost several times over."""
    types = facts.get("layer_types") or []
    if types and any("linear" in str(x) for x in types):
        return sum(1 for x in types if "full" in str(x)) or len(types)
    return facts.get("num_layers") or 0


def kv_bytes_per_token(facts: dict, quantized: bool) -> int:
    """K+V for one token, 16-bit unless the KV cache is q8_0 (1.88x smaller)."""
    layers, kv_heads, head_dim = kv_layers(facts), facts.get("num_kv_heads"), facts.get("head_dim")
    if not (layers and kv_heads and head_dim):
        return 0
    per_token = 2 * layers * kv_heads * head_dim * 2
    return int(per_token / 1.88) if quantized else per_token


def expert_bytes(facts: dict) -> int:
    """Roughly what the routed experts weigh: they are read per token, not resident, so the VRAM
    left for KV is the weights MINUS this."""
    experts, layers = facts.get("num_experts"), facts.get("num_layers")
    hidden, inter = facts.get("hidden_size"), facts.get("moe_intermediate_size")
    if not (experts and layers and hidden and inter):
        return 0
    bpp = BYTES_PER_PARAM.get(facts.get("quant"), 2.0)
    return int(layers * experts * 3 * hidden * inter * bpp)  # gate, up, down


# ------------------------------------------------------------------ the recommendation
def recommend(model: str, *, extra_dirs: list[str] | None = None, experts: str | None = None) -> dict:
    """{flags: [...], notes: [{flag, why}], host: {...}} — the flags a person would otherwise
    have to read the guides for. Each note says why, so nothing has to be taken on faith.
    ``experts="checkpoint"`` keeps the checkpoint's own experts although a Q2_0 GGUF sits next to
    it (the benchmark measures either one on request); otherwise the GGUF is proposed when it is there."""
    path = resolve_model(model, extra_dirs)
    if is_gguf(path):  # the rules read a checkpoint's config.json; without it a MoE would be taken for a dense model
        raise ValueError("no recommended settings for a GGUF model: the rules read a checkpoint's config.json, which a GGUF does not have")
    facts = model_facts(path) if os.path.isdir(path) else {}
    cards, mem, cores = gpus(), host_memory(), physical_cores()
    vram = min((g["total_bytes"] for g in cards), default=0)
    total_vram = sum(g["total_bytes"] for g in cards)
    weights = facts.get("weight_bytes", 0)
    is_moe = bool(facts.get("num_experts"))
    experts_w = expert_bytes(facts) if is_moe else 0
    # what has to sit on the GPU: everything except the routed experts, which stream in per token
    resident = max(int(weights * 0.1), weights - experts_w) if weights else 0
    # What this host page-locks, when it has ever been measured. The expert banks have to be
    # page-locked before the GPU may read them and WSL caps that, so the flags below stand on
    # this figure -- pin_probe is stdlib-only, so importing it keeps this module torch-free.
    pin_cap = None
    if is_moe:
        from freetoken.moe import pin_probe

        if pin_probe.is_pin_capped():
            known = pin_probe.remembered()
            pin_cap = known.cap_bytes if known else None  # set only where the driver refused

    flags: list[str] = []
    notes: list[dict] = []
    # One card that the non-expert weights nearly fill, with Flash-Next: the automatic expert-cache
    # plan refuses to start there (its minimum counts a KV reserve and the prefill overlap's second
    # layer), while an explicit one-layer cache with a capped q4_0 KV runs as fast as two cards
    # (guides/23, 2026-09-19). Measured on Flash-Next only, so only Flash-Next gets it.
    one_card = (is_moe and facts.get("model_type") == "qwen4_exp" and len(cards) <= 1
                and bool(resident) and resident > vram * 0.75)
    # Flash-Next split across cards of 12 GB or more: the class two RTX 3060s were searched on for a
    # night (2026-10-13: 56 runs, each timed on a 16k-token prompt and on seven reference
    # prompts answered to their end, one flag changed at a time, winners measured twice). What it
    # found is proposed for this class only -- the 16-bit KV cache, a prefill chunk of 75% of the
    # free VRAM, a fixed MTP window, and 131k of context, which cost nothing there.
    split12 = (is_moe and facts.get("model_type") == "qwen4_exp" and len(cards) > 1 and bool(resident)
               and resident > vram * 0.75 and vram >= 11.5 * GiB)
    # the 2.25-bit expert tier (gguf.md): proposed when the checkpoint's Q2_0 GGUF sits next to it
    q2_gguf = q2_gguf_for(path) if facts.get("model_type") == "qwen4_exp" and is_moe and experts != "checkpoint" else None
    caps = [g.get("compute_cap") for g in cards if g.get("compute_cap")]
    fp8_cores = bool(caps) and max(caps) >= 8.9

    def add(flag: str, value: str | None, why: str, why_en: str) -> None:
        flags.append(flag)
        if value is not None:
            flags.append(value)
        notes.append({"flag": flag, "value": value, "why": why, "why_en": why_en})

    # --- bf16 is emulated before Ampere: measured 592 -> 285 tok/s of prompt processing on a 2060
    if caps and max(caps) < 8.0:
        sm = int(min(caps) * 10)
        add("--dtype", "float16",
            f"この GPU（sm_{sm}）は bfloat16 を持たないので、float16 で動かします。"
            "指定しないとプロンプト処理が半分程度まで落ちます（2060・Ornith で 592 → 285 tok/s の実測）。"
            "ただし読み込み時に変換のコピーが増えるので、VRAM がぎりぎりのモデルでは起動できないことがあります（その場合はこの行を外します）。",
            f"This GPU (sm_{sm}) has no bfloat16, so run in float16. Without it prompt processing drops to about half "
            "(592 -> 285 tok/s measured on a 2060 with Ornith). The conversion needs an extra copy while loading, so a model "
            "that barely fits in VRAM may not start with it (drop this line then).")

    # --- how many cards, and does the model fit on one?
    if len(cards) > 1 and resident and resident > vram * 0.75:
        add("--pp-size", str(len(cards)),
            f"エキスパート以外の重みが約 {resident / GiB:.1f} GiB で 1 枚（{vram / GiB:.0f} GiB）に収まらないので、層を {len(cards)} 枚に分けます。",
            f"The weights other than the experts are about {resident / GiB:.1f} GiB and do not fit one {vram / GiB:.0f} GiB card, "
            f"so the layers are split across {len(cards)}.")
        add("--gpu", ",".join(str(g["index"]) for g in cards), "pp のランク順に GPU を並べます。", "The GPUs in pipeline rank order.")
    elif len(cards) > 1:
        add("--gpu", "0", "モデルは 1 枚に収まるので、GPU 0 だけを使います。", "The model fits one card, so only GPU 0 is used.")

    # --- experts: where they run, and how much RAM they may take
    if is_moe:
        if vram <= 8 * GiB or one_card:
            add("--moe-strategy", "hybrid",
                f"VRAM が {vram / GiB:.0f} GiB と小さいので、GPU に載らないエキスパートは CPU で計算します。",
                f"With {vram / GiB:.0f} GiB of VRAM, experts that are not on the GPU are computed on the CPU.")
            # The split is planned against this host's pin cap, and that cap is not derivable
            # (see freetoken.moe.pin_probe): the fallback of 40% of guest RAM is off by 10x on
            # Windows 10 hosts, where the whole budget is about 1 GiB. So the note says which
            # figure the flag is standing on, and how to replace a guess with a measurement.
            if pin_cap is not None and pin_cap < 2 * GiB and experts_w > pin_cap:
                add("--moe-cpu-layers", "1.0",
                    f"この機械がページロックできる RAM は実測 {pin_cap / GiB:.2f} GiB で、エキスパートの "
                    f"{experts_w / GiB:.0f} GiB には足りません。全層を CPU で計算します"
                    "（auto でも同じ結論になりますが、こちらは起動時に測り直しません）。",
                    f"This machine page-locks {pin_cap / GiB:.2f} GiB (measured), short of the "
                    f"{experts_w / GiB:.0f} GiB of experts, so every layer decodes on the CPU. auto reaches the "
                    "same answer; this states it outright.")
            elif pin_cap is not None:
                add("--moe-cpu-layers", "auto",
                    f"CPU に回す層を、ページロックできる RAM の量（この機械の実測値 {pin_cap / GiB:.2f} GiB）から決めます。",
                    f"Which layers run on the CPU is decided from how much RAM can be page-locked "
                    f"(measured here: {pin_cap / GiB:.2f} GiB).")
            else:
                add("--moe-cpu-layers", "auto",
                    "CPU に回す層を、ページロックできる RAM の量から決めます。WSL にはその上限があり、"
                    "この機械ではまだ未実測です（`ft doctor pin` で測ると、起動時の層分けがこの機械の実測値に基づきます）。",
                    "Which layers run on the CPU is decided from how much RAM can be page-locked. WSL caps that and this "
                    "machine has not measured it yet ('ft doctor pin' makes the split stand on a measurement instead of a guess).")
            add("--moe-cpu-threads", str(max(2, min(cores - 2, 8))),
                f"物理コア {cores} 個から、ほかの処理のぶんを残した数です。",
                f"{cores} physical cores, leaving some for everything else.")
        if one_card and q2_gguf:
            n = 3 * int(facts.get("num_experts") or 0)
            add("--moe-cache-size", str(n),
                f"GPU に載せるエキスパートの枠を 3 層分（{n}）に固定します。Q2_0 の枠は NVFP4 の半分の大きさで、この数が 12 GB に入ります"
                "（3060 12GB 1 枚で生成 26.8 tok/s、2026-10-10）。",
                f"Keep three layers of experts on the GPU ({n} slots): Q2_0 slots are half the size of NVFP4's and this many fit a 12 GB card "
                "(26.8 tok/s generation on one 3060 12 GB, 2026-10-10).")
            add("--disable-moe-prefill-overlap", None,
                "実測した構成のまま重ね合わせは切ります。枠 3 層分なら `--moe-prefill-overlap` で戻せますが、1 枚での効きは未計測です。",
                "The overlap stays off, as measured; with three layers of slots `--moe-prefill-overlap` can turn it on, unmeasured on one card.")
        elif one_card:
            n = int(facts.get("num_experts") or 0)
            add("--moe-cache-size", str(n),
                f"GPU に載せるエキスパートの枠を 1 層分（{n}）に固定します。自動で決めると、この VRAM では最小の計画に KV の予約と"
                "重ね合わせの 2 層目が入って起動を断ります。固定すればその計算を通らず、残りが KV とプロンプト処理に回ります"
                "（3060 12GB 1 枚で生成 19.3 tok/s、2 枚と同じ）。",
                f"Keep exactly one layer of experts on the GPU ({n} slots). Sized automatically, the minimum plan on this much VRAM "
                "counts a KV reserve and the prefill overlap's second layer and refuses to start; a fixed size skips that plan, and "
                "the rest goes to KV and prompt processing (19.3 tok/s generation on one 3060 12 GB, the same as on two).")
            add("--disable-moe-prefill-overlap", None,
                "重ね合わせは枠が 2 層分要るので切ります。",
                "The prefill overlap needs two layers of slots, so it is off.")
        else:
            add("--moe-cache-auto", None,
                "空いている VRAM から、GPU に載せるエキスパートの枠を自動で決めます。",
                "The number of experts kept on the GPU is sized from the free VRAM.")
        if weights and mem.get("total") and weights > mem["total"]:
            cap = max(8, int((mem["total"] * 0.7) / GiB))
            add("--moe-bank-ram", f"{cap}G",
                f"重み {weights / GiB:.0f} GiB が RAM {mem['total'] / GiB:.0f} GiB に収まらないので、入る分だけ RAM に置き、残りは SSD から読みます。",
                f"{weights / GiB:.0f} GiB of weights do not fit {mem['total'] / GiB:.0f} GiB of RAM: keep what fits in RAM and read the rest from the SSD.")
        if vram - resident < 2 * GiB and vram <= 8 * GiB and not one_card:
            add("--disable-moe-prefill-overlap", None,
                "プロンプト処理の 2 バッファ分の VRAM が残らないので、重ね合わせを切ります。",
                "There is no VRAM left for prompt processing's second buffer, so the overlap is turned off.")

    # --- context: what fits in what is left after the weights
    # Context: a value that starts, not a prediction. What actually fits depends on buffers this
    # cannot see, so take the card's size as the tier and say where to look to raise it.
    max_ctx = facts.get("max_context") or 0
    per_token = kv_bytes_per_token(facts, quantized=is_moe)
    if max_ctx and one_card:
        ctx = min(max_ctx, ONE_CARD_CONTEXT)
        cap = ctx + 8192
        add("--kv-cache-dtype", "q4_0",
            f"KV を 4 ビットにします。{ctx:,} トークン分の KV が 1 GiB 前後に収まります。",
            f"A 4-bit KV cache: {ctx:,} tokens of KV fit in about 1 GiB.")
        add("--num-tokens", str(cap),
            f"KV を {cap:,} トークン（文脈 {ctx:,} ＋ 出力の余裕）で止めます。止めないと KV が残りの VRAM を全部取り、"
            "プロンプト処理の作業域が 0.17 GiB まで縮んで、1 回に 768 トークンしか読めなくなります（2060 で 106〜123 → 658 tok/s の差）。",
            f"Cap the KV at {cap:,} tokens (a {ctx:,} context plus room for the output). Uncapped, KV takes every byte left and "
            "prompt processing has 0.17 GiB to work in, 768 tokens at a time (106-123 vs 658 tok/s on a 2060).")
        add("--max-seq-len-override", str(ctx), "宣伝する長さと実際に入る長さをそろえます。",
            "The advertised context matches what actually fits.")
    elif max_ctx:
        # split12: 131k measured no slower than 65k on two RTX 3060s (Q2_0 experts 1,024 / 38.5 tok/s
        # against 1,013 / 37.0; NVFP4 668 / 28.7 against 663 / 29.7), so the longer one is where it starts
        tier = 131072 if split12 else 16384 if vram <= 8 * GiB else 65536 if vram <= 16 * GiB else 131072
        ctx = min(max_ctx, tier)
        # split12 keeps its KV cache at 16 bits: quantized, its prompt processing ran at less than
        # half. Two RTX 3060s: 258 -> 579 tok/s with the checkpoint's experts and 245 -> 660 with the
        # Q2_0 GGUF's, generation unchanged; the benchmark kept the 16-bit cache every time it tried
        # it there (2026-09-17, twice on 2026-10-12), and going back to q8_0 was turned down at 248
        # against 698 and 231 against 690. Smaller cards and other models keep q8_0: an RTX 2060 with
        # Ornith tried the 16-bit cache and did not keep it. The benchmark still tries q8_0 (kv_q8).
        kv16 = split12
        if kv16:
            per_token = kv_bytes_per_token(facts, quantized=False)
        elif is_moe:
            add("--kv-cache-dtype", "q8_0", "KV を量子化して、空いた VRAM をエキスパートに回します。",
                "Quantize the KV cache and give the VRAM it frees to the experts.")
        size = f"{ctx * per_token / GiB:.1f} GiB" if per_token else None
        add("--kv-reserve-tokens", str(ctx),
            f"まず起動できる長さです（KV {size or '不明'}、VRAM {vram / GiB:.0f} GiB のカード向け）。起動後に「改善提案」が GPU の空きを見て伸ばす値を出します。"
            + ("KV は量子化しません（16bit）。このモデルを複数のカードに分ける構成では、量子化するとプロンプト処理が半分以下になります"
               "（3060×2 の実測で 258 → 579 tok/s、生成は変わらず）。" if kv16 else ""),
            f"A length that starts (KV {size or 'unknown'}, for a {vram / GiB:.0f} GiB card). Once the server runs, "
            "“From measurements” proposes a longer one from the free VRAM."
            + (" The KV cache stays at 16 bits: with this model split across cards, a quantized one ran prompt processing at "
               "less than half (258 -> 579 tok/s measured on two RTX 3060s, generation unchanged)." if kv16 else ""))
        add("--max-seq-len-override", str(ctx), "宣伝する長さと実際に入る長さをそろえます。",
            "The advertised context matches what actually fits.")
    # --- prefill and dense weights: measured in this fork, and not upstream's defaults
    gdn = any("linear" in str(x) for x in facts.get("layer_types") or [])
    multi = len(cards) > 1 and resident and resident > vram * 0.75
    # Qwen4-35B-A3B (qwen4_moe) is taken with the 35B-A3B class it shares its size with: the Flash-Next
    # proposals above and below this line stand on Flash-Next measurements and are not carried over to it
    if gdn and (facts.get("model_type") == "qwen4_exp" or (facts.get("model_type") in ("qwen3_5_moe", "qwen4_moe") and not multi)):
        add("--prefill-mixer-pieces", "2",
            "プロンプト処理で GDN と attention だけをチャンクの中で 2 つに分け、チャンクを広げます（2060・Ornith で 490 → 649 tok/s、3060×2・Flash-Next で 437 → 546 tok/s の実測）。",
            "Runs GDN and attention over two pieces of each prefill chunk so the chunk can be wider (490 -> 649 tok/s on a 2060 with Ornith, 437 -> 546 on two 3060s with Flash-Next).")
    if facts.get("model_type") == "qwen4_exp":
        if fp8_cores or one_card:
            # one card: fp8 is what started and measured (26.8 tok/s with the Q2_0 experts); Q8_0 is
            # 6% more bytes and the one-card start that carried it ran out of VRAM while loading
            add("--dense-quant", "fp8",
                "エキスパート以外の bf16 の重みを読み込み時に fp8 にします。常駐分が 1 枚あたり 4.9 → 2.9 GB になり、空いた VRAM がエキスパートの枠に回ります。",
                "Quantizes the bf16 non-expert weights to fp8 at load: resident weights go from 4.9 to 2.9 GB per card, and the freed VRAM goes to the expert cache.")
        else:
            add("--dense-quant", "q8_0",
                "エキスパート以外の bf16 の重みを読み込み時に ggml Q8_0（int8）にします。常駐分が 1 枚あたり 4.9 → 3.1 GB になり、"
                "この GPU には fp8 のテンソルコアが無いので、同梱の int8 カーネルが fp8 より速く動きます（3060×2・Flash-Next で生成 +2〜6 tok/s、プロンプト処理 +3〜6%）。",
                "Quantizes the bf16 non-expert weights to ggml Q8_0 (int8) at load: resident weights go from 4.9 to 3.1 GB per card, and "
                "this GPU has no fp8 tensor cores, so the vendored int8 kernels beat fp8 (two 3060s with Flash-Next: +2..6 tok/s generation, +3..6% prompt processing).")
    if q2_gguf:
        add("--moe-expert-gguf", q2_gguf,
            "隣に見つかった Q2_0 の GGUF からエキスパートを読みます。速さを優先する構成です（バンク 63.5 GiB → 34 GB、1 トークンあたりの読みが半分、"
            "3060×2 で、最後まで答えさせた参照の 7 問が約 38 tok/s、NVFP4 は約 28。16k トークンのプロンプト処理は 1,024 対 668 tok/s）。"
            "答えは少し変わります（10 問で 9/10、考える長さは 35% 増）。答えの正確さが要るときはこの行を外します。",
            "Read the experts from the Q2_0 GGUF found next to the checkpoint: the fast tier (banks 63.5 GiB -> 34 GB, half the bytes per token; "
            "on two RTX 3060s seven reference prompts answered to their end at about 38 tok/s against NVFP4's 28, and a 16k-token prompt was "
            "read at 1,024 tok/s against 668). The answers change (9 of 10, thinking 35% longer); drop this line when accuracy matters.")
        add("--reasoning-budget", "6000",
            "2 bit のエキスパートは温度 0 で堂々巡りすることがあるので、思考を 6,000 トークンで打ち切って答えさせます。",
            "The 2-bit tier can think in circles at temperature 0; the thinking is cut at 6,000 tokens and the model answers from there.")
        if not one_card:  # one card: MTP 3 measured no gain (27.4 against 26.8), MTP 5 fell to eager, and the head copy did not fit
            if split12:
                # Seven reference prompts answered to their end on two RTX 3060s (2026-10-13): a fixed
                # window of 3, 4 or 5 tokens and a 5-token one cut by --spec-min-p 0.6 all wrote at
                # about 38 tok/s (no window: 21), so the window is chosen for what it leaves prompt
                # processing -- 1,010-1,028 tok/s with 4, 987-995 with 3, 902-927 with 5 or with min-p
                add("--spec-mtp", "4",
                    "MTP で 4 トークン先まで予測して、まとめて確かめます。3060×2 で、最後まで答えさせた 7 問の生成が 21 → 約 38 tok/s になります。"
                    "窓 3・4・5 と min-p 0.6 で生成は同じで、窓 5 と min-p はプロンプト処理が 1 割遅いので（902〜927 対 1,010〜1,028 tok/s）、固定の 4 にします。",
                    "Draft 4 tokens ahead with the MTP head and verify them together: on two RTX 3060s seven prompts answered to their end went from "
                    "21 to about 38 tok/s. Windows of 3, 4 and 5 and --spec-min-p 0.6 generate alike, and 5 or min-p cost a tenth of prompt "
                    "processing (902-927 against 1,010-1,028 tok/s), hence a fixed 4.")
            else:
                add("--spec-mtp", "5", "Q2_0 のエキスパートでは MTP の窓の固定費を削ってあり、MTP なしより生成が速くなります（3060×2 で 21 → 約 38 tok/s）。",
                    "On this tier the verify window's fixed costs are cut, and generation beats no window (21 -> about 38 tok/s on two RTX 3060s).")
                add("--spec-min-p", "0.6", "ヘッドの確信度が 0.6 を下回った最初のドラフトで窓を切ります。",
                    "End a window at the first draft the head scores below 0.6.")
            if not fp8_cores:
                add("--spec-draft-head-quant", "q4_0",
                    "ドラフトの採点を 4 bit に詰めた lm_head の複製で行います（Q8_0 の dense と組で使います）。3060×2 で、これが無いと生成が 38.7 → 32.0 tok/s に落ちます。",
                    "Score the drafts through a 4-bit copy of the lm_head (paired with the Q8_0 dense weights): without it generation fell from 38.7 to 32.0 tok/s on two RTX 3060s.")
    elif split12 and facts.get("mtp"):
        # the checkpoint's own experts: a fixed 3-token window. Same seven prompts: 16.9 -> 28.4 tok/s, prompt
        # processing unchanged (645 -> 662); 5 tokens wrote at 27.1, min-p 0.6 over 5 cost prompt processing
        # (546), and the 4-bit draft head did too (544), so neither is proposed here
        add("--spec-mtp", "3",
            "MTP で 3 トークン先まで予測して、まとめて確かめます。3060×2 で、最後まで答えさせた 7 問の生成が 16.9 → 28.4 tok/s になり、プロンプト処理は変わりません。",
            "Draft 3 tokens ahead with the MTP head and verify them together: on two RTX 3060s seven prompts answered to their end went from "
            "16.9 to 28.4 tok/s, and prompt processing did not change.")
    if one_card and q2_gguf:
        add("--prefill-chunk-budget", "0.5",
            "1 枚に Q2_0 のエキスパートのとき、チャンクに空き VRAM の 50% まで。75% では 25k トークンのプロンプトが途中のチャンクで VRAM 切れになりました（3 回）。50% は 4,608 トークンのチャンクで最後まで読めます（202 tok/s）。",
            "With the Q2_0 experts on one card, let a prefill chunk take 50% of the free VRAM: at 75% a 25k-token prompt ran out of VRAM in a later chunk (three runs); at 50% it read to the end in 4,608-token chunks (202 tok/s).")
    elif one_card:
        add("--prefill-chunk-budget", "0.75",
            "プロンプト処理の 1 チャンクが空き VRAM の 75% まで使えるようにします（2 枚構成で 510 → 700 tok/s の実測と同じ設定）。",
            "Let one prefill chunk use 75% of the free VRAM (the setting measured at 510 -> 700 tok/s on two cards).")
    elif split12:
        add("--prefill-chunk-budget", "0.75",
            "プロンプト処理の 1 チャンクが空き VRAM の 75% まで使えるようにします。3060×2 の 16k トークンのプロンプトで、NVFP4 は 555 → 662 tok/s、"
            "Q2_0 は 834 → 1,010〜1,028 tok/s。90% にすると Q2_0 ではサーバが落ち、NVFP4 では遅くなる（614）ので、75% で止めます。",
            "Let one prefill chunk use 75% of the free VRAM: on two RTX 3060s a 16k-token prompt went from 555 to 662 tok/s with the checkpoint's "
            "experts and from 834 to 1,010-1,028 with the Q2_0 ones. At 90% the server died with the Q2_0 experts and was slower with the "
            "checkpoint's (614), so 75% is where it stops.")
    if facts.get("model_type") in ("qwen3_5_moe", "qwen4_exp", "qwen4_moe") and (vram <= 8 * GiB or one_card):
        add("--host-embedding", None, "埋め込み表を RAM に置いて、その分の VRAM を KV に回します。",
            "Keep the embedding table in RAM and give its VRAM to the KV cache.")

    # --- the rest
    if one_card:
        add("--memory-ratio", "0.95", "1 枚に収めるため、VRAM をほぼ使い切ります（画面を出しているカードでは起動しないことがあります）。",
            "Use nearly all the VRAM to fit one card (a card that also drives a display may not start).")
    else:
        add("--memory-ratio", "0.85", "画面表示やほかのアプリが使う VRAM の余地を残します。",
            "Leave VRAM for the display and other applications.")
    add("--max-running-req", "1", "1 リクエストずつ処理します（小さいカードでは同時実行より安定します）。",
        "One request at a time (steadier than concurrency on small cards).")
    if facts.get("vision"):
        add("--mm-encoder-weights", "cpu", "画像の処理を CPU で行い、VRAM を使いません。",
            "Images are encoded on the CPU, using no VRAM.")
    add("--host", "0.0.0.0", "同じ LAN のほかの PC や Docker からつながるようにします。",
        "Reachable from other PCs on the LAN and from Docker.")
    add("--decode-log-interval", "5", "生成中の速度をログで追えるようにします。",
        "Generation speed shows up in the log while it runs.")

    return {
        "model": path,
        "flags": flags,
        "notes": notes,
        "host": {
            "gpus": cards, "cores": cores, "memory": mem, "resident_bytes": resident, "expert_bytes": experts_w,
            "model": {k: v for k, v in facts.items() if k != "weight_bytes"},
            "weight_bytes": weights,
        },
    }
