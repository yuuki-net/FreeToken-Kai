from __future__ import annotations

import collections
import contextlib
import errno
import gc
import itertools
import math
import os
import re
import time
from dataclasses import replace
from datetime import timedelta
from typing import Any, Callable, Dict, Iterable, Iterator, NamedTuple, Tuple

import torch
from freetoken.attention import AttnType, attention_backend_info, create_attention_backend
from freetoken.attention.linear import LinearAttnBackend, gdn_slot
from freetoken.core import Batch, Context, Req, set_global_ctx
from freetoken.distributed import (
    ParallelGroup,
    ParallelState,
    TorchDistributedImpl,
    create_pynccl_impl,
    destroy_parallel_state,
    get_parallel,
    set_parallel_state,
    set_pp_info,
    set_tp_info,
    shard_weights,
)
from freetoken.gpu_select import gpu_identity
from freetoken.checkpoint.ftw import ftw_tensor_names, is_ftw_checkpoint
from freetoken.layers import OffloadMoELayer, ParallelLMHead, VocabParallelEmbedding, iter_moe_layers, iter_ops, set_rope_device
from freetoken.layers.quantization import LayerKind, QuantBackend, QuantKind, finalize_quant, set_quant_backend
from freetoken.layers.quantization.names import name_set
from freetoken.moe.offload_cache import iter_offload_moe_layers
from freetoken.mm.config import ENCODER_SECTIONS
from freetoken.models import create_model, load_weight
from freetoken.models.weight import ftw_lacks_vision
from freetoken.moe import is_offload_moe_strategy
from freetoken.moe.bank_file import BankFileError
from freetoken.moe.expert_banks import attach_resident_banks, load_expert_banks, pin_probe_enabled
from freetoken.moe.host_banks import HostResidency as _HostResidency, PinFailed
from freetoken.moe.locked_fetch import attach_locked_fetch, check_locked_fetch_config, locked_pool_tags, settle_banks, staging_reserve
from freetoken.moe.offload_cache import OffloadMoeCache, attach_offload_moe_cache, bank_layouts
from freetoken.moe.pool_policy import group_layers, make_pools, pool_of_layer, resolve_profile, split_slots, stage_floor
from freetoken.utils import (
    align_ceil,
    init_logger,
    is_pre_ampere,
    is_sm90_family,
    is_sm100_family,
    mem_GB,
    torch_dtype,
)

from .config import EngineConfig
from .graph import GraphRunner, _determine_cuda_graph_bs, get_free_memory
from .sample import BatchSamplingArgs, Sampler
from .spec import (
    SpecResult,
    accept_drafts,
    pack_spec_message,
    spec_message_len,
    unpack_spec_message,
)
from .spec_graph import spec_graph_applicable
from .spec_protocol import SpecRuntime
from freetoken.kvcache import create_kv_pool, resolve_pool_class
from freetoken.kvcache.format import FP8_DS_MLA, NONE, NVFP4_DS_MLA, KVFormat
from freetoken.kvcache.qsa_pool import QSAKVCache
from freetoken.kvcache.base import CacheRebuildRejected
from freetoken.kvcache.cache_status import _supports_swa_ratio
from freetoken.kvcache.linear_state_pool import (
    _linear_pool_min_slots, _linear_pool_num_slots, state_pool_bytes,
)
from freetoken.utils.decode_sample import run_forward

logger = init_logger(__name__)

def _disable_unsafe_cpu_moe_graphs(config: EngineConfig, executor, dtype, tp_cpu_group) -> None:
    """Collective over the TP ranks; ``executor`` None is a rank whose CPU expert pool runs in another rank, which has no
    CPU IO of its own to capture."""
    safe = torch.tensor([executor.graph_capture_safe(dtype) if executor is not None else 1], dtype=torch.int32)
    if config.tp_info.size > 1:
        torch.distributed.all_reduce(safe, op=torch.distributed.ReduceOp.MIN, group=tp_cpu_group)
    if not safe.item():
        logger.warning_rank0("CPU MoE IO/handshake is not graph-safe on every TP rank for this dtype; disabling decode graphs")
        # Clear explicit sizes too; GraphRunner gives them priority over max_bs, including on rebuild.
        object.__setattr__(config, "cuda_graph_bs", [])
        object.__setattr__(config, "cuda_graph_max_bs", 0)


def _clamp_decode_batch_to_pools(config: EngineConfig, pool_sizes: list[int]) -> None:
    """Clamp the decode batch so every GPU-decoded layer's routed experts fit in its pool."""
    num_experts = config.model_config.num_experts
    small = [s for s in pool_sizes if s < num_experts]
    if not small:
        return
    # a decode step routes every row of every request, decode_rows_per_req rows each
    limit = min(small) // (config.model_config.num_experts_per_tok * config.decode_rows_per_req)
    if config.max_running_req > limit:
        logger.warning_rank0(
            f"the smallest MoE slot pool has {min(small)} slots; lowering max_running_req "
            f"{config.max_running_req} -> {limit} so a decode step fits in it"
        )
        object.__setattr__(config, "max_running_req", limit)
    if config.cuda_graph_max_bs is None or config.cuda_graph_max_bs > limit:
        object.__setattr__(config, "cuda_graph_max_bs", limit)
    if config.cuda_graph_bs is not None:
        object.__setattr__(config, "cuda_graph_bs", [bs for bs in config.cuda_graph_bs if bs <= limit])


def _require_offload_cache_size(cache_size: int, num_experts: int) -> None:
    """The offload MoE cache needs at least one slot per expert per layer. A too-small size
    (e.g. a bare offload run with moe_cache_size unset and auto disabled) must fail loudly."""
    if cache_size < num_experts:
        raise ValueError(
            f"moe_cache_size={cache_size} is too small: need at least num_experts={num_experts} "
            f"slots. Pass --moe-cache-size/--moe-cache-rate, or use --moe-cache-auto "
            f"(the default for offload/hybrid backends when no cache-sizing flag is given; "
            f"--moe-strategy cpu always sizes its own fixed two-layer buffer and ignores "
            f"cache-sizing flags)."
        )


def _flashinfer_available() -> bool:
    from freetoken.kernel.backend import is_flashinfer_installed

    return is_flashinfer_installed()


def _sgl_flash_attn_available() -> bool:
    from freetoken.kernel.backend import is_rocm

    if is_rocm():
        return False
    try:
        from sgl_kernel.flash_attn import flash_attn_with_kvcache  # noqa: F401
    except Exception as exc:
        detail = next((line.strip() for line in str(exc).splitlines() if line.strip()), "")
        logger.warning_rank0(
            "sgl_kernel.flash_attn is unavailable; auto attention backend falls back to fi "
            f"({type(exc).__name__}: {detail})"
        )
        return False
    return True


def _startup_kv_budget(memory_ratio: float, init_free_memory: int, new_free_memory: int) -> int:
    """Bytes available to the KV pool at startup: ratio-scaled pre-load free memory minus
    what the resident model consumed. Kept as a pure function so the composition with the
    pool families' ``solve_num_pages`` stays CPU-testable."""
    return int(memory_ratio * init_free_memory) - (init_free_memory - new_free_memory)


def _page_table_width(max_seq_len: int, page_size: int) -> int:
    """Column count for the page table. ``_write_page_table`` writes WHOLE trailing pages, so the
    highest column touched is ``align_ceil(max_seq_len, page_size) - 1`` -- which the 32-alignment
    alone does not cover once page_size > 32 (an unaligned --max-seq-len-override on DSV4's P=128
    or trtllm's forced 64 would index past the row)."""
    return align_ceil(align_ceil(max_seq_len, page_size), 32)


def _log_context_limit(config, num_tokens: int) -> None:
    """Say at boot how long a request can be, and what caps it.

    The limit is min(model limit, KV pool), and nothing else reports the second term: /v1/models
    shows the model's own limit, and --moe-cache-auto gives KV only its --kv-reserve-tokens floor
    (8192 by default) and the rest to experts. So a server started without the context flags
    looked like a 128k model to the client and refused the first long chat with "prompt is too
    long: N tokens > 8221 maximum" (upstream #403), the only place the number ever appeared.
    """
    limit = int(config.max_seq_len)
    if num_tokens >= limit:
        logger.info_rank0(f"context limit {limit} tokens (KV pool {num_tokens} tokens)")
        return
    if getattr(config, "moe_cache_auto", False):
        # Not "--kv-reserve-tokens {limit}": on a small card the model limit does not fit (a
        # 6 GB 2060 holds ~20k for gpt-oss-20b), and a boot that does not fit already stops with
        # the largest reserve that does (resolve_moe_cache_auto), so point there instead.
        fix = (
            f"--kv-reserve-tokens, up to {limit} (the VRAM comes out of the expert cache; a value "
            "that does not fit stops the boot and names the largest that does)"
        )
    else:
        fix = "--num-tokens, or a higher --memory-ratio"
    logger.warning_rank0(
        f"context limit {num_tokens} tokens: the KV pool holds {num_tokens} of the {limit} the "
        f"model allows, so prompt + output past {num_tokens} is refused with \"prompt is too "
        f"long\" (clients reading /v1/models still see {limit}). To raise it: {fix}; or pass "
        f"--max-seq-len-override {num_tokens} so the advertised limit matches"
    )


def _seq_limits(config, num_tokens: int) -> tuple[int, int]:
    """(longest request, page-table width). A decode step may widen a request by decode_rows_per_req - 1 provisional rows past its length, so requests get that much less and the table still covers the widened tail."""
    limit = min(config.max_seq_len, num_tokens)
    return limit - (config.decode_rows_per_req - 1), _page_table_width(limit, config.page_size)


def _required_attn_types(model_config) -> frozenset[AttnType]:
    """Backend-driving attention types of this model, from the group-spec walk
    (single source shared with the pool factory and the KV cost model). getattr
    fallbacks: duck-typed test configs may not implement the spec walk; for those,
    dsv4_args marks DSV4 (the real config declares a DSV4 attention group)."""
    specs_fn = getattr(model_config, "kv_cache_group_specs", None)
    if specs_fn is None:
        if getattr(model_config, "dsv4_args", None) is not None:
            return frozenset({AttnType.DSV4})
        return frozenset({AttnType.FULL})
    types = frozenset(
        spec.attn_type for spec in specs_fn() if spec.attn_type.backend_driven
    )
    return types or frozenset({AttnType.FULL})


def _backend_parts_serve(name: str, required: frozenset[AttnType], kv_format: KVFormat = NONE) -> bool:
    return all(
        required <= attention_backend_info(part).supported_types and kv_format.name in attention_backend_info(part).kv_formats
        for part in name.split(",")
    )


def _backend_requirements_met(name: str) -> bool:
    # flashinfer first across ALL parts: the sgl probe logs a "falls back to fi" warning,
    # which would mislead when the candidate is about to fail on flashinfer anyway.
    infos = [attention_backend_info(part) for part in name.split(",")]
    if any(i.requires_flashinfer for i in infos) and not _flashinfer_available():
        return False
    if any(i.requires_sgl_kernel for i in infos) and not _sgl_flash_attn_available():
        return False
    if any(i.requires_sm100 for i in infos) and not is_sm100_family():
        return False
    return True


def _resolve_auto_attention_backend(required: frozenset[AttnType], kv_format: KVFormat = NONE) -> str:
    """First candidate (in per-type priority order) whose arch condition holds,
    whose packages are installed, and whose every comma part serves ALL required
    types. Reproduces the historical hardware tree for FULL-only models:
    sm_100 -> trtllm, sm_90+sgl_kernel -> "fa,fi", flashinfer -> fi, else triton."""
    candidates: list[tuple[str, bool]] = []
    if AttnType.DSV4 in required:
        candidates.append(("dsv4_sparse", True))
    if AttnType.DSV41 in required:
        candidates.append(("dsv41_sparse", True))
    if required & {AttnType.MLA, AttnType.DSA}:
        candidates.append(("dsa", True))
    if AttnType.BSA in required:
        candidates.append(("m3_sparse", True))
    if AttnType.QSA in required:
        candidates.append(("qsa_sparse", True))
    if AttnType.SWA in required:
        candidates.append(("triton", True))
    if AttnType.FULL in required:
        candidates += [
            ("trtllm", is_sm100_family()),
            ("fa,fi", is_sm90_family()),
            # flashinfer's JIT attention fails on Turing (sm_75) at head_dim 256 ("unspecified
            # launch failure" in BatchPrefillWithPagedKVCache); the Triton backend serves it.
            # An explicit --attention-backend fi is still accepted.
            ("fi", not is_pre_ampere()),
            ("triton", True),
        ]
    for name, arch_ok in candidates:
        if not arch_ok:
            continue
        if not _backend_parts_serve(name, required, kv_format):
            continue
        if not _backend_requirements_met(name):
            continue
        return name
    raise RuntimeError(
        "No attention backend can serve attention types "
        f"{sorted(t.value for t in required)} with KV format {kv_format.name} on this machine."
    )


def _spec_runner():
    from freetoken.engine.spec_protocol import SPEC_RUNNER
    from freetoken.models.register import _load_attr

    return _load_attr(*SPEC_RUNNER.split(":"))


def _adjust_spec_config(config, override, windowed_kv: bool) -> None:
    """Resolve k and the method's own limits, then check what every speculative method needs of the target."""
    # Kai: upstream's verify path runs through forward_logits, which does not know --spec-mtp's
    # extend-batch windows
    if getattr(config, "spec_mtp", 0) > 0:
        raise ValueError("--speculative-algorithm and --spec-mtp are two speculative decoders; pick one")
    runner = _spec_runner()
    if getattr(config, "is_pp", False) and not runner.serves_pipeline(config):
        raise ValueError(
            f"--speculative-algorithm {config.speculative_algorithm} does not run under --pp-size for "
            f"{config.hf_config.architectures[0]}: only dflash on a target without linear attention does "
            "(the Qwen3.5 / Flash-Next families have --spec-mtp there)"
        )
    runner.adjust_config(config, override)
    override("spec_slot_states", runner.slot_states(config))
    if windowed_kv and not runner.target_may_be_windowed(config):
        raise ValueError(
            "speculative decoding does not support targets with sliding-window or DSV4 window-tier KV yet: "
            "their window frees would release slots a verify step still reads"
        )
    # at config time: the state pool that holds the handlers is built only after the weights load
    if unverified := [s.name for s in config.model_config.slot_states if s.verify is None]:
        raise ValueError(f"speculative decoding does not support per-request state {unverified} yet: it declares no verify handler")
    parts = [p.strip() for p in config.attention_backend.split(",")]
    graph = attention_backend_info(parts[-1]).uniform_extend_graph
    if graph == "host_plan" and len(parts) == 2 and attention_backend_info(parts[0]).uniform_extend_graph == "device":
        # verify steps run on the decode part; a prefill part that captures on device serves them better
        logger.info_rank0(f"speculative decoding: attention backend {config.attention_backend} -> {parts[0]}")
        override("attention_backend", parts[0])
    elif graph == "none":
        raise ValueError(
            f"speculative decoding needs a decode attention backend that captures multi-row graphs "
            f"(fa, triton or fi), got {config.attention_backend!r}"
        )


def _validate_kv_format(config, model_config) -> None:
    pool_cls = resolve_pool_class(model_config)
    indexer_kv_dtype = getattr(config, "indexer_kv_dtype", "auto")
    if indexer_kv_dtype not in ("auto", "bfloat16", "fp8"):
        raise ValueError(f"--indexer-kv-dtype must be auto, bfloat16 or fp8, got {indexer_kv_dtype!r}")
    if indexer_kv_dtype == "bfloat16" and config.dtype != torch.bfloat16:
        raise ValueError(f"--indexer-kv-dtype bfloat16 needs --dtype bfloat16, got {config.dtype}")
    if indexer_kv_dtype != "auto" and pool_cls is not QSAKVCache:
        raise ValueError(f"--indexer-kv-dtype applies to QSA attention models; {model_config.model_type} has none")
    kv_format = getattr(config, "kv_format", NONE)
    if not kv_format.quantized:
        return
    if kv_format.name not in pool_cls.kv_formats:
        raise ValueError(f"--kv-cache-dtype {kv_format.name}: {pool_cls.__name__} only stores {sorted(pool_cls.kv_formats)}")
    if config.dtype != torch.bfloat16:
        raise ValueError(f"--kv-cache-dtype {kv_format.name} needs --dtype bfloat16, got {config.dtype}")
    if config.tp_info.size != 1:
        raise ValueError(f"--kv-cache-dtype {kv_format.name} does not support tensor parallelism yet")


def _validate_attention_backend_choice(config, override, required: frozenset[AttnType]) -> None:
    """Config-time type x backend capability check for the resolved (or explicit)
    backend string: every comma part must serve every required type and have its
    packages/arch available. Replaces the per-model gates; in particular this is
    where a DSV4 or MLA checkpoint rejects a generic backend before weights load,
    and where a generic model rejects dsa/dsv4_sparse."""
    from freetoken.attention import validate_attn_backend
    from freetoken.kernel.backend import is_rocm

    # Name membership first (ArgumentTypeError listing the supported names): the CLI already
    # ran this, but the programmatic EngineConfig path reaches here unvalidated and would
    # otherwise die on a bare KeyError from the info lookup below.
    validate_attn_backend(config.attention_backend, allow_auto=False)

    model_config = config.model_config
    backend_parts = [p.strip() for p in config.attention_backend.split(",")]
    for part in backend_parts:
        info = attention_backend_info(part)
        missing = required - info.supported_types
        if missing:
            valid = [
                name
                for name in (
                    "fa", "fi", "trtllm", "triton", "dsa", "dsv4_sparse", "m3_sparse",
                    "qsa_sparse",
                )
                if required <= attention_backend_info(name).supported_types
            ]
            missing_names = "/".join(sorted(t.value for t in missing))
            raise ValueError(
                f"{getattr(model_config, 'model_type', 'model')} uses {missing_names} "
                f"attention, which backend {part!r} does not support; valid backends: "
                f"{', '.join(valid)} (or auto), got {config.attention_backend!r}."
            )
        kv_format = getattr(config, "kv_format", NONE)
        if kv_format.name not in info.kv_formats:
            raise ValueError(
                f"--kv-cache-dtype {kv_format.name}: backend {part!r} cannot read that format, "
                f"got {config.attention_backend!r}."
            )
        if AttnType.SWA in required and not info.consumes_attn_spec:
            # SWA models drive window/sinks/sm_scale through the per-call AttentionSpec;
            # a backend that drops it would attend with the wrong window silently.
            raise ValueError(
                f"backend {part!r} does not consume the per-call AttentionSpec that "
                f"SWA models require, got {config.attention_backend!r}."
            )

    # --kv-cache-dtype: only these backends dequantize the code slabs. Any other backend
    # would read the uint8 codes as 16-bit floats -- no exception, just wrong numbers --
    # and "auto" resolves to flashinfer on sm_80+, so this is the common case on every card
    # newer than the one it was developed on, not an exotic one.
    #
    # qsa_sparse belongs here and the list is not interchangeable with it: a Flash-Next
    # checkpoint resolves to qsa_sparse and CANNOT run on triton (triton serves FULL/SWA,
    # not QSA), so demanding triton here would make the flag unreachable on exactly the
    # model family it suits best.
    from freetoken.kvcache.kv_quant import resolve as _resolve_kv_quant

    _DEQUANTIZING_BACKENDS = ("triton", "qsa_sparse")
    if _resolve_kv_quant(getattr(config, "kv_cache_dtype", None)) is not None:
        wrong = [p for p in backend_parts if p not in _DEQUANTIZING_BACKENDS]
        if wrong:
            raise ValueError(
                f"--kv-cache-dtype {config.kv_cache_dtype} is only read by the "
                f"{' and '.join(_DEQUANTIZING_BACKENDS)} attention backends; got "
                f"{config.attention_backend!r}. Pass --attention-backend triton (or let a "
                f"Flash-Next checkpoint resolve to qsa_sparse), or drop --kv-cache-dtype."
            )

    # An explicitly-selected backend may require a package that isn't installed. Auto
    # never resolves to one of these when its package is missing, so this only fires for
    # explicit --attention-backend choices.
    for part in backend_parts:
        info = attention_backend_info(part)
        if info.requires_flashinfer and not _flashinfer_available():
            if is_rocm():
                raise RuntimeError(
                    f"Attention backend {part!r} uses CUDA-only FlashInfer kernels "
                    "unavailable on ROCm; use --attention-backend auto or triton."
                )
            raise RuntimeError(
                f"Attention backend {config.attention_backend!r} requires flashinfer, which is "
                "not installed. Install it with `pip install 'freetoken[fi]'` (or "
                "'freetoken[accel]'), or use --attention-backend triton."
            )
        if info.requires_sgl_kernel and not _sgl_flash_attn_available():
            if is_rocm():
                raise RuntimeError(
                    f"Attention backend {part!r} uses CUDA-only sgl_kernel kernels "
                    "unavailable on ROCm; use --attention-backend auto or triton."
                )
            raise RuntimeError(
                f"Attention backend {config.attention_backend!r} requires sgl_kernel, which is "
                "not installed. Install it with `pip install 'freetoken[sgl]'` (or "
                "'freetoken[accel]'), or use --attention-backend triton."
            )
        if info.requires_sm100 and not is_sm100_family():
            raise RuntimeError(
                f"Attention backend {config.attention_backend!r} requires a compute capability "
                "10.x GPU: flashinfer's trtllm-gen kernels ship sm_100a/103a cubins only. "
                "Use --attention-backend fi (or triton) instead."
            )

    if required & {AttnType.MLA, AttnType.DSA}:
        # Plain MLA/DSA runs on page_size 1; the kpool indexer layout needs 64.
        _kpool_ratio = max(
            (s.index_ratio for s in model_config.kv_cache_group_specs() if s.mla),
            default=1,
        )
        want_page = 64 if _kpool_ratio > 1 else 1
        if config.page_size != want_page:
            logger.warning_rank0(
                f"Page size {config.page_size} is auto-adjusted to {want_page} "
                f"for latent-KV attention."
            )
            override("page_size", want_page)

    for part in backend_parts:
        info = attention_backend_info(part)
        if info.page_sizes is not None and config.page_size not in info.page_sizes:
            override("page_size", info.page_sizes[-1])
            logger.warning_rank0(
                f"Page size is overridden to {info.page_sizes[-1]} for the {part} backend"
            )


def _to_pinned_host(t: torch.Tensor) -> torch.Tensor:
    """A pinned + mapped host copy of ``t`` (FreeToken's cudaHostAlloc: Portable | Mapped, so
    the GPU can dereference it in place); plain host memory when there is no CUDA allocator
    (CPU-only tests)."""
    t = t.to("cpu")
    try:
        from freetoken.kernel.pinned import copy_to_pinned_tensor

        return copy_to_pinned_tensor(t.contiguous())
    except Exception:  # noqa: BLE001
        return t


def _host_embedding_keys(model, config: EngineConfig) -> frozenset[str]:
    """State-dict keys of the tables --embed-weights host keeps in pinned host RAM."""
    if config.embed_weights != "host":
        return frozenset()
    # a tied LM head reads its whole table every step, so that table stays on the GPU
    tied = {id(op.tied_embedding) for op in iter_ops(model) if isinstance(op, ParallelLMHead) and op.tied_embedding is not None}
    tables = {
        id(op.weight) for op in iter_ops(model) if type(op) is VocabParallelEmbedding and id(op) not in tied and not op.quant_method.online
    }
    keys = frozenset(key for key, t in model.state_dict().items() if id(t) in tables)
    if not any(type(op) is VocabParallelEmbedding for op in iter_ops(model)) and config.is_pp:
        return keys  # a pipeline rank without the embedding: another rank moves its table
    if not keys and tied:
        raise ValueError(
            "--embed-weights host: this model's embedding table is tied to its LM head, which reads the whole table "
            "every step; serve it with --embed-weights gpu"
        )
    if not keys:
        raise ValueError(
            f"--embed-weights host: {type(model).__name__} has no plain embedding table to move (an --online-quant "
            "table stays on the GPU); serve it with --embed-weights gpu"
        )
    return keys


def _streamed_encoder_keys(model, config: EngineConfig) -> frozenset[str]:
    """State-dict keys of the encoder blocks --mm-encoder-weights host streams, for a model that names them
    (``encoder_block_prefix``): they load to host RAM, so the GPU never holds the whole tower."""
    prefix = getattr(model, "encoder_block_prefix", None)
    if prefix is None or not config.builds_tower or config.mm.encoder_weights != "host":
        return frozenset()
    return frozenset(key for key in model.state_dict() if key.startswith(prefix))


def _online_quant_keys(model, config: EngineConfig) -> frozenset[str]:
    """State-dict keys of the bf16 weights an online quant method converts in finalize; they load to host RAM so the GPU holds one of them at a time."""
    if not config.online_quant:
        return frozenset()
    to_checkpoint = config.model_config.quant.name_map.to_checkpoint
    ops = [op for op in iter_ops(model) if getattr(op, "quant_method", None) is not None and op.quant_method.online]
    names = [name for op in ops for name in to_checkpoint(op.prefix)]
    missed = [p for p in config.online_quant_modules if not any(map(name_set((p,)), names))]
    if missed:
        example = to_checkpoint(next(op.prefix for op in iter_ops(model) if getattr(op, "prefix", "")))[0]
        raise ValueError(
            f"--online-quant-modules: no layer --online-quant {config.online_quant} converts matches {', '.join(missed)}; "
            f"give the checkpoint's module names, e.g. {example!r}"
        )
    if not ops:
        raise ValueError(
            f"--online-quant {config.online_quant}: {config.model_path} has no layer it converts; the checkpoint quantizes "
            "its Linear layers and tables, or they must stay as stored"
        )
    weights = {id(op.weight) for op in ops}
    return frozenset(key for key, t in model.state_dict().items() if id(t) in weights)


def _pinned_copy(key: str, t: torch.Tensor) -> torch.Tensor:
    from freetoken.kernel.pinned import alloc_pinned_tensor

    try:
        host = alloc_pinned_tensor(*t.shape, dtype=t.dtype)
    except RuntimeError as exc:
        raise PinFailed(
            f"cudaHostAlloc refused {t.nbytes / 2**20:.0f} MiB for {key} (--embed-weights host); "
            "free host RAM or serve with --embed-weights gpu"
        ) from exc
    host.copy_(t)
    return host


def _make_dummy_weight_state_dict(
    model_state: Dict[str, torch.Tensor],
    *,
    device: torch.device,
    host_prefixes: Tuple[str, ...] = (),
    host_keys: frozenset[str] = frozenset(),
    staged_keys: frozenset[str] = frozenset(),
) -> Dict[str, torch.Tensor]:
    state_dict: Dict[str, torch.Tensor] = {}
    fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2)
    for key, param in model_state.items():
        if host_prefixes and key.startswith(host_prefixes):
            state_dict[key] = _to_pinned_host(torch.randn(param.shape, dtype=param.dtype))
        elif param.dtype in fp8_dtypes:
            # torch.randn is not implemented for fp8; fill via a uint8 view with small
            # codes (avoid NaN/inf fp8 encodings). Lets dummy-weight startup work for
            # block-fp8 models (the dense fp8 linears are fp8 regardless of moe_strategy).
            t = torch.empty(param.shape, dtype=param.dtype, device=device)
            t.view(torch.uint8).random_(0, 16)
            state_dict[key] = t
        elif param.dtype.is_floating_point or param.dtype.is_complex:
            state_dict[key] = torch.randn(param.shape, dtype=param.dtype, device=device)
        elif param.dtype == torch.uint8 and key.endswith("weight_scale_inv"):
            # MXFP8 e8m0 exponent codes: 127 encodes scale 1.0; zeros would collapse
            # every scale to 2^-127 and zero the model. Scoped BY NAME: other uint8
            # buffers are packed payloads whose bytes mean something else entirely
            # (GGUF blocks embed fp16 scales -- 0x7F7F is fp16 NaN), so they
            # keep the benign all-zeros fill below.
            state_dict[key] = torch.full(param.shape, 127, dtype=param.dtype, device=device)
        else:
            state_dict[key] = torch.zeros(param.shape, dtype=param.dtype, device=device)
        if key in host_keys:
            state_dict[key] = _pinned_copy(key, state_dict[key])
        elif key in staged_keys:
            state_dict[key] = state_dict[key].cpu()
    return state_dict


def _keep_local_weights(
    weights: Iterable[Tuple[str, torch.Tensor]], model_state: Dict[str, torch.Tensor]
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Pipeline ranks: drop the tensors of layers another rank serves before they are moved
    to this GPU. An unknown key that IS a local layer's still surfaces in load_state_dict."""
    dropped = 0
    for key, weight in weights:
        if key in model_state:
            yield key, weight
        else:
            dropped += 1
            del weight
    logger.info(f"pipeline: skipped {dropped} tensors served by other ranks")


def _remap_weights(weights, remap, model_state: Dict[str, torch.Tensor]):
    for key, weight in weights:
        yield from remap(key, weight, model_state)


def _host_embedding_ignored(config, host_prefixes: tuple[str, ...]) -> str | None:
    """The warning for --host-embedding on a model that does not build a host embedding.

    The flag marks the model config (``embed_host``); only the model families that read that
    mark move the table to pinned RAM (Qwen3.5-MoE, Qwen3.8-Flash-Next), and the rest built it in
    VRAM with no word -- Flash-Next did so until it read the mark, measured to free nothing on a
    12 GB single-card start (-0.01 GiB), and a fork running Kai took it for working. Returns None
    when the table did move, when the flag is off, or on a pipeline rank that does not own it."""
    if not getattr(config, "host_embedding", False) or not getattr(config, "pp_is_first", True):
        return None
    if "model.embed_tokens." in host_prefixes:
        return None
    arch = getattr(getattr(config, "model_config", None), "model_type", None) or "this model"
    return (
        f"--host-embedding has no effect on {arch}: its embedding table is built in VRAM as "
        "usual (only the Qwen3.5-MoE and Qwen3.8-Flash-Next families move it to pinned RAM). Drop "
        "the flag, or count "
        "the table in the VRAM budget."
    )


_MTP_PER_EXPERT_RE = re.compile(r"^mtp\.layers\.\d+\.mlp\.experts\.\d+\.")


def _mtp_experts_unreadable(model_path: str, got: list[str]) -> str:
    """Why --spec-mtp found no draft-head experts it could use, from the checkpoint's key names.

    The head's experts are read as the two stacked bf16 tensors ``mtp.layers.0.mlp.experts.
    {gate_up,down}_proj`` (the RadixArk Qwen3.8-Flash-Next-NVFP4 release). NVIDIA's release stores
    them per expert, 128x128 block-fp8 (``...experts.N.gate_proj.weight`` + ``weight_scale_inv``);
    the reader skips those as routed experts, so the capture came back empty -- which used to
    surface as "missing from the checkpoint" although the tensors are there."""
    try:
        from freetoken.models.loader import safetensors_weight_map

        keys = [k for k in safetensors_weight_map(model_path) if k.startswith("mtp.")]
    except Exception:  # noqa: BLE001 -- only here to word the error; FTW dirs have no index
        keys = []
    per_expert = [k for k in keys if _MTP_PER_EXPERT_RE.match(k)]
    if per_expert:
        fmt = "block-fp8" if any(k.endswith("weight_scale_inv") for k in per_expert) else "per-expert"
        return (
            f"--spec-mtp: this checkpoint stores the MTP draft head's experts one per expert in "
            f"{fmt} ({per_expert[0]}, {len(per_expert)} tensors), a layout the draft head does not "
            "read yet: it reads the two stacked bf16 tensors mtp.layers.0.mlp.experts."
            "{gate_up,down}_proj of the RadixArk Qwen3.8-Flash-Next-NVFP4 release. Start without "
            "--spec-mtp (--spec-mtp 0), or use that release."
        )
    return (
        f"--spec-mtp: the checkpoint has no MTP draft-head experts the head can read "
        f"(captured {got or 'none'}; {len(keys)} mtp.* tensors in the index). Start without "
        "--spec-mtp (--spec-mtp 0)."
    )


def _drop_unknown_mtp(weights, model_state: Dict[str, torch.Tensor]):
    """The reader keeps the checkpoint's mtp.* head; a process that did not build the draft
    head (spec off, or not the last pipeline rank) drops those tensors here."""
    dropped = 0
    for key, weight in weights:
        if key.startswith("mtp.") and key not in model_state:
            dropped += 1
            del weight
            continue
        yield key, weight
    if dropped:
        logger.info_rank0(f"skipped {dropped} MTP head tensors (draft head not built on this rank)")


def _quantize_at_load(
    weights: Iterable[Tuple[str, torch.Tensor]], model_state: Dict[str, torch.Tensor]
) -> Iterator[Tuple[str, torch.Tensor]]:
    """--dense-quant: a bf16 ``X.weight`` whose model buffer is fp8 and that has a sibling
    ``X.weight_scale`` buffer is quantized per output row on the fly (the checkpoint ships
    it unquantized). Anything else, including tensors already fp8, passes through."""
    from freetoken.kernel.triton.fp8_pertensor_linear import FP8, quantize_fp8_per_row
    from freetoken.models.gguf.dequant import GGML_Q8_0, quantize_q8_0, row_bytes

    quantized = q8 = 0
    for key, weight in weights:
        expected = model_state.get(key)
        scale_key = key[: -len(".weight")] + ".weight_scale" if key.endswith(".weight") else None
        if (
            expected is not None
            and expected.dtype == FP8
            and weight.dtype != FP8
            and weight.is_floating_point()
            and scale_key in model_state
        ):
            q, s = quantize_fp8_per_row(weight)
            quantized += 1
            yield key, q
            yield scale_key, s
        elif (
            # --dense-quant q8_0: the model buffer is the packed Q8_0 row and a bf16 [N, K] arrived
            expected is not None
            and expected.dtype == torch.uint8
            and weight.dim() == 2
            and weight.is_floating_point()
            and weight.shape[1] % 32 == 0
            and tuple(expected.shape) == (weight.shape[0], row_bytes(weight.shape[1], GGML_Q8_0))
        ):
            q8 += 1
            yield key, quantize_q8_0(weight)
        else:
            yield key, weight
    if q8:
        logger.info_rank0(f"--dense-quant: quantized {q8} dense projections to ggml Q8_0 at load")
    elif quantized:
        logger.info_rank0(f"--dense-quant: quantized {quantized} dense projections to per-row fp8 at load")
    else:
        logger.info_rank0("--dense-quant: nothing to quantize (the checkpoint quantized every dense projection itself)")


class WeightLoadError(RuntimeError):
    """The checkpoint itself could not be read. Resource and config failures keep their own type."""


def _is_resource_failure(exc: Exception) -> bool:
    if isinstance(exc, (torch.OutOfMemoryError, MemoryError, PinFailed)):
        return True
    # an anonymous mmap that does not fit raises ENOMEM, not MemoryError
    if isinstance(exc, OSError) and exc.errno == errno.ENOMEM:
        return True
    # torch has no type for a failed CPU allocation
    return isinstance(exc, RuntimeError) and "DefaultCPUAllocator" in str(exc)


@contextlib.contextmanager
def _weight_load_context():
    """Wrap a checkpoint read so the startup failure reason (log and /health) starts with WeightLoadError."""
    try:
        yield
    except Exception as exc:
        # BankFileError: the --moe-bank-ram file is Kai's own, written while the checkpoint is
        # read; a full disk there is not an unreadable checkpoint
        if _is_resource_failure(exc) or isinstance(exc, BankFileError):
            raise
        raise WeightLoadError(f"{type(exc).__name__}: {exc}") from exc


def _materialize_loaded_weight_state_dict(
    model_state: Dict[str, torch.Tensor],
    weights: Iterable[Tuple[str, torch.Tensor]],
    *,
    device: torch.device,
    host_prefixes: Tuple[str, ...] = (),
    host_keys: frozenset[str] = frozenset(),
    staged_keys: frozenset[str] = frozenset(),
) -> Dict[str, torch.Tensor]:
    """Cast each loaded tensor to its model-buffer dtype on ``device``; keys under
    ``host_prefixes`` (a model's ``host_resident_prefixes``: the embedding table under
    --host-embedding, or the draft head's own embedding copy) land in pinned host memory
    instead, and so do ``host_keys`` (the tables --embed-weights host moves)."""
    state_dict: Dict[str, torch.Tensor] = {}
    for key, weight in weights:
        expected = model_state.get(key)
        if expected is None and key.endswith(".input_scale"):
            # NOTE: the quant scheme may declare no input_scale for a layer whose FTW still stores one
            continue
        dtype = weight.dtype if expected is None else expected.dtype
        if key in host_keys:
            state_dict[key] = _pinned_copy(key, weight.to(dtype=dtype))
        elif host_prefixes and key.startswith(host_prefixes):
            state_dict[key] = _to_pinned_host(weight.to(dtype=dtype))
            del weight
            if device.type == "cuda":
                torch.cuda.empty_cache()  # the reader had placed it on the device
        elif key in staged_keys:
            # --online-quant: the bf16 weight waits in host RAM for finalize to convert it
            state_dict[key] = weight.to(device="cpu", dtype=dtype)
        else:
            state_dict[key] = weight.to(device=device, dtype=dtype)
    return state_dict


def _encoder_bank_bytes(model) -> int:
    """Pinned host bytes of an encoder tower whose blocks are streamed (--mm-encoder-weights
    host): they come out of the same pin quota as the expert banks (WSL2 caps it), so the bank
    residency planner has to see them."""
    streamer = getattr(getattr(model, "visual", None), "_streamer", None)
    bank = getattr(streamer, "bank", None)
    return int(bank.numel() * bank.element_size()) if bank is not None else 0


class ForwardOutput(NamedTuple):
    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor
    copy_done_event: torch.cuda.Event
    # --spec-mtp: the committed tokens of this step and the drafts for the next window
    spec: Any = None


# the stacked bf16 experts of the draft head, as the reader yields them
_MTP_EXPERT_RE = re.compile(r"^mtp\.layers\.0\.mlp\.experts\.(gate_up_proj|down_proj)$")

# FT_SPEC_TRACE=n: log the first n verify windows (ids, samples, drafts, top logits)
_SPEC_TRACE_LEFT = [int(os.environ.get("FT_SPEC_TRACE", "0") or 0)]
# FT_SPEC_CHECK_STEP=n: cross-check the first n one-row verify windows (FT_SPEC_MAX_DRAFTS=0)
# against the plain decode path from the same state: per-layer residual stream, final logits,
# and the GDN state each path leaves behind
_SPEC_CHECK_STEP_LEFT = [int(os.environ.get("FT_SPEC_CHECK_STEP", "0") or 0)]
# FT_SPEC_PROFILE=1: synchronize between the phases of a verify step and log their mean wall
# time every 20 steps (the syncs themselves add a little, so read it as a breakdown, not a total)
_SPEC_PROFILE = os.environ.get("FT_SPEC_PROFILE") == "1"
# FT_STEP_PROFILE=1: the same phase timer for every decode step (and verify window), on every
# pipeline rank -- where a step's time goes between the ranks' forwards and the hand-offs
_STEP_PROFILE = os.environ.get("FT_STEP_PROFILE") == "1"


class _SpecProfiler:
    """Phase timer for the verify step: ``mark(name)`` synchronizes the device and charges
    the time since the previous mark to ``name``; ``step()`` closes a step and logs the
    per-phase means every ``every`` steps."""

    def __init__(self, every: int = 20) -> None:
        self.every = every
        self.totals: dict[str, float] = {}
        self.order: list[str] = []
        self.steps = 0
        self._t = None

    def start(self) -> None:
        torch.cuda.synchronize()
        self._t = time.perf_counter()

    def mark(self, name: str) -> None:
        if self._t is None:
            return
        torch.cuda.synchronize()
        now = time.perf_counter()
        if name not in self.totals:
            self.totals[name] = 0.0
            self.order.append(name)
        self.totals[name] += now - self._t
        self._t = now

    def step(self) -> None:
        self._t = None
        self.steps += 1
        if self.steps % self.every:
            return
        n = self.steps
        total = sum(self.totals.values())
        parts = " ".join(f"{k}={1000 * v / n:.1f}" for k, v in ((k, self.totals[k]) for k in self.order))
        logger.warning(f"step profile (ms/step over {n} steps, total {1000 * total / n:.1f}): {parts}")
        self.totals = {k: 0.0 for k in self.order}
        self.steps = 0


def _traceback_tail(exc: BaseException, lines: int = 14) -> str:
    """The last frames of an exception's traceback (capture-failure diagnostics)."""
    import traceback

    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).strip().splitlines()
    return "\n".join(tb[-lines:])


def _penalize_window(logits: torch.Tensor, penalty, drafts) -> torch.Tensor:
    """A verify window's logits under the request's presence / frequency penalties (upstream
    #527 counts one logits row per request). Row j of the window has read the committed output
    and the drafts before it, so its counts are the request's plus one per draft in
    ``drafts[:j]`` -- what a plain decode would have counted by then had it sampled them."""
    _, counts, presence, frequency = penalty
    out = logits.float().clone()
    seen = counts.clone()
    for j in range(out.shape[0]):
        if 0 < j <= len(drafts):
            seen[int(drafts[j - 1])] += 1
        out[j] -= frequency * seen + presence * (seen > 0)
    return out


def _count_window_tokens(penalty, accepted) -> None:
    """Add a verified window's committed tokens to the request's penalty counts."""
    counts = penalty[1]
    idx = torch.tensor(list(accepted), dtype=torch.long, device=counts.device)
    counts.index_add_(0, idx, torch.ones_like(idx, dtype=counts.dtype))


def _expand_sampling_args(args: BatchSamplingArgs, rows: int) -> BatchSamplingArgs:
    """Per-row sampling params for a verify window (one request, ``rows`` logits rows). The
    request's penalties are left out: the window applies them itself (_penalize_window)."""
    if args.penalties:
        args = replace(args, penalties=[])
    if args.temperatures is None and args.force_token is None:
        return args
    if (args.temperatures is None or args.temperatures.numel() == rows) and (
        args.force_token is None or args.force_token.numel() == rows
    ):
        return args

    def ex(t):
        return None if t is None else t.expand(rows).contiguous()

    return BatchSamplingArgs(
        ex(args.temperatures), top_k=ex(args.top_k), top_p=ex(args.top_p), force_token=ex(args.force_token)
    )


def _pinned_empty(shape, dtype: torch.dtype) -> torch.Tensor:
    """An uninitialized pinned host tensor (allocated as bytes: the pinned allocator knows
    uint8 for sure)."""
    from freetoken.kernel.pinned import alloc_pinned_tensor

    numel = 1
    for d in shape:
        numel *= int(d)
    raw = alloc_pinned_tensor(numel * torch.empty((), dtype=dtype).element_size(), dtype=torch.uint8)
    return raw.view(dtype).view(*shape)


class Engine:
    def __init__(self, config: EngineConfig):
        assert not torch.cuda.is_initialized()
        if config.is_pp:
            # Pipeline: the ranks split the LAYERS, so every layer sees TP=1; the PP info is
            # what the model, the bank loaders and rank-0 logging consult.
            start, end = config.pp_layer_range
            set_pp_info(
                rank=config.tp_info.rank, size=config.tp_info.size,
                start=start, end=end, num_layers=config.full_model_config.num_layers,
            )
            tp = ParallelGroup(rank=0, size=1)
            set_parallel_state(ParallelState(tp=tp))
            self._uses_shard_specs = False
            set_tp_info(rank=0, size=1)
        else:
            tp = ParallelGroup(rank=config.tp_info.rank, size=config.tp_info.size)
            set_parallel_state(ParallelState(tp=tp))
            # True when the family opts into ShardSpec dense slicing + split routed experts under --tp > 1
            self._uses_shard_specs = _validate_parallel(config, tp)
            set_tp_info(rank=config.tp_info.rank, size=config.tp_info.size)
        self.pp_comm = None  # set by _init_communication under --parallel pp
        # --spec-mtp: draft depth; the stacked bf16 MTP experts captured at load, quantized into
        # the offload cache's extra bank layer (see _append_mtp_bank)
        self.spec_k = int(getattr(config, "spec_mtp", 0) or 0)
        self._draft_head = None  # (packed rows, kind, vocab) under --spec-draft-head-quant
        self._spec_profiler = None
        self._spec_graph = None  # SpecVerifyGraph once captured (end of __init__)
        self._spec_graphs: dict = {}  # width -> SpecVerifyGraph (--spec-min-p: every width 2..K+1)
        self.spec_min_p = float(getattr(config, "spec_min_p", 0.0) or 0.0)
        self._mtp_raw: Dict[str, torch.Tensor] = {}
        self._mtp_bank_host: Dict[str, torch.Tensor] | None = None
        self._mtp_bank_bytes = 0
        self._mtp_bank_layers = 0
        # --spec-mtp-gguf on a GGUF model: the head's experts keep the MTP file's ggml rows, a bank
        # layer of their own types (its tag and MMQ tails), instead of being quantized to the model's
        self._mtp_gguf_target = False
        self._mtp_bank_tag = None
        self._mtp_bank_tails: Dict[str, int] | None = None
        if self.spec_k > 0:
            from freetoken.kvcache import qsa_pool as _qsa_pool

            _qsa_pool.SPECULATIVE_TOKENS = self.spec_k  # before the pool exists
        set_quant_backend(_adjust_ftw_quant_backend(config.model_path, QuantBackend.parse(config.quant_backend)))
        _ensure_expandable_segments()  # before the first CUDA allocation below

        from freetoken.gpu_select import bind_assigned_gpu

        self.device = bind_assigned_gpu(config.tp_info.rank)
        _adjust_config(config)
        if not config.use_dummy_weight:
            from freetoken.moe.bank_pack import check_served_packed

            # a checkpoint packed by `ft bank pack` has no routed-expert tensors: say so now,
            # not as a missing key after the dense weights have loaded
            check_served_packed(
                config.model_path, moe_bank_ram=config.moe_bank_ram,
                offload=is_offload_moe_strategy(config.moe_strategy),
            )
        torch.manual_seed(42)
        self.stream = torch.cuda.Stream()
        # two: overlap scheduling launches the next prefill before the previous one is drained
        self.prefill_started_events = itertools.cycle([torch.cuda.Event(enable_timing=True) for _ in range(2)])
        torch.cuda.set_stream(self.stream)
        self.dtype = config.dtype
        self.config = config  # retained for runtime cache rebuild (rebuild_runtime_cache)
        # KV pool family fixed at construction from the model config: its classmethods own the
        # page-token geometry and cost arithmetic the engine needs BEFORE the pool exists
        # (num_pages sizing, --moe-cache-auto); the instance owns rebuild/validation after.
        self._pool_cls = resolve_pool_class(config.model_config)
        self.ctx = Context(config.page_size)
        self.ctx.prefill_mixer_pieces = int(getattr(config, "prefill_mixer_pieces", 1) or 1)
        set_global_ctx(self.ctx)

        self.tp_cpu_group = self._init_communication(config)
        free_min, free_max = self._sync_get_memory()
        init_free_memory = free_max  # startup KV sizing keeps cross-rank MAX (unchanged)
        self._baseline_free = free_min  # rebuild baseline: cross-rank MIN, deterministic across ranks
        logger.info_rank0(f"Free memory before loading model: {mem_GB(init_free_memory)}")

        # before the placement's meta-device build, whose attention layers make their rotary tables
        set_rope_device(self.device)
        # the routed experts split across the TP ranks, their input all-reduced by attention
        self.split_experts = (
            self._place_experts(config)
            if self._uses_shard_specs and getattr(config.model_config, "is_moe", False) and config.model_config.moe_intermediate_size > 0
            else None
        )

        # ======================= Model initialization ========================
        with torch.device("meta"), torch_dtype(config.dtype):
            self.model = create_model(config.model_config)
        if self.spec_k > 0 and config.pp_is_last and getattr(self.model, "mtp", None) is None:
            raise ValueError(
                f"--spec-mtp: {type(self.model).__name__} builds no MTP draft head (supported: "
                "the Qwen3.5-MoE family and Qwen3.8-Flash-Next, with mtp.* tensors in the checkpoint)"
            )
        if self.pp_comm is not None:
            width = getattr(self.model, "pp_hidden_width", None)
            if width is None:
                raise NotImplementedError(
                    f"--pp-size is not supported for {type(self.model).__name__}: the "
                    "model does not declare pp_hidden_width / a layer-split forward"
                )
            self.pp_comm.configure(int(width), self.dtype)
            logger.info(
                f"pipeline rank {config.tp_info.rank}/{config.tp_info.size}: layers "
                f"[{config.pp_layer_range[0]}, {config.pp_layer_range[1]}) on {self.device}"
            )
        self._load_weights(config)
        if config.builds_tower:
            from freetoken.models.blocks import SupportsMultimodal

            if not isinstance(self.model, SupportsMultimodal):
                raise TypeError(
                    f"{type(self.model).__name__} has encoders registered but lacks the SupportsMultimodal hooks; "
                    "run with --text-model-only"
                )
            # before the residency snapshot, so streamed blocks are not charged as resident weights
            self.model.place_encoder_weights(config.mm.encoder_weights)
        self._encoder_pinned_bytes = _encoder_bank_bytes(self.model)
        # draft weights load before any pool is sized, so every free-memory read below counts them
        self.spec: SpecRuntime | None = _spec_runner()(config, self) if config.speculative_algorithm is not None else None
        post_weights_free = self._sync_get_memory()[0]
        self._weights_bytes = self._baseline_free - post_weights_free
        # Pool-budget baseline for the desktop cache sliders: free VRAM after the weights are
        # resident but before ANY runtime cache pool (MoE expert cache below, KV pages, GDN
        # state) is allocated. This is the stable "if all free VRAM went to one pool" budget —
        # unlike a query-time mem_get_info it doesn't drift with allocator caching, CUDA
        # graphs, or other processes. Cross-rank MIN, deterministic across ranks.
        self._post_weights_free = post_weights_free
        self.moe_offload_cache = None
        self.cpu_moe_executor = None
        # Host-side auxiliary stores (--embed-weights host tables, qwen4_exp's pinned PLE table): after the weights so a
        # load failure is not masked, before the MoE offload cache so the bank residency
        # planning sees the pin quota the table already spent.
        host_embeds = [
            op for op in iter_ops(self.model)
            if type(op) is VocabParallelEmbedding and not op.quant_method.online and not op.weight.is_cuda
        ]
        self._host_tables_bytes = sum(op.weight.nbytes for op in host_embeds)
        if host_embeds:
            logger.info_rank0(f"Embedding tables in pinned host RAM (--embed-weights host): {mem_GB(self._host_tables_bytes)}")
        if hasattr(self.model, "load_host_tables"):
            with _weight_load_context():
                self._host_tables_bytes += int(self.model.load_host_tables(config) or 0)
        self._host_tables_bytes += self._mtp_bank_bytes  # the draft head's pinned bank layer
        self._host_tables_bytes += getattr(self, "_host_resident_bytes", 0)  # --host-embedding
        self._host_tables_bytes += self._encoder_pinned_bytes  # the vision tower's streamed blocks
        self._host_tables_bytes += _linear_state_host_bytes(config)  # --linear-state-host-slots
        if is_offload_moe_strategy(config.moe_strategy):
            self._init_offload_moe_cache(config)
        if hasattr(self.model, "prepare_for_runtime"):
            self.model.prepare_for_runtime()
        self.encoder_cache = None
        self.mm_processor = None
        if config.active_encoders and not config.encodes_here:
            # a later pipeline rank: the first rank encodes, this one only ropes the image rows
            logger.info(
                f"Multimodal: pipeline rank {config.tp_info.rank} leaves the encoders to rank 0"
            )
        elif config.active_encoders:
            from freetoken.mm.encoder_cache import EncoderCache
            from freetoken.mm.processor import get_mm_processor

            self.mm_processor = get_mm_processor(config.model_path, config.mm)
            self.encoder_cache = EncoderCache(storage=config.mm.embed_cache_device)
            logger.info_rank0(
                f"Multimodal enabled: {type(self.mm_processor).__name__}, encoders "
                f"{[e.kind for e in config.active_encoders]} on {config.mm.encoder_weights}"
                + (f" ({config.mm.resolve_encoder_dtype(config.dtype)})" if config.builds_tower else "")
                + f", serving {sorted(config.served_modalities)}"
            )
            if config.builds_tower:
                self._warmup_encoders()
        elif any(getattr(config.hf_config, key, None) is not None for key in ENCODER_SECTIONS):
            logger.info_rank0(
                "Multimodal disabled: --text-model-only"
                if config.mm.text_model_only
                else "Multimodal disabled: --mm-disable"
                if config.mm.disabled_encoders
                else "Multimodal disabled: no encoder registered for this architecture"
            )

        # ======================= KV cache initialization ========================
        new_free = self._sync_get_memory()[1]
        # The engine measures the budget and settles the sibling GDN state pool's bytes
        # off it; the KV pool family owns every geometry-specific formula behind the rest.
        available_memory = _startup_kv_budget(config.memory_ratio, init_free_memory, new_free)
        available_memory -= state_pool_bytes(config)
        if self.spec is not None:
            # the pool solves pages from its own cost; hand it the share its pages get next to the draft's
            spec_fixed, draft_page = self._spec_budget(config)
            page_bytes, fixed_bytes = self._pool_cls.kv_cost(config)[:2]
            available_memory = fixed_bytes + (available_memory - spec_fixed - fixed_bytes) * page_bytes // (page_bytes + draft_page)
        self.num_pages = self._pool_cls.solve_num_pages(config, available_memory)
        if config.is_pp:
            self.num_pages = self._agree_pipeline_num_pages(config, self.num_pages)
        num_tokens = self.num_pages * config.page_size
        self.ctx.kv_cache = self.kv_cache = create_kv_pool(
            config, self.num_pages, device=self.device, dtype=self.dtype
        )

        # ======================= Linear (GatedDeltaNet) state initialization ========================
        linear_group = config.model_config.linear_attention_group()
        if linear_group is not None:
            from freetoken.kvcache.linear_state_pool import LinearStatePool

            self.linear_state_pool = LinearStatePool(
                group=linear_group,
                num_slots=_linear_pool_num_slots(config),
                dtype=self.dtype,
                device=self.device,
                tp_size=config.tp_size,
                slot_states=config.slot_states,
                ssm_dtype=config.ssm_state_dtype,
            )
            host_slots = _linear_state_host_slots(config)
            if host_slots:
                self.linear_state_pool.enable_host_tier(host_slots)
                logger.info(
                    f"GDN snapshots: {host_slots} pinned host slots behind the device ones, "
                    f"{mem_GB(host_slots * self.linear_state_pool.bytes_per_slot())} "
                    "(--linear-state-host-slots)"
                )
            self.ctx.linear_state_pool = self.linear_state_pool
        else:
            self.linear_state_pool = None

        # ======================= Page table initialization ========================
        # NOTE: 1. aligned to 128 bytes; 2. store raw locations instead of pages
        self.max_seq_len, aligned_max_seq_len = _seq_limits(config, num_tokens)
        _log_context_limit(config, num_tokens)
        self.ctx.page_table = self.page_table = torch.zeros(  # + 1 for dummy request
            (config.max_running_req + 1, aligned_max_seq_len),
            dtype=torch.int32,
            device=self.device,
        )
        # Pools routed by the shared table but deriving reads through their own mappings (DSV4)
        # re-point here (and again on any table realloc). The graph-input snapshot that reads
        # through them belongs to the attention backend, built later in init_capture_graph.
        self.kv_cache.attach_page_table(self.page_table)
        if tp.size > 1 and not tp.is_bound:
            raise RuntimeError("TP ParallelGroup communicator was not bound before serving")

        # ======================= Attention backend initialization ========================
        self.ctx.attn_backend = self.attn_backend = create_attention_backend(
            config.attention_backend, config.model_config
        )
        self.linear_backend = LinearAttnBackend(self.device, self.linear_state_pool) if self.linear_state_pool is not None else None

        # ======================= Sampler initialization ========================
        self.sampler = Sampler(self.device, config.model_config.vocab_size)

        # padded rows replay this request, so it carries one token per decode row
        self.dummy_req = Req(
            input_ids=torch.zeros(config.decode_rows_per_req, dtype=torch.int32, device="cpu"),
            table_idx=config.max_running_req,
            cached_len=0,
            output_len=1,
            uid=-1,
            sampling_params=None,  # type: ignore
            cache_handle=None,  # type: ignore
        )
        # padded/dummy rows index the GDN padding slot (0) so gather/scatter hits scratch.
        # Naive GDN keys state by table_idx, where slot 0 is a live request and the dummy's own row is the scratch.
        if self.linear_state_pool is not None and config.cache_type == "hybrid_radix":
            self.dummy_req.linear_slot_idx = self.linear_state_pool.padding_slot
        self.page_table[self.dummy_req.table_idx].fill_(num_tokens)  # point to dummy page

        # ======================= Verify state initialization ========================
        if config.decode_rows_per_req > 1 and self.linear_state_pool is not None:
            self.linear_state_pool.attach_verify_scratch(config.max_running_req, config.decode_rows_per_req)
        if self.spec is not None:
            self.spec.attach(self)

        post_free_memory = self._sync_get_memory()[0]
        logger.info_rank0(f"Free memory after initialization: {mem_GB(post_free_memory)}")
        self._preallocate_prefill_scratch(config)

        # ======================= Graph capture initialization ========================
        self.graph_runner = self._make_graph_runner(config.cuda_graph_bs, init_free_memory, aligned_max_seq_len)
        # pre-map before the prefill warmup so its persistent buffers come from the cache
        self._premap_vram()
        # Chunk size decides the prefill transient, so it has to be settled before anything
        # measures or warms at that size. Backend-independent: the buffers are the model's.
        self._autosize_prefill_chunk(config)
        if config.attention_backend.split(",")[0] == "triton":
            # Prefill runs on the first comma part; warm its autotune cache.
            self._warmup_prefill()
        if self.spec_k > 0:
            if self._premap_enabled():
                # the verify-window graphs carve their own pools: hand the pre-mapped memory
                # back for the capture, then take the remainder again below
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            self._build_draft_head(config)
            self._capture_spec_graph()
            self._premap_vram()
        if config.is_pp:
            self._resettle_pipeline_prefill_chunk(config)
        self._prefill_group = self._init_prefill_group(config)

    def _init_prefill_group(self, config: EngineConfig):
        """--pp-prefill-group (engine/prefill_group.py): the holder of deferred chunks on the
        rank that groups them, else None."""
        from freetoken.engine.prefill_group import PrefillGroup, unusable_reason

        size = int(getattr(config, "pp_prefill_group", 1) or 1)
        reason = unusable_reason(
            size=size, pp_comm=self.pp_comm, max_running_req=config.max_running_req,
            model=self.model, offload_cache=self.moe_offload_cache,
        )
        if reason is None:
            logger.info(f"--pp-prefill-group: up to {size} prefill chunks per expert-bank pass on this rank")
            return PrefillGroup(size)
        if size > 1 and not (self.pp_comm is not None and self.pp_comm.is_first):
            logger.warning(f"--pp-prefill-group {size} is off on this rank: {reason}")
        return None

    def flush_deferred_prefill(self) -> None:
        """Run the prefill chunks --pp-prefill-group is holding, if any: every local layer over
        every chunk in order, then the draft head over each chunk. Call on the engine stream."""
        group = getattr(self, "_prefill_group", None)
        if group is None or not group.chunks:
            return
        chunks = group.take()
        logger.info(
            f"grouped prefill: {len(chunks)} chunks, {sum(c.rows for c in chunks)} tokens, "
            f"from position {chunks[0].batch.reqs[0].cached_len - chunks[0].rows}"
        )
        hiddens = self.model.forward_prefill_group(chunks)
        mtp = getattr(self.model, "mtp", None) if self.spec_k > 0 else None
        if mtp is not None:
            for k, (chunk, hidden) in enumerate(zip(chunks, hiddens)):
                # The head's successor id for the chunk's last row. A chunk's own ids end at its
                # last row (ChunkedReq keeps the prompt only up to the chunk), so the forward path
                # uses the rank's sample there; a held chunk has no sample. The next held chunk's
                # first id is the true next token; past the group's last chunk it is not scheduled
                # yet, so the target's greedy token stands in. Either way it is one row of the
                # head's KV: it moves draft acceptance, never the output.
                if k + 1 < len(chunks):
                    successor = int(chunks[k + 1].batch.input_ids[0].item())
                else:
                    successor = self.model.prefill_group_next_token(hidden)
                self.model.set_last_hidden(hidden)
                # a non-final chunk only extends the head's KV (no drafting)
                self._mtp_draft(chunk.batch, chunk.rows, row=chunk.rows - 1, next_token=successor, draft=False)
        if self.cpu_moe_executor is not None:
            self.cpu_moe_executor.raise_if_unhealthy()

    @property
    def holds_deferred_prefill(self) -> bool:
        group = getattr(self, "_prefill_group", None)
        return group is not None and bool(group.chunks)

    def _maybe_defer_prefill(self, batch: Batch) -> ForwardOutput | None:
        """--pp-prefill-group, before a forward: hold ``batch`` when it is a chunk the group may
        take (its output), else run what is held first and return None -- the held chunks are
        older than ``batch`` and anything else may read their state."""
        group = getattr(self, "_prefill_group", None)
        if group is None:
            return None
        from freetoken.engine.prefill_group import groupable
        from freetoken.layers.moe import cpu_prefill_max_tokens, prefill_split_limit

        # a chunk the split prefill takes moves only part of each layer, like one the CPU takes
        # whole: neither streams banks, so neither is grouped
        short = max(cpu_prefill_max_tokens(), prefill_split_limit())
        deferrable = groupable(batch, cpu_prefill_max_tokens=short)
        if not (deferrable and group.accepts(batch)):
            self.flush_deferred_prefill()
        return self._defer_prefill_chunk(batch) if deferrable else None

    def _defer_prefill_chunk(self, batch: Batch) -> ForwardOutput:
        """Hold a prefill chunk for --pp-prefill-group: everything a forward does at its step
        except the model -- take the residual stream, plan the pieces from the request as it is
        now, advance the request -- and a no-token output, which the scheduler does not read for
        a chunk. Runs the group once it is full."""
        from freetoken.engine.prefill_group import DeferredChunk
        from freetoken.models.prefill_pieces import plan_prefill_pieces

        rows = int(batch.input_ids.numel())
        hidden = self.pp_comm.recv_hidden(rows)  # the previous rank is blocked sending it
        pieces = None
        if getattr(self.model, "pp_prefill_pieces", False) and self.ctx.prefill_mixer_pieces >= 2:
            pieces = plan_prefill_pieces(
                batch, self.ctx.prefill_mixer_pieces, self.ctx.attn_backend, self.device,
                self.ctx.linear_state_pool,
            )
        if self.spec_k > 0:
            batch.spec_all_rows = False
        for req in batch.reqs:
            req.complete_one()
        if self._prefill_group.add(DeferredChunk(batch, hidden, rows, pieces)):
            self.flush_deferred_prefill()
        tokens_cpu = torch.zeros(batch.size, dtype=torch.int32)
        done = torch.cuda.Event()
        done.record(self.stream)
        spec_res = SpecResult([0], []) if self.spec_k > 0 else None
        return ForwardOutput(tokens_cpu.to(self.device), tokens_cpu, done, spec_res)

    @staticmethod
    def _premap_enabled() -> bool:
        return os.environ.get("FREETOKEN_PREMAP_VRAM") == "1"

    def _preallocate_prefill_scratch(self, config: EngineConfig) -> None:
        """Below Ampere the prefill paths dequantize into persistent scratches (MoE experts in
        chunks, fp8 projections). Take them now, with the pools sized and the GPU idle, instead
        of inside the first prefill: on a full card under WSL2 the allocator's segment growth
        under load failed intermittently with ``CUDA driver error: device not ready``."""
        from freetoken.kernel.triton.fp8_pertensor_linear import _scratch_gemm_preferred
        from freetoken.moe.fused_nvfp4 import _scratch_moe_preferred

        mc = config.model_config
        taken = 0
        torch.cuda.synchronize(self.device)
        if _scratch_moe_preferred() and getattr(mc, "expert_quant", "none") == "nvfp4" and mc.moe_enabled:
            from freetoken.moe.fused_nvfp4 import preallocate_scratch

            taken += preallocate_scratch(mc.hidden_size, mc.moe_intermediate_size, self.dtype, self.device)
        if _scratch_gemm_preferred():
            fp8 = [t.numel() for t in self.model.state_dict().values() if t.dtype == torch.float8_e4m3fn]
            if fp8:
                from freetoken.kernel.triton.fp8_pertensor_linear import preallocate_scratch as prealloc_fp8

                taken += prealloc_fp8(max(fp8), self.dtype, self.device)
        if taken:
            torch.cuda.synchronize(self.device)
            logger.info(
                f"pre-Ampere prefill scratches allocated: {mem_GB(taken)} "
                f"(free {mem_GB(torch.cuda.mem_get_info(self.device)[0])})"
            )

    def _premap_vram(self) -> None:
        """Opt-in (``FREETOKEN_PREMAP_VRAM=1``): once every pool and graph exists, take all but
        ``FREETOKEN_VRAM_HEADROOM_MB`` (default 96) of the remaining free VRAM into the caching
        allocator and release it there, so serving-time allocations are served from cached
        segments and never grow or shrink them through the driver. On WSL2 with a full card
        (RTX 2060 6 GB) segment growth under load intermittently failed with ``CUDA driver
        error: device not ready``; pre-mapping removes those driver calls from the hot path."""
        if not self._premap_enabled():
            return
        headroom = int(os.environ.get("FREETOKEN_VRAM_HEADROOM_MB", "96") or 0) * 2**20
        torch.cuda.synchronize(self.device)
        free = torch.cuda.mem_get_info(self.device)[0]
        size = free - headroom
        if size <= 0:
            logger.info(f"FREETOKEN_PREMAP_VRAM: nothing to pre-map ({mem_GB(free)} free)")
            return
        try:
            block = torch.empty(size, dtype=torch.uint8, device=self.device)
            del block  # stays cached in the allocator
        except RuntimeError as exc:  # noqa: BLE001
            logger.warning(f"FREETOKEN_PREMAP_VRAM: could not pre-map {mem_GB(size)}: {exc!r}")
            return
        logger.info(
            f"FREETOKEN_PREMAP_VRAM: pre-mapped {mem_GB(size)} into the allocator cache "
            f"({mem_GB(headroom)} of headroom left to the driver)"
        )

    def _build_draft_head(self, config) -> None:
        """--spec-draft-head-quant: pack a Q4_0 / Q8_0 copy of this rank's lm_head for the drafts."""
        kind = str(getattr(config, "spec_draft_head_quant", "none") or "none")
        if kind == "none" or self.spec_k <= 0:
            return
        lm = getattr(self.model, "lm_head", None)
        if lm is None or getattr(lm, "tied_embedding", None) is not None or getattr(lm, "quant_method", None) is None:
            logger.info("--spec-draft-head-quant: this rank has no untied lm_head; the drafts use the model's head")
            return
        from .draft_head import UnsupportedHead, pack_draft_head

        free_before = torch.cuda.mem_get_info(self.device)[0]
        try:
            packed = pack_draft_head(lm, kind)
        except UnsupportedHead as exc:
            logger.warning(f"--spec-draft-head-quant {kind}: cannot repack {exc}; the drafts use the model's head")
            return
        torch.cuda.synchronize(self.device)
        self._draft_head = (packed, kind, int(lm.out_features))
        logger.info(
            f"--spec-draft-head-quant {kind}: the drafts score through a {mem_GB(packed.numel())} copy of the "
            f"lm_head ({lm.out_features} x {lm.in_features}; free {mem_GB(torch.cuda.mem_get_info(self.device)[0])}, "
            f"was {mem_GB(free_before)})"
        )

    def draft_logits(self, h: torch.Tensor) -> torch.Tensor:
        """The draft-side head: the packed copy when --spec-draft-head-quant built one, else the model's."""
        if self._draft_head is not None and h.shape[0] <= 8:
            from .draft_head import draft_logits

            packed, kind, vocab = self._draft_head
            return draft_logits(packed, kind, h, vocab)
        return self.model.lm_head.logits(h)

    def _capture_spec_graph(self) -> None:
        """Capture the K+1-row verify window as a CUDA graph (see engine/spec_graph), then the
        draft head's window pass and chain step. Needs the decode graphs enabled (same
        static-buffer machinery) and an attention backend that stages the window;
        FT_SPEC_NO_GRAPH=1 keeps the eager path for A/B runs, FT_SPEC_NO_MTP_GRAPH=1 keeps the
        head eager. A capture failure logs and falls back to the eager path."""
        from .spec_graph import SpecVerifyGraph

        self._spec_graph = None
        self._spec_graphs = {}
        if os.environ.get("FT_SPEC_NO_GRAPH") == "1":
            logger.info("--spec-mtp: FT_SPEC_NO_GRAPH=1, the verify window stays eager")
            return
        if self.graph_runner.max_graph_bs == 0 or not hasattr(self.attn_backend, "stage_spec"):
            logger.info(
                "--spec-mtp: no CUDA graph for the verify window (decode graphs disabled, or the "
                f"attention backend {type(self.attn_backend).__name__} does not stage it); eager"
            )
            return
        rows = self.spec_k + 1
        try:
            self.attn_backend.init_spec_capture(rows)
            sg = SpecVerifyGraph(self, rows)
            sg.capture()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"--spec-mtp: verify-window graph capture failed, staying eager: {exc!r}\n"
                + _traceback_tail(exc)
            )
            if self.moe_offload_cache is not None:
                self.moe_offload_cache.reset()
            return
        self._spec_graph = sg
        if self.model.mtp is not None and os.environ.get("FT_SPEC_NO_MTP_GRAPH") != "1":
            try:
                sg.capture_mtp()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    f"--spec-mtp: draft-head graph capture failed, the head stays eager: {exc!r}\n"
                    + _traceback_tail(exc)
                )
                sg.g_window = sg.g_chain = None
                if self.moe_offload_cache is not None:
                    self.moe_offload_cache.reset()
        self._spec_graphs = {rows: sg}
        if self.spec_min_p > 0:
            # a draft list the head cut short gives a window of 2..K rows: one graph per width,
            # sharing the K+1 graph's pool and draft buffers (they never replay together)
            for r in range(rows - 1, 1, -1):
                try:
                    self.attn_backend.init_spec_capture(r)
                    g = SpecVerifyGraph(self, r, primary=sg)
                    g.capture()
                    if sg.mtp_ready:
                        g.capture_mtp()
                    self._spec_graphs[r] = g
                except Exception as exc:  # noqa: BLE001
                    logger.warning(f"--spec-mtp: the {r}-row window graph failed, that width stays eager: {exc!r}")
                    if self.moe_offload_cache is not None:
                        self.moe_offload_cache.reset()
        # The window graph keeps the K+1 per-token GDN states of every layer resident (~250 MB
        # for a 30-layer GDN stack at K=3). On a card that is left with almost no free VRAM after
        # that, the eager parts of every step (sampling, staging, the offload cache's fetches)
        # fight the allocator and the step gets slower than eager -- measured on an RTX 2060
        # 6 GB (145 ms eager vs 185 ms graph with 0.1 GiB free). Keep the graphs only with
        # headroom; FT_SPEC_GRAPH_MIN_FREE_MB overrides the floor (0 = always keep).
        min_free_mb = int(os.environ.get("FT_SPEC_GRAPH_MIN_FREE_MB", "256") or 0)
        torch.cuda.synchronize(self.device)
        free_mb = torch.cuda.mem_get_info(self.device)[0] // 2**20
        if free_mb < min_free_mb:
            logger.warning(
                f"--spec-mtp: only {free_mb} MB of VRAM free after the verify-window graphs "
                f"(floor {min_free_mb} MB): dropping them, the window and the head run eagerly "
                "(FT_SPEC_GRAPH_MIN_FREE_MB=0 keeps them)"
            )
            self._spec_graph = None
            self._spec_graphs = {}
            del sg
            gc.collect()
            torch.cuda.empty_cache()

    def _place_experts(self, config: EngineConfig):
        """Place split routed experts (``moe/split_experts.py``) and record this rank's interval on ``ParallelState``."""
        from freetoken.layers.quantization.moe.shard import Interval
        from freetoken.moe.split_experts import SplitExperts

        state = get_parallel()
        # the kernel the sharded layers will bind: a provisional whole-width shard selects among the kernels that serve one
        state.expert_shard = Interval(0, config.model_config.moe_intermediate_size)
        model = _meta_model(config, config.model_config.decode_target)
        split = SplitExperts.place(
            config, shared_offload_method(model), offload_layer_methods(model),
            device=self.device, cpu_group=self.tp_cpu_group,
        )
        state.expert_shard = split.shard
        return split

    def _init_communication(self, config: EngineConfig) -> torch.distributed.ProcessGroup:
        if config.is_pp:
            # Layer split: the ranks never all-reduce; the residual stream and the sampled
            # tokens go point-to-point over gloo (no NCCL / P2P needed, see distributed/pipeline).
            from freetoken.distributed import get_pp_info
            from freetoken.distributed.pipeline import PipelineComm

            # Every serving exchange between the ranks (the residual stream, the sampled tokens,
            # the scheduler's per-step message count) is a gloo send/recv on this group, and gloo
            # ends a recv at the group's timeout. A step on the first rank can legitimately run
            # past --distributed-timeout's 60 s, so the group carries _pp_group_timeout instead;
            # a dead peer still fails at once (gloo sees the closed connection), and a stuck one
            # is reported by the rank-wait watchdog.
            torch.distributed.init_process_group(
                backend="gloo",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=_pp_group_timeout(config)),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.group.WORLD
            assert tp_cpu_group is not None
            self.pp_comm = PipelineComm(
                get_pp_info(), tp_cpu_group, self.device,
                send_ahead=int(getattr(config, "pp_send_ahead", 1) or 1),
            )
            return tp_cpu_group
        if config.tp_info.size == 1 or (config.use_pynccl and torch.version.hip is None):
            torch.distributed.init_process_group(
                backend="gloo",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.group.WORLD
            assert tp_cpu_group is not None
            if config.tp_info.size > 1:
                max_bytes = (
                    config.max_forward_len * config.model_config.hidden_size * self.dtype.itemsize
                )
                get_parallel().tp.bind(
                    create_pynccl_impl(config.tp_info.rank, config.tp_info.size, tp_cpu_group, max_bytes)
                )
        else:
            # Create the communicator before sizing the KV cache and allocating expert banks.
            torch.distributed.init_process_group(
                backend="nccl",
                device_id=self.device,
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.new_group(backend="gloo")
            assert tp_cpu_group is not None
            get_parallel().tp.bind(TorchDistributedImpl(group=None))
        return tp_cpu_group

    def _load_weights(self, config: EngineConfig) -> None:
        if config.active_encoders and not config.use_dummy_weight and ftw_lacks_vision(config.model_path):
            raise ValueError(
                f"{config.model_path} holds no vision encoder tensors: it was converted by a build before this "
                "family served images. Reconvert it with `ft checkpoint`, add the encoder in place with "
                "scripts/ftw_hotfix.py (docs/ftw-hotfix.md), or start with --text-model-only"
            )
        resident = [layer for layer in iter_moe_layers(self.model) if not isinstance(layer, OffloadMoELayer)]
        if resident and not config.use_dummy_weight and is_ftw_checkpoint(config.model_path) and not ftw_tensor_names(config.model_path, "experts_bank"):
            raise ValueError(f"{config.model_path} keeps its routed experts as dense weights (an older `ft checkpoint --moe-backend fused`); reconvert it with `ft checkpoint`")
        host_keys = _host_embedding_keys(self.model, config)
        staged_keys = _online_quant_keys(self.model, config)
        if config.online_quant:
            logger.info_rank0(f"--online-quant {config.online_quant}: converting {len(staged_keys)} weights at load")
        staged_keys |= _streamed_encoder_keys(self.model, config)
        # safetensors 0.8.0 keeps page-locked host memory it took to read straight onto the GPU,
        # which is fatal where the pin budget is about 1 GiB (safetensors_compat has the numbers)
        from freetoken.models.safetensors_compat import host_staged_reads, reason, wanted

        stage = wanted(config.model_path)
        with _weight_load_context(), host_staged_reads(stage, why=reason(config.model_path) if stage else ""):
            self.model.load_state_dict(self._load_weight_state_dict(config, host_keys, staged_keys))
        if config.speculative_algorithm is not None:
            _spec_runner().prepare_target(config, self.model)
        finalize_quant(self.model)
        if resident:
            self._load_resident_experts(config, resident)

    def _load_weight_state_dict(
        self, config: EngineConfig, host_keys: frozenset[str], staged_keys: frozenset[str]
    ) -> Dict[str, torch.Tensor]:
        model_state = self.model.state_dict()
        host_prefixes = tuple(getattr(self.model, "host_resident_prefixes", ()))
        if host_prefixes:
            logger.info(f"host-resident weights (pinned RAM, gathered by the GPU in place): {host_prefixes}")
        note = _host_embedding_ignored(config, host_prefixes)
        if note:
            logger.warning(note)
        if config.use_dummy_weight:
            return _make_dummy_weight_state_dict(
                model_state, device=self.device, host_prefixes=host_prefixes, host_keys=host_keys, staged_keys=staged_keys
            )
        # _materialize casts each loaded tensor to its model-param dtype (model_state), so
        # models declaring per-tensor dtypes (e.g. DSV4's mixed fp8/fp32/bf16) are preserved;
        # MoE models exclude routed experts (they load as expert banks, not dense weights).
        has_mtp = getattr(self.model, "mtp", None) is not None
        # Kai (FreeToken-Kai#6): --spec-mtp-gguf reads the head from its own GGUF instead of the checkpoint
        mtp_gguf = getattr(config, "spec_mtp_gguf", None) if has_mtp else None
        weights = load_weight(
            config.model_path,
            self.device,
            include_moe_experts=not getattr(config.model_config, "is_moe", False),
            include_mtp=has_mtp and not mtp_gguf,
            include_vision=config.builds_tower,
        )
        if mtp_gguf:
            weights = itertools.chain(weights, self._mtp_gguf_weights(config, mtp_gguf, model_state))
        remap = getattr(self.model, "remap_loaded_weight", None)
        if remap is not None:
            # model-declared renames/splits (e.g. the fp8 GDN's in_proj -> qkvz | ba) come
            # first so the pipeline filter and the quantizer see the model's own keys
            weights = _remap_weights(weights, remap, model_state)
        if has_mtp:
            weights = self._capture_mtp_experts(weights)
        weights = _drop_unknown_mtp(weights, model_state)
        if config.is_pp:
            # The reader yields the whole model; keep only the tensors this rank's layer
            # window declares (other ranks' layers, and the embedding / head it does not own).
            weights = _keep_local_weights(weights, model_state)
        if self._uses_shard_specs:
            # upstream #952: cut dense weights to this TP rank's part, by the layers' ShardSpecs
            weights = shard_weights(self.model, weights, get_parallel().tp)
        if config.dense_quant != "none":
            weights = _quantize_at_load(weights, model_state)
        state = _materialize_loaded_weight_state_dict(
            model_state, weights, device=self.device, host_prefixes=host_prefixes, host_keys=host_keys,
            staged_keys=staged_keys,
        )
        if has_mtp and self._mtp_gguf_target:
            self._load_mtp_gguf_experts(mtp_gguf)
        elif has_mtp:
            self._quantize_mtp_experts()
        # the pinned tables count against the host pin quota the bank residency planner sees
        self._host_resident_bytes = sum(
            t.numel() * t.element_size() for k, t in state.items() if host_prefixes and k.startswith(host_prefixes)
        )
        return state

    # ------------------------------------------------------------------ MTP expert bank layer
    def _mtp_gguf_weights(self, config: EngineConfig, path: str, model_state: Dict[str, torch.Tensor]):
        """--spec-mtp-gguf (Kai, FreeToken-Kai#6): the draft head's tensors from its own GGUF, named as the
        checkpoint's ``mtp.*``. A GGUF model keeps the file's expert rows as they are (``_load_mtp_gguf_experts``);
        any other model takes them as bf16 and quantizes them into its bank format, as a checkpoint's head."""
        mc = config.model_config
        if getattr(mc, "qwen4_args", None) is None:
            raise ValueError("--spec-mtp-gguf reads Qwen3.8-Flash-Next's MTP head; this model is another family")
        from freetoken.models.gguf.reader import gguf_tensor_index, is_gguf_path
        from freetoken.layers.quantization.ggml_types import is_quantized
        from freetoken.models.qwen4_exp.gguf import iter_gguf_mtp_weights

        self._mtp_gguf_target = is_gguf_path(config.model_path)
        embedding_from = None
        if self._mtp_gguf_target and "mtp.embed_tokens.weight" in model_state:
            # a rank without the embedding gives the head its own copy; the loader duplicates a bf16
            # table (remap_loaded_weight), a quantized one is dequantized here
            if is_quantized(gguf_tensor_index(config.model_path)["token_embd.weight"].ggml_type):
                embedding_from = config.model_path
        return iter_gguf_mtp_weights(
            path, self.device, num_layers=mc.num_layers, hidden=mc.hidden_size, hc_count=mc.qwen4_args.hc_count,
            experts=not self._mtp_gguf_target, embedding_from=embedding_from,
        )

    def _load_mtp_gguf_experts(self, path: str) -> None:
        """The MTP file's routed experts as one more GGUF bank layer, in its own ggml types and pinned, for
        ``_append_mtp_bank`` -- the head's MoE layer is built for those types (``draft_head_config``)."""
        from freetoken.models.gguf.experts import load_gguf_expert_banks
        from freetoken.models.qwen4_exp.gguf import mtp_gguf_block

        banks = load_gguf_expert_banks(path, 1, first_layer=mtp_gguf_block(path))
        host = {role: tensors[0] for role, tensors in banks.sources.items()}
        self._mtp_bank_host = host
        self._mtp_bank_tag = banks.layer_tags[0]
        self._mtp_bank_tails = {role: tails[0] for role, tails in (banks.row_tail_bytes or {}).items()}
        self._mtp_bank_bytes = sum(t.numel() * t.element_size() for t in host.values())
        logger.info(
            f"MTP draft head: {host['down'].shape[0]}-expert layer from {os.path.basename(path)}, "
            f"{self._mtp_bank_tag[1]} / {self._mtp_bank_tag[2]} ({self._mtp_bank_bytes / 2**20:.0f} MB pinned)"
        )

    def _capture_mtp_experts(self, weights):
        """Pull the head's stacked bf16 experts (``mtp.layers.0.mlp.experts.{gate_up,down}_proj``)
        out of the weight stream: they become a bank layer, not model buffers."""
        for key, weight in weights:
            m = _MTP_EXPERT_RE.match(key)
            if m is None:
                yield key, weight
                continue
            self._mtp_raw[m.group(1)] = weight.to("cpu")
            del weight

    def _quantize_mtp_experts(self) -> None:
        """Quantize the captured bf16 experts to the model's bank layout (native NVFP4, or
        ggml Q2_0 when --moe-expert-gguf serves Q2_0 banks), into pinned host tensors -- right
        after the dense weights, so the bf16 copy (1.6 GB for 256 x 512) is gone before the
        expert banks load. ``_append_mtp_bank`` hands the result to the cache."""
        from freetoken.moe.legacy_format import canonical_role

        raw = self._mtp_raw
        if set(raw) != {"gate_up_proj", "down_proj"}:
            raise ValueError(_mtp_experts_unreadable(self.config.model_path, sorted(raw)))
        gate_up, down = raw["gate_up_proj"], raw["down_proj"]
        if gate_up.shape[-1] != down.shape[-2]:  # [E, H, 2I] / [E, I, H] storage -> [E, 2I, H] / [E, H, I]
            gate_up, down = gate_up.transpose(1, 2).contiguous(), down.transpose(1, 2).contiguous()
        e, two_i, h = gate_up.shape
        bank_fmt = getattr(self.config.model_config, "moe_weight_format", None)
        if bank_fmt == "q2_0":
            # the same reference quantizer ggml uses (amax delta, codes -1/0/+1); the routed
            # experts come calibrated from the GGUF, the head's are rounded here
            from freetoken.models.gguf.dequant import quantize_q2_0

            i = two_i // 2
            host = {
                "gate_up": _pinned_empty((e, two_i, h // 64 * 18), torch.uint8),
                "down": _pinned_empty((e, h, i // 64 * 18), torch.uint8),
            }
            chunk = 32
            for e0 in range(0, e, chunk):
                e1 = min(e, e0 + chunk)
                host["gate_up"][e0:e1].copy_(quantize_q2_0(gate_up[e0:e1].to(self.device)).cpu())
                host["down"][e0:e1].copy_(quantize_q2_0(down[e0:e1].to(self.device)).cpu())
            label = "Q2_0"
        else:
            from freetoken.kernel.triton.nvfp4_quant import nvfp4_expert_bank_specs, quantize_nvfp4_experts

            host = {
                n: _pinned_empty(shape, dt)
                for n, (shape, dt) in nvfp4_expert_bank_specs(e, h, two_i // 2).items()
            }
            quantize_nvfp4_experts(gate_up, down, chunk=8, device=self.device, out=host)
            # the quantizer names its outputs the way the FTW files do; the cache keys its banks
            # by the expert kernel's canonical roles (gate_up_packed -> gate_up, down_packed -> down)
            host = {canonical_role(name): tensor for name, tensor in host.items()}
            label = "NVFP4"
        del gate_up, down
        self._mtp_raw = {}
        self._mtp_bank_host = host
        self._mtp_bank_bytes = sum(t.numel() * t.element_size() for t in host.values())
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        logger.info(
            f"MTP draft head: {e}-expert layer quantized to {label} "
            f"({self._mtp_bank_bytes / 2**20:.0f} MB pinned)"
        )

    def _append_mtp_bank(self, banks) -> int:
        """Append the head's quantized experts as the offload cache's last layer (the head's
        OffloadMoELayer indexes it by ``mtp_layer_id``). Returns the layers appended (0 or 1)."""
        host = self._mtp_bank_host
        if host is None:
            return 0
        from freetoken.moe.host_banks import HostResidency

        own_tag = getattr(self, "_mtp_bank_tag", None)  # --spec-mtp-gguf on a GGUF model: the MTP file's own ggml types
        if own_tag is None:
            assert banks.quant_format in ("nvfp4", "q2_0"), (
                f"the MTP expert bank is written in the native nvfp4 (or q2_0) layout; this run uses "
                f"{banks.quant_format!r} (use --moe-strategy hybrid/cpu, or --quant-backend moe.nvfp4=triton)"
            )
        else:
            assert banks.kind is QuantKind.GGUF and banks.layer_tags is not None, (
                f"the MTP file's ggml experts join GGUF banks only; this run's are {banks.quant_format!r}"
            )
        missing = sorted(set(banks.sources) - set(host))
        assert not missing, (
            f"the MTP expert bank has no {missing} to append; the model's banks carry "
            f"{sorted(banks.sources)} and the head's {sorted(host)}"
        )
        for name, per_layer in banks.sources.items():
            t = host[name]
            # a GGUF layer's rows are as wide as its own ggml type makes them
            same_rows = own_tag is not None or t.shape[1:] == per_layer[0].shape[1:]
            assert same_rows and t.dtype == per_layer[0].dtype, (
                name, t.shape, per_layer[0].shape, t.dtype, per_layer[0].dtype
            )
            per_layer.append(t)
        if banks.layer_residency is not None:
            banks.layer_residency.append(HostResidency.PINNED.value)
        if banks.layer_tags is not None:
            # quantized to the model's bank layout, the head's experts share its tag (and its slot pool);
            # the MTP file's ggml rows keep their own types, in a pool of that tag
            banks.layer_tags.append(banks.layer_tags[-1] if own_tag is None else own_tag)
        if own_tag is not None and banks.row_tail_bytes is not None:
            for role, tails in banks.row_tail_bytes.items():
                tails.append(self._mtp_bank_tails.get(role, 0))
        self._mtp_bank_host = None
        logger.info("MTP draft head: its expert layer appended to the offload cache")
        return 1

    def _load_resident_experts(self, config: EngineConfig, layers) -> None:
        with _weight_load_context():
            banks = load_expert_banks(
                config.model_path,
                config.model_config,
                method=layers[0].quant_method,
                device=self.device,
                dummy=config.use_dummy_weight,
                parallel={"serial": False, "parallel": True}.get(config.expert_load, None),
                resident=True,
                layer_methods=[layer.quant_method for layer in sorted(layers, key=lambda layer: layer.layer_id)],
            )
        attach_resident_banks(layers, banks)

    @torch.inference_mode()
    def _warmup_encoders(self) -> None:
        for item in self.mm_processor.dummy_items(self.dtype, self.device):
            if item.modality in self.config.served_modalities:
                self.model.encode(item)
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def _run_mm_encoder(self, batch: Batch) -> None:
        """Encode the chunk's cache-miss items and gather its embedding rows into batch.mm_embeds, right before the LM forward."""
        cache = self.encoder_cache
        jobs = batch.mm_encoder_jobs or ()
        # a job whose rows are not gathered this chunk would be encoded and freed unread
        planned = {row[1] for row in batch.mm_gather_plan}
        orphans = [item.hash for item in jobs if item.hash not in planned]
        assert not orphans, f"encoder jobs without gather rows: {orphans}"
        for item in jobs:
            if not cache.has(item.hash):
                if item.precomputed_embeddings is not None:
                    emb = item.precomputed_embeddings.to(self.device, non_blocking=True)
                elif not getattr(getattr(self, "config", None), "builds_tower", True):
                    raise RuntimeError(
                        "--mm-encoder-weights cpu: an image arrived without its embeddings (the "
                        "tokenizer worker encodes them; this engine builds no tower)"
                    )
                else:
                    emb = self.model.encode(item)
                cache.put(item.hash, emb)
            # cached now; free the ~MiB feature buffer
            item.feature = None
            item.precomputed_embeddings = None
        parts = []
        for uid, item_hash, lo, hi, _, _ in batch.mm_gather_plan:
            parts.append(cache.get_slice(item_hash, lo, hi, self.device))
            cache.consume(item_hash, uid, hi - lo)
        if parts:
            batch.mm_embeds = torch.cat([p.to(self.dtype) for p in parts], dim=0)

    def _resolve_auto_moe_cache_size(self, config: EngineConfig, banks, method=None, max_slots=None, slot_sources=None,
                                     min_slots=0) -> tuple[int, int, bool]:
        """Resolve --moe-cache-auto into (moe_cache_size, num_pages, prefill_overlap).

        Pure glue over the Phase-1 budget policy; isolated here so it is unit-testable
        without a GPU. Reused by the Phase-2 runtime rebuild.
        """
        from freetoken.engine.cache_budget import (
            describe_plan,
            expert_bytes_per_slot,
            net_cache_budget_bytes,
            resolve_moe_cache_auto,
        )

        cache_per_page, kv_fixed, page_tokens, min_reserve = self._pool_cls.kv_cost(config)
        state_pool = state_pool_bytes(config)  # sibling GDN state pool, engine-summed
        spec_fixed, draft_page = self._spec_budget(config)
        fixed_cache_size = kv_fixed + state_pool + spec_fixed
        cache_per_page += draft_page
        # Named, so a budget that does not fit says which of them it was spent on (the GDN pool
        # is sized by --max-running-req, not by anything the KV flags touch).
        fixed_parts = {"KV fixed": kv_fixed, "GDN state pool": state_pool}
        if spec_fixed:
            fixed_parts["speculative draft"] = spec_fixed
        num_experts = config.model_config.num_experts
        total_experts = config.model_config.num_moe_layers * num_experts
        per_expert = expert_bytes_per_slot(banks.sources if slot_sources is None else slot_sources)
        # An explicit --num-pages / --num-tokens is kept as the KV size (the caller does not
        # overwrite it with the plan's pages), so the experts may only fill what that leaves.
        # Reserving the smaller --kv-reserve-tokens instead let them take the difference, and
        # the KV pool then OOMed at boot (upstream #383).
        explicit_tokens = (getattr(config, "num_page_override", None) or 0) * page_tokens
        size, pages, overlap = resolve_moe_cache_auto(
            baseline_free=self._baseline_free,
            weights_bytes=self._weights_bytes,
            memory_ratio=config.memory_ratio,
            cache_per_page=cache_per_page,
            fixed_cache_size=fixed_cache_size,
            per_expert_bytes=per_expert,
            min_slots=min_slots,
            num_experts=num_experts,
            total_experts=total_experts,
            prefill_overlap=config.moe_prefill_overlap,
            kv_reserve_tokens=max(config.kv_reserve_tokens, min_reserve, explicit_tokens),
            page_size=page_tokens,
            max_slots=max_slots if max_slots is not None or method is None else method.slot_limit(),
            fixed_parts=fixed_parts,
            min_reserve_tokens=min_reserve,
        )
        logger.info_rank0(
            describe_plan(
                moe_cache_size=size,
                num_pages=pages,
                per_expert_bytes=per_expert,
                cache_per_page=cache_per_page,
                budget_bytes=net_cache_budget_bytes(
                    config.memory_ratio, self._baseline_free, self._weights_bytes, fixed_cache_size
                ),
                weights_bytes=self._weights_bytes,
                fixed_parts=fixed_parts,
                page_size=page_tokens,
            )
        )
        return size, pages, overlap

    def _init_offload_moe_cache(self, config: EngineConfig) -> OffloadMoeCache:
        from freetoken.moe.expert_banks import is_mixed

        method = shared_offload_method(self.model)
        num_moe_layers = config.model_config.num_moe_layers
        # experts of several formats: one method per MoE layer, one slot pool per format
        layer_methods = offload_layer_methods(self.model)
        if not is_mixed(layer_methods):
            layer_methods = None
        elif config.moe_cpu_layers:
            raise ValueError(
                "this model's experts come in several formats, which are served from per-format GPU slot pools; "
                "they do not combine with --moe-cpu-layers (use offload, hybrid or cpu)"
            )
        # Fast path: an FTW checkpoint loads its repacked banks directly.
        # Slow path: load_expert_banks auto-picks parallel vs serial baseline by
        # expert-tensor granularity. Both pin-after-fill.
        # --expert-load: serial/parallel force the read; auto (None) lets load_expert_banks
        # pick (parallel for scattered experts, with a low-RAM fallback to serial).
        bank_tier = self._build_bank_tier(config, method)
        self.bank_tier = bank_tier  # --moe-bank-rewarm reads the mapped banks through this
        # every layer of this rank already in the bank file (or reordered into place): the
        # checkpoint's expert tensors are not opened at all
        banks_from_file = bank_tier is not None and not config.use_dummy_weight and bank_tier.prepare()
        expert_parallel = {"serial": False, "parallel": True}.get(config.expert_load, None)
        check_locked_fetch_config(config)
        if bank_tier is None and not config.use_dummy_weight:
            # Kai: banks held whole in host RAM that cannot fit are refused here, before a byte
            # of them is read, instead of the OS stopping the load part-way
            _check_host_ram(config, method=method, layer_methods=layer_methods)
        # --moe-cpu-layers auto without a manual pin budget: load unpinned, then pin layers until the driver refuses (settle_banks)
        # a model the CPU executor cannot serve takes the estimate path, which rejects it before the load when layers must lock
        probe = (
            _pin_probe_opted_in(config)
            and pin_probe_enabled(config, mixed_formats=layer_methods is not None)
            and _cpu_moe_executor_viable(config.model_config)
        )
        if probe:
            from freetoken.moe.host_banks import HostResidency

            requested_residency = [HostResidency.DEFERRED.value] * num_moe_layers
            cpu_layer_ids, decode_target, split_residency = frozenset(), None, False
        else:
            reserved = self._host_tables_bytes + staging_reserve(config, lambda: self._pinned_bank_bytes(config, method, layer_methods))
            cpu_layer_ids = _resolve_cpu_layers(config, num_moe_layers, reserved=reserved, method=method)
            if not config.moe_bank_ram:
                # --moe-bank-ram answers the pin budget its own way: the banks are a file mapping
                # and only the resident prefix is locked, so banks over the budget are the plan
                _check_pin_budget(
                    config, reserved=reserved, bank_bytes=lambda: self._pinned_bank_bytes(config, method, layer_methods),
                    hint=self.split_experts.pin_hint() if self.split_experts else None,
                )
            decode_target, split_residency = self._residency_split(
                config, cpu_layer_ids, method, capped=_pin_budget_bytes(reserved) is not None, layer_methods=layer_methods
            )
            requested_residency = None
            if split_residency:
                from freetoken.moe.host_banks import HostResidency

                requested_residency = [
                    HostResidency.LOCKED.value if i in cpu_layer_ids
                    else HostResidency.PINNED.value
                    for i in range(config.model_config.num_moe_layers)
                ]
        # read before the expert load, so a bad profile fails in seconds
        expert_counts = resolve_profile(
            config.moe_cache_split, config.model_path,
            config.model_config.num_moe_layers, config.model_config.num_experts,
        )
        if self.split_experts and (layer_methods is not None or requested_residency is not None):
            raise ValueError("routed experts split across GPUs are served from pinned banks of one format; no mixed formats or OS-locked layers")
        try:
            if banks_from_file:
                from freetoken.moe.expert_banks import ExpertBanks
                from freetoken.moe.legacy_format import legacy_format_for

                if method.kind is QuantKind.GGUF:
                    # Kai: one ggml type per layer -- the slot pools key on the tags, MMQ on the tails.
                    # This rank's layers, by global block number (the same offset as the loader, PR #11)
                    from freetoken.models.gguf.experts import gguf_bank_geometry
                    from freetoken.moe.expert_banks import _gguf_first_layer

                    geometry = gguf_bank_geometry(
                        config.model_path, num_moe_layers, first_layer=_gguf_first_layer(config.model_config),
                    )
                    banks = ExpertBanks(
                        geometry.quant_format, {}, streamed=True, kind=method.kind, kernel=method.kernel.name,
                        layout=None, layer_tags=geometry.tags, row_tail_bytes=geometry.tails,
                    )
                else:
                    banks = ExpertBanks(
                        legacy_format_for(method.kind, method.kernel.name), {}, streamed=True,
                        kind=method.kind, kernel=method.kernel.name, layout=method.layout(),
                    )
            elif self.split_experts:
                with _weight_load_context():
                    banks = self.split_experts.load_banks(config, method, self.device)
            else:
                with _weight_load_context():
                    banks = load_expert_banks(
                        config.model_path,
                        config.model_config,
                        method=method,
                        device=self.device,
                        dtype=self.dtype,
                        dummy=config.use_dummy_weight,
                        parallel=expert_parallel,
                        decode_target=("cpu" if decode_target in ("cpu", "hybrid") else "gpu"),
                        layer_residency=requested_residency,
                        layer_sink=bank_tier.sink if bank_tier else None,
                        layer_methods=layer_methods,
                    )
        except PinFailed as exc:
            # this refusal measured the host's cap; record it so the next start's --moe-cpu-layers
            # auto plans against the truth instead of dying in the same place
            if exc.registered_bytes:
                from freetoken.moe.pin_probe import remember

                remember(exc.registered_bytes, how="refused mid-load")
            hint = (
                self.split_experts.pin_hint() if self.split_experts
                else _pin_hint(self._host_tables_bytes, cpu_layers_set=bool(config.moe_cpu_layers))
            )
            raise RuntimeError(f"{exc}; {hint}") from exc
        if bank_tier is not None:
            bank_tier.finish()
            banks.sources.update(bank_tier.sources)
            blocker = _mapped_overlap_blocker(bank_tier)
            if config.moe_prefill_overlap and blocker:
                # Decided here rather than in _build_bank_tier so it keys on what actually got
                # registered, and before --moe-cache-auto so the VRAM plan sees the right
                # answer. Per rank, and said by every rank: each registers its own layers.
                logger.info(f"--moe-bank-ram: disabling MoE prefill overlap ({blocker})")
                object.__setattr__(config, "moe_prefill_overlap", False)
        # Kai: a mapped bank (--moe-bank-ram) has no locked layers for the staged fetch to serve; its
        # non-resident rows take the CPU executor (_mapped_cpu_layers below)
        banks, probed, staging = settle_banks(config, banks, probe=probe, has_locked=split_residency and bank_tier is None)
        if probe:
            cpu_layer_ids = probed
            decode_target, split_residency = self._residency_split(config, cpu_layer_ids, method, capped=True)
        self._mtp_bank_layers = self._append_mtp_bank(banks)
        from freetoken.engine.cache_budget import expert_bytes_per_slot, layer_bank_bytes, layer_slot_bytes

        if expert_counts is not None and self._mtp_bank_layers:
            # Kai: the profile counts the model's MoE layers; the appended draft-head layer gets their mean
            expert_counts = torch.cat([expert_counts, expert_counts.mean(dim=0, keepdim=True)])
        # upstream #952: split experts (--tp > 1) keep this rank's slice of each slot
        source_runs, slot_sources = self.split_experts.slot_rows(config, method, banks) if self.split_experts else (None, banks.sources)
        self._moe_layer_slot_bytes = layer_slot_bytes(slot_sources)
        # hybrid: locked layers keep GPU slots of their own pools and fetch part of their misses through the pinned staging (moe/locked_fetch.py)
        locked_fetch = staging is not None
        # the --spec-mtp draft head's bank layer (Kai) follows the model's MoE layers
        layer_tags = locked_pool_tags(banks.layer_tags, cpu_layer_ids, num_moe_layers + self._mtp_bank_layers) if locked_fetch else banks.layer_tags
        self._moe_pool_groups = group_layers(config.moe_cache_scope, bank_layouts(slot_sources, layer_tags), self._moe_layer_slot_bytes)
        if locked_fetch:
            # a locked refill costs a staged copy: place the locked pools after the pinned ones, which hold the prefill staging when they are big enough
            self._moe_pool_groups.sort(key=lambda layers: layers[0] in cpu_layer_ids)
        # --moe-strategy cpu decodes no layer from the slots, which only back the prefill staging (sized below)
        staging_only = config.moe_strategy == "cpu" and config.moe_cache_scope == "unified"
        if len(self._moe_pool_groups) > 1 and cpu_layer_ids and not locked_fetch and not staging_only:
            raise ValueError(
                "several MoE slot pools (--moe-cache-scope per-layer, or experts in several quant formats) need every MoE "
                "layer to decode from the GPU slot cache; they combine with --moe-cpu-layers only for locked layers under "
                "--moe-strategy hybrid unless --moe-locked-fetch is 0"
            )
        self._moe_expert_counts = expert_counts if len(self._moe_pool_groups) > 1 else None
        if len(self._moe_pool_groups) == 1 and config.moe_cache_split != "equal":
            logger.warning_rank0(
                f"--moe-cache-split {config.moe_cache_split} is ignored: all MoE layers share one slot pool "
                f"(--moe-cache-scope per-layer gives each layer its own)"
            )
        self._moe_slot_limit = _slot_limit(layer_methods) if layer_methods is not None else (method.slot_limit() if method is not None else None)
        # with GPU decode, a pool below num_experts slots bounds the batch; the startup split keeps room for one request's decode step
        pools = self._moe_pools(config.decode_rows_per_req if decode_target == "gpu" else 1)
        size_cap = sum(p.max_num_slots for p in pools)
        if config.moe_cache_auto:
            # experts of several formats: the cache must still stage one whole layer of each through the shared bank bytes
            floor = stage_floor(layer_bank_bytes(slot_sources), pools, config.model_config.num_experts, self._moe_expert_counts)
            size, pages, overlap = self._resolve_auto_moe_cache_size(
                config, banks, method, max_slots=size_cap, slot_sources=slot_sources, min_slots=floor
            )
            if config.moe_prefill_overlap and not overlap:
                n = config.model_config.num_experts
                logger.warning_rank0(
                    f"--moe-cache-auto: MoE prefill overlap off, its {2 * n}-slot floor does not "
                    f"fit next to the KV reserve; the cache keeps {size} slots (floor {n}) and "
                    "prefill copies each layer's experts in turn"
                )
            object.__setattr__(config, "moe_cache_size", size)
            object.__setattr__(config, "moe_prefill_overlap", overlap)
            if config.num_page_override is None:
                # Honor the plan's KV half too: MoE slots and KV pages were solved
                # against ONE budget (ratio x baseline - weights), so both must come
                # from it. Re-solving pages later from a fresh free-memory reading
                # double-counts everything allocated since the weights measurement
                # (this expert cache, the CPU-executor GPU buffers, allocator
                # slack) and goes negative whenever the expert fill is exact --
                # a greedy fill leaves no headroom for the measurement delta.
                object.__setattr__(config, "num_page_override", pages)
            logger.info_rank0(
                f"--moe-cache-auto resolved moe_cache_size={size} "
                f"num_pages={pages} (prefill_overlap={overlap})"
            )
        elif config.moe_cache_mem is not None:
            per_slot = expert_bytes_per_slot(slot_sources)
            size = min(config.moe_cache_mem // per_slot, size_cap)
            # per_slot is a mean over layers, so with pools of different slot sizes the split can exceed the budget: shrink until it fits
            while size > 0 and self._moe_pool_bytes(split_slots(size, pools, self._moe_expert_counts)) > config.moe_cache_mem:
                size -= 1
            overlap = config.moe_prefill_overlap and size >= 2 * config.model_config.num_experts
            object.__setattr__(config, "moe_cache_size", size)
            object.__setattr__(config, "moe_prefill_overlap", overlap)
            logger.info_rank0(
                f"--moe-cache-mem {mem_GB(config.moe_cache_mem)} resolved moe_cache_size={size} "
                f"({per_slot / 2**20:.2f} MiB per slot, prefill_overlap={overlap})"
            )
        if staging_only and len(pools) > 1:
            # 2 * num_experts slots split over the pools leave a bank short of two layers of its widest format
            size = stage_floor(layer_bank_bytes(slot_sources), pools, config.model_config.num_experts, self._moe_expert_counts, buffers=2)
            object.__setattr__(config, "moe_cache_size", max(config.moe_cache_size, size))
            logger.info_rank0(f"MoE backend 'cpu': {len(pools)} slot pools, prefill double buffer of moe_cache_size={config.moe_cache_size}")
        _require_offload_cache_size(config.moe_cache_size, config.model_config.num_experts)
        pool_sizes = split_slots(config.moe_cache_size, pools, self._moe_expert_counts)
        if len(pools) > 1:
            logger.info_rank0(
                f"MoE slot pools: {config.moe_cache_scope}, {len(pools)} pools of {min(pool_sizes)}-{max(pool_sizes)} "
                f"slots ({config.moe_cache_split})"
            )
            if decode_target == "gpu":
                _clamp_decode_batch_to_pools(config, pool_sizes)
        layout = layer_layouts = max_slots = None
        if layer_methods is not None:
            _check_layer_formats(banks, layer_methods)
            layer_layouts = [m.layout() for m in layer_methods]
            max_slots = self._moe_slot_limit
        elif method is not None:
            if banks.layer_formats is not None:
                raise ValueError(
                    f"expert banks hold experts of several formats ({sorted(set(banks.layer_formats))}) but the model "
                    f"binds {method.kind} / {method.kernel.name} on every MoE layer; reconvert the checkpoint"
                )
            if banks.kind is not None and (banks.kind, banks.kernel) != (method.kind, method.kernel.name):
                raise ValueError(
                    f"expert banks were packed for {banks.kind} / {banks.kernel} but the model "
                    f"binds {method.kind} / {method.kernel.name}; reconvert or select that kernel"
                )
            # GGUF layers keep their own ggml types, so the cache reads each layer's layout off its banks
            layout = None if method.kind is QuantKind.GGUF else method.layout()
            max_slots = method.slot_limit()
        cache = OffloadMoeCache(
            # Models with leading dense layers (GLM-4) only have experts on the MoE
            # layers; num_moe_layers == num_layers when first_k_dense_replace == 0.
            # --spec-mtp appends the draft head's expert layer.
            num_layers=config.model_config.num_moe_layers + self._mtp_bank_layers,
            num_experts=config.model_config.num_experts,
            cache_size=config.moe_cache_size,
            device=self.device,
            cache_policy=config.moe_cache_policy,
            prefill_overlap=config.moe_prefill_overlap,
            prefill_hit_d2d=config.moe_prefill_hit_d2d,
            quant_format=banks.quant_format,
            decode_target=decode_target,
            hybrid_max_fetch=config.moe_hybrid_max_fetch,
            layout=layout,
            layer_layouts=layer_layouts,
            max_slots=max_slots,
            pool_of_layer=pool_of_layer(pools, config.model_config.num_moe_layers + self._mtp_bank_layers),
            pool_sizes=pool_sizes,
            layer_order=config.model_config.moe_layer_order or None,
        )
        # before set_bank_sources: the residency validation and the copy plan's skip of non-pinned layers key on the CPU-layer set
        cache.cpu_layer_ids = cpu_layer_ids
        # Only the mapping's own layers: --spec-mtp appends the draft head's expert layer after
        # them (_append_mtp_bank), in pinned memory of its own. Counted as a mapped layer the
        # registration never reached, it was labelled LOCKED, which the prefill overlap refuses
        # -- every Flash-Next boot with --spec-mtp and --moe-bank-ram died there, on the last rank.
        mapped_cpu = _mapped_cpu_layers(
            bank_tier, len(next(iter(banks.sources.values()))) - self._mtp_bank_layers
        )
        mapped_pinned = bank_tier is None or not mapped_cpu
        if bank_tier is not None and mapped_cpu:
            # Nothing the GPU can address: a mapped bank then has no device address it can
            # trust, so every layer has to decode on the CPU executor -- which is the state the
            # residency label below declares, and set_bank_sources checks the two agree.
            # This costs the VRAM expert cache, so it is the fallback, not the plan.
            cache.cpu_layer_ids = frozenset(cpu_layer_ids | mapped_cpu)
        if locked_fetch:
            cache.locked_hybrid = cpu_layer_ids
        cache.set_bank_sources(
            banks.sources,
            # a mapped bank is mlocked, not registered, which is exactly what LOCKED
            # means here: the CPU executor reads it directly and the GPU movement paths
            # must take their pageable branch
            layer_residency=(
                # length must match the bank sources, which --spec-mtp extends by one
                [
                    (
                        _HostResidency.LOCKED if i in mapped_cpu else _HostResidency.PINNED
                    ).value
                    for i in range(len(next(iter(banks.sources.values()))))
                ]
                if bank_tier is not None
                else banks.layer_residency
            ),
            layer_tags=layer_tags,
            row_tail_bytes=banks.row_tail_bytes,
            source_runs=source_runs,
        )
        cache.set_alphas(banks.gate_up_alpha, banks.down_alpha)
        # Must be set before CUDA graph capture so the (device-side) accumulation ops are
        # captured and re-run on every decode replay.
        if bank_tier is not None:
            bank_tier.attach(cache, self.device)
        # Counters, the per-expert routing histogram (the hot/cold placement table for a
        # disk-backed expert bank is exactly this, ordered) and the routing ring: all
        # device-side, so the captured decode graph records the real routing on every replay.
        cache.enable_stats(bool(config.moe_collect_stats))
        # the web console's per-token breakdown: event records captured into the decode graph,
        # read now and then (utils/decode_sample.py). Before graph capture, which records them.
        self._decode_sampler = None
        if config.moe_collect_stats and self.device.type == "cuda":
            from freetoken.utils import decode_sample

            interval = decode_sample.interval_from_env()
            if interval > 0:
                # never replaced once made: every captured graph holds record nodes for these
                # events, and replaying a graph whose events were freed crashes the process
                tl = decode_sample.TIMELINE
                if tl is None or len(tl.marks) < cache.num_layers:
                    tl = decode_sample.TIMELINE = decode_sample.DecodeTimeline(cache.num_layers)
                self._decode_sampler = decode_sample.DecodeSampler(tl, interval)
        self._moe_stats_out = config.moe_stats_out
        self._moe_stats_layer_range = getattr(config, "pp_layer_range", None)
        self._moe_stats_rank = (config.tp_info.rank, config.tp_info.size)
        layers = attach_offload_moe_cache(self.model, cache)
        assert len(layers) == config.model_config.num_moe_layers + self._mtp_bank_layers
        if cache.decode_target in ("cpu", "hybrid"):
            self._init_cpu_moe_executor(config, cache, layers)
        if getattr(config, "moe_bank_prefetch", False):
            self._enable_bank_prefetch(bank_tier)
        if decode_target == "hybrid":
            self._resolve_hybrid_fetch(config, cache)
        if locked_fetch:
            attach_locked_fetch(cache, config, staging, lambda: self._profile_layer_rows(cache))
        self.moe_offload_cache = cache
        return cache

    def _pinned_bank_bytes(self, config: EngineConfig, method, layer_methods=None) -> int | None:
        """Host bytes of the expert banks this process pins. Split experts pin the whole bank they fetch from, their NUMA
        node's under --moe-host-pool numa, which is wider than the GPU slice the layers' layout describes."""
        if self.split_experts:
            return self.split_experts.pinned_bank_bytes(config, method)
        return _bank_bytes(config, method, layer_methods)

    def _residency_split(self, config: EngineConfig, cpu_layer_ids, method, *, capped: bool, layer_methods=None):
        """(decode_target, split_residency) for a CPU-layer set; turns prefill overlap off when some layers stay unpinned."""
        # the kernels were picked for model_config.decode_target; --moe-cpu-layers auto may still find that every bank fits the pin budget
        decode_target = config.model_config.decode_target
        if decode_target == "cpu" and not cpu_layer_ids:
            decode_target = "gpu"
        # split residency: where pinning is quota-capped (_pin_budget_bytes), pin only the GPU layers' banks and mlock the CPU layers'
        # uncapped hosts keep every bank pinned (CPU decode reads them the same; overlap prefill stays on)
        # not applied to plain --moe-strategy cpu; all-locked under a cap = --moe-strategy offload --moe-cpu-layers 1.0
        split_residency = (
            bool(cpu_layer_ids)
            and config.moe_strategy in ("offload", "hybrid")
            and capped
        )
        if config.moe_strategy == "cpu" and not split_residency:
            # cpu mode pins every bank for the prefill double buffer; over the pin cap that dies in cudaHostRegister, so lock everything instead
            budget = _pin_budget_bytes(self._host_tables_bytes)
            bank_bytes = None
            if budget is not None:
                bank_bytes = self._pinned_bank_bytes(config, method, layer_methods)
            if bank_bytes and bank_bytes > budget:
                if layer_methods is not None:
                    raise ValueError(
                        f"--moe-strategy cpu: the expert banks ({bank_bytes / 2**30:.2f} GiB) exceed this host's pin budget, and "
                        "experts of several formats cannot be OS-locked instead"
                    )
                split_residency = True
                logger.info_rank0(
                    f"--moe-strategy cpu: banks {bank_bytes / 2**30:.2f} GiB exceed the "
                    f"pin budget; OS-locking all layers instead of pinning"
                )
        if split_residency and config.moe_prefill_overlap:
            # locked (unregistered) layers cannot feed the async pinned H2D double buffer; their prefill is a synchronous pageable copy via materialize
            logger.info_rank0(
                "--moe-cpu-layers split residency: disabling MoE prefill overlap "
                "(locked layers prefill via synchronous pageable copies)"
            )
            object.__setattr__(config, "moe_prefill_overlap", False)
        return decode_target, split_residency

    def _moe_pool_bytes(self, pool_sizes: list[int]) -> int:
        return sum(s * self._moe_layer_slot_bytes[g[0]] for g, s in zip(self._moe_pool_groups, pool_sizes))

    def _moe_pools(self, batch: int) -> list:
        """The slot pools, each with room for the routed experts of ``batch`` decode tokens."""
        model_config = self.config.model_config
        num_experts = model_config.num_experts
        min_num_slots = min(num_experts, model_config.num_experts_per_tok * batch)
        return make_pools(self._moe_pool_groups, num_experts, min_num_slots, self._moe_slot_limit)

    def _resolve_hybrid_fetch(self, config: EngineConfig, cache) -> None:
        """Resolve --moe-hybrid-max-fetch -1 (auto) into a bandwidth-matched fetch fraction.

        Perfect fetch/compute overlap wants fetched : cpu-computed misses = pcie_bw :
        (cpu_bw - pcie_bw), i.e. fetching a pcie_bw / cpu_bw fraction of each decode
        step's misses -- both sides then finish together instead of one idling. The
        achieved bandwidths come from the cached `ft bench bw` profile, from the row of each
        MoE layer's kind (format, options, expert shape, top_k, CPU worker threads); a layer
        without a row keeps the fixed cap of 1.
        """
        if config.moe_hybrid_max_fetch >= 0:
            return  # explicit fixed cap
        if self.split_experts and self.split_experts.shares_cpu_pools:
            # ranks sharing a node's CPU pool must split the routes the same way: rank 0 (which always runs a pool)
            # decides; a rank with its own pool covers its whole slice either way, so it resolves its own fraction
            if config.tp_info.rank == 0:
                self._resolve_hybrid_fetch_local(cache)
            decision = [(cache.hybrid_max_fetch, cache.hybrid_fetch_fraction)]
            torch.distributed.broadcast_object_list(decision, src=0, group=self.tp_cpu_group)
            cache.hybrid_max_fetch, cache.hybrid_fetch_fraction = decision[0]
            return
        self._resolve_hybrid_fetch_local(cache)

    def _resolve_hybrid_fetch_local(self, cache) -> None:
        from freetoken.moe.bench_profile import fetch_fraction

        cache.hybrid_max_fetch = 1
        layer_rows = self._profile_layer_rows(cache)
        if layer_rows is None:
            logger.warning_rank0("--moe-hybrid-max-fetch auto: the MoE layers bind no expert method to look up in the `ft bench bw` profile; using a fixed fetch cap of 1")
            return
        executor = self.cpu_moe_executor
        keys, labels, rows = layer_rows
        borrowed = self._profile_borrowed
        fractions = [fetch_fraction(rows.get(key)) for key in keys]
        cache.hybrid_fetch_fraction = [f or 0.0 for f in fractions]
        # locked layers fetch the fetch_plan share instead; their own log line lists it
        groups = collections.Counter((labels[l], fractions[l]) for l in range(len(keys)) if l not in cache.locked_hybrid)
        fetched = [f"{f:.1%} on {n} {label} layers" for (label, f), n in groups.items() if f is not None]
        if fetched:
            logger.info_rank0(
                "--moe-hybrid-max-fetch auto: each decode step fetches this share of a layer's expert misses over PCIe "
                f"(benched PCIe/CPU bandwidth ratio) and computes the rest on the CPU: {'; '.join(fetched)}"
            )
        if borrowed:
            stand_ins = sorted({str(t) for t in borrowed.values()})
            logger.info_rank0(
                f"--moe-hybrid-max-fetch auto: no `ft bench bw` row at {executor.num_threads} CPU threads for {len(borrowed)} of these "
                f"layers; the row benched at {', '.join(stand_ins)} threads stands in (`ft bench bw --model <checkpoint> "
                f"--cpu-threads {executor.num_threads}` measures this count)"
            )
        if missing := sorted({label for label, f in groups if f is None}):
            capped = sum(n for (_, f), n in groups.items() if f is None)
            logger.warning_rank0(
                f"--moe-hybrid-max-fetch auto: no `ft bench bw` row for {capped} MoE layers ({', '.join(missing)}) at "
                f"{executor.num_threads} CPU threads; using a fixed fetch cap of 1 there. `ft bench bw --model <checkpoint>` benches each layer kind"
            )
        benched_isas = {rows[key].get("cpu_moe_isa") for key, f in zip(keys, fractions) if f is not None} - {None}
        if other := sorted(benched_isas - set(executor.isa.split(","))):
            logger.warning_rank0(
                f"--moe-hybrid-max-fetch auto: some `ft bench bw` rows were benched on CPU kernels {other}, but this executor runs "
                f"{executor.isa}; using them anyway"
            )

    def _profile_layer_rows(self, cache=None):
        """(row key, label) of each bank layer's kind in the `ft bench bw` profile, and the profile's rows.

        Kai: the fork's GGUF expert banks (--moe-expert-gguf, Q2_0 / Q4_0) bind no expert method, so every layer is one kind,
        in the cache's format at the executor's shape (`ft bench bw --model <checkpoint> --formats q2_0`); the --spec-mtp
        draft head's bank layer follows the model's MoE layers and is quantized like the last. A row of the same kind
        benched with another worker count stands in for a missing one (the nearest count, listed in
        ``_profile_borrowed``): the bandwidths move a little with the threads, the fixed cap of 1 costs 3-5% (docs/kai.md).
        """
        from freetoken.moe.bench_profile import layer_kind_key, load_layer_kinds
        from freetoken.moe.cpu_executor import _format_label

        cache, executor = (cache if cache is not None else self.moe_offload_cache), self.cpu_moe_executor
        gpu_name, gpu_uuid = _profile_gpu(self.device.index)
        rows = dict(load_layer_kinds(gpu_name=gpu_name, gpu_uuid=gpu_uuid) or {})
        methods = offload_layer_methods(self.model)
        # (format, options, hidden, intermediate, top_k) of every bank layer the cache serves
        if methods is None:
            kinds = [(cache.quant_format, {}, executor.H, executor.I, executor.top_k)] * int(cache.num_layers)
        else:
            kinds = []
            for m in methods:
                fmt, opts = m.cpu_spec()
                c = m.cfg
                kinds.append((fmt, opts, c.hidden, c.local_intermediate, c.top_k))
            kinds += [kinds[-1]] * (int(cache.num_layers) - len(kinds))
        keys, labels, borrowed = [], [], {}
        for fmt, opts, hidden, inter, top_k in kinds:
            key = layer_kind_key(fmt, opts, hidden, inter, top_k, executor.num_threads)
            if key not in rows:
                row, threads = _nearest_thread_row(rows, key, executor.num_threads)
                if row is not None:
                    rows[key] = row
                    borrowed[key] = threads
            keys.append(key)
            labels.append(f"{_format_label(fmt, tuple(sorted(opts.items())))} {hidden}x{inter}")
        self._profile_borrowed = borrowed
        return keys, labels, rows

    def _init_cpu_moe_executor(self, config: EngineConfig, cache, layers) -> None:
        """Build the persistent CPU MoE executor (decode-time expert compute).

        Must run before CUDA graph capture: the worker pool has to be live for the
        eager warmup forward, and the pinned IO block must be stable for the captured
        nodes.
        """
        from freetoken.moe.cpu_executor import CpuMoeExecutor

        # Match GraphRunner's explicit-size precedence, including an empty list.
        if config.cuda_graph_bs is not None:
            graph_enabled = bool(config.cuda_graph_bs)
        else:
            graph_enabled = config.cuda_graph_max_bs is None or config.cuda_graph_max_bs > 0
        pool_cores = None
        if self.split_experts:
            pool_cores = self.split_experts.attach_cpu_pool(cache)
            if pool_cores is None:  # this rank's NUMA node's pool runs in another rank
                if graph_enabled:  # the pool owners' graph-safety vote is collective: join it
                    _disable_unsafe_cpu_moe_graphs(config, None, self.dtype, self.tp_cpu_group)
                return
        sample = layers[0]
        required = ("top_k", "activation", "apply_router_weight_on_input")
        if not all(hasattr(sample, attr) for attr in required):
            raise NotImplementedError(
                "CPU MoE backend is not yet supported for this model architecture "
                f"(MoE layer {type(sample).__name__} is missing {required})."
            )
        # Decode batches never exceed max_running_req, but CUDA-graph padding can
        # round a batch up to the largest captured size; cover both.
        # An MTP verify window ships spec_k + 1 rows through the CPU executor at once, and a
        # short prefill extend and the CPU share of a split prefill go through it in
        # CPU_PREFILL_PIECE-row pieces (Kai). Every one of them shares the executor's one
        # pinned IO block of max_tokens rows. Upstream's verify steps route decode_rows_per_req
        # rows per request.
        from freetoken.layers.moe import CPU_PREFILL_PIECE, cpu_prefill_max_tokens, prefill_split_enabled

        max_tokens = max(config.max_running_req, config.cuda_graph_max_bs or 0, *(config.cuda_graph_bs or []), 1)
        max_tokens = max(max_tokens * config.decode_rows_per_req, self.spec_k + 1)
        if cpu_prefill_max_tokens() > 0 or prefill_split_enabled():
            max_tokens = max(max_tokens, CPU_PREFILL_PIECE)
        by_id = sorted(layers, key=lambda layer: layer.layer_id)
        if all(layer.quant_method is not None for layer in by_id):
            layer_formats = [layer.quant_method.cpu_spec() for layer in by_id]
        else:
            # Kai: the Q2_0 / Q4_0 expert banks of --moe-expert-gguf carry no quant method; every
            # layer (the --spec-mtp draft head's included) runs in cache.quant_format
            layer_formats = None
        executor = CpuMoeExecutor(
            cache,
            top_k=sample.top_k,
            activation=sample.activation,
            apply_router_weight_on_input=sample.apply_router_weight_on_input,
            num_threads=config.moe_cpu_threads,
            max_tokens=max_tokens,
            device=self.device,
            activation_dtype=self.dtype,
            graph_enabled=graph_enabled,
            swiglu_alpha=float(sample.alpha),
            swiglu_limit=sample.limit,
            layer_formats=layer_formats,
            core_ids=list(pool_cores) if pool_cores is not None else None,
        )
        cache.set_cpu_executor(executor)
        self.cpu_moe_executor = executor
        from freetoken.layers.moe import describe_prefill_split

        line = describe_prefill_split(cache)
        if line:
            logger.info(line)
        if graph_enabled:
            _disable_unsafe_cpu_moe_graphs(config, executor, self.dtype, self.tp_cpu_group)

    def _sync_get_memory(self) -> Tuple[int, int]:
        """Get the min and max free memory across TP ranks."""
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        free_memory = get_free_memory(self.device)
        if self.config.is_pp:
            # each pipeline rank budgets its own GPU: the halves hold different weights, so a
            # cross-rank min/max (and the TP imbalance check) would be meaningless here
            return free_memory, free_memory
        free_mem_tensor = torch.tensor([free_memory, -free_memory], device="cpu", dtype=torch.int64)
        torch.distributed.all_reduce(
            free_mem_tensor, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
        )
        min_free_memory = int(free_mem_tensor[0].item())
        max_free_memory = -int(free_mem_tensor[1].item())
        if max_free_memory - min_free_memory > 2 * 1024 * 1024 * 1024:
            logger.error(
                f"Memory across TP ranks are imbalanced:"
                f" min {mem_GB(min_free_memory)}, max {mem_GB(max_free_memory)}"
            )
            raise RuntimeError("Memory across TP ranks are imbalanced")

        return min_free_memory, max_free_memory

    def _agree_pipeline_num_pages(self, config, num_pages: int) -> int:
        """Under --pp-size every rank takes the smallest KV page count any rank solved.

        Each rank solves its pool from its own GPU (the halves hold different weights and
        expert caches), but every rank also runs its own scheduler over the same request
        stream, and that scheduler's admission, prefix matching and eviction all read the
        pool size. With --moe-cache-auto the KV half of each rank's plan is its reserve plus
        whatever the greedy expert fill left over (up to one expert slot's bytes), so the
        pools differ by construction; once the prefix cache filled up, one rank could evict a
        prefix the other still matched, and the two would build different batches for the
        same step. Found by reading, not by a failure; the larger pools give up at most that
        remainder.
        """
        from freetoken.distributed.rendezvous import wait_for_ranks

        # the first collective after loading: the ranks load different halves and get here apart
        wait_for_ranks(self.tp_cpu_group, "agreeing on the KV page count")
        agreed = torch.tensor([num_pages], dtype=torch.int64)
        torch.distributed.all_reduce(
            agreed, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
        )
        agreed_pages = int(agreed.item())
        if agreed_pages != num_pages:
            logger.info(
                f"--pp-size: KV pool {num_pages} -> {agreed_pages} pages, the smallest any rank "
                "solved (the ranks' schedulers must see the same pool)"
            )
            object.__setattr__(config, "num_page_override", agreed_pages)
        return agreed_pages

    def _target_moe_and_expert_bytes(self, moe_cache_size: int | None, pool_sizes: list[int] | None) -> tuple[int, int]:
        cache = self.moe_offload_cache
        if cache is None:
            return moe_cache_size or 0, 0
        if moe_cache_size is None:
            target_moe = cache.cache_size
            nbytes = sum(c.numel() * c.element_size() for _, c in cache.banks)
        else:
            target_moe = moe_cache_size
            nbytes = self._moe_pool_bytes(pool_sizes)
        # pools of several bank layouts have different slot sizes; round up so target * bytes covers them
        return target_moe, -(-nbytes // target_moe)

    def _resize_kv_pool(self, config, num_pages: int, num_swa_pages: int | None) -> None:
        # IN-PLACE, identity-preserving: the CacheManager's swa_pool reference, ctx.kv_cache and
        # the model's per-access pool property all keep pointing at THIS pool, which frees its old
        # buffers before allocating the new ones. mark_for_rebind re-binds per-bind scratch on the
        # next forward (graph re-capture); the prefix tree + page bookkeeping reset is the
        # scheduler's generic cache_manager.rebuild.
        if self.kv_cache.needs_rebind_on_rebuild:
            self.model.mark_for_rebind()
        self.kv_cache.rebuild_from_config(config, num_pages, num_swa_pages=num_swa_pages)
        self.num_pages = num_pages

    def _refresh_seq_state(self, config) -> None:
        num_tokens = self.num_pages * config.page_size
        self.max_seq_len, aligned_max_seq_len = _seq_limits(config, num_tokens)
        if aligned_max_seq_len != self.page_table.shape[1]:
            # max_seq_len changed (e.g. KV grew past the startup token budget); the page table
            # columns must track it or new requests would index out of bounds. The scheduler
            # re-points its managers to engine.page_table on a num_pages rebuild.
            self.ctx.page_table = self.page_table = torch.zeros(
                (config.max_running_req + 1, aligned_max_seq_len),
                dtype=torch.int32,
                device=self.device,
            )
        self.page_table[self.dummy_req.table_idx].fill_(num_tokens)
        self.kv_cache.attach_page_table(self.page_table)

    @torch.inference_mode()
    def rebuild_runtime_cache(
        self,
        *,
        moe_cache_size: int | None = None,
        num_pages: int | None = None,
        num_mamba_slots: int | None = None,
        num_swa_pages: int | None = None,
    ) -> None:
        """Idle-only in-place resize of the MoE slot cache, KV page pool, GDN (mamba) state pool,
        and/or the window pool (num_swa_pages: an absolute pinned window), followed by CUDA-graph
        re-capture. Does NOT reload weights or host expert banks. The caller (scheduler) must
        guarantee no in-flight prefill/decode.
        """
        config = self.config
        if (moe_cache_size is None and num_pages is None and num_mamba_slots is None
                and num_swa_pages is None):
            return

        # 0a. Geometry prevalidation BEFORE any destructive free. An invalid target (moe
        #     slots on a model with no offload cache, moe below num_experts / above the
        #     marlin cap, non-positive pages, or too few GDN slots to run) must reject
        #     recoverably with the old cache intact -- NOT after teardown, which would
        #     leave the server unable to serve. These checks are model-agnostic.
        if moe_cache_size is not None:
            if self.moe_offload_cache is None:
                raise CacheRebuildRejected(
                    "moe_cache_size requested but this model has no MoE offload cache"
                )
            try:
                # a rebuild does not lower max_running_req again, so with GPU decode every pool must hold a full batch; hybrid caps its fetches instead
                batch = config.max_running_req * config.decode_rows_per_req if self.moe_offload_cache.decode_target == "gpu" else 1
                moe_pool_sizes = split_slots(moe_cache_size, self._moe_pools(batch), self._moe_expert_counts)
                self.moe_offload_cache.validate_rebuild(moe_cache_size, moe_pool_sizes)
            except ValueError as e:
                raise CacheRebuildRejected(str(e)) from e
        if num_pages is not None and num_pages <= 0:
            raise CacheRebuildRejected(f"num_pages must be positive, got {num_pages}")
        if num_mamba_slots is not None:
            if self.linear_state_pool is None:
                raise CacheRebuildRejected(
                    "num_mamba_slots requested but this model has no GDN state pool"
                )
            # num_mamba_slots is the USABLE slot count (what the user sets and the status bar
            # shows); the pool also reserves a padding sink (slot 0), so the physical pool is
            # num_mamba_slots + 1. _linear_pool_min_slots is the physical floor -> usable - 1.
            min_usable = _linear_pool_min_slots(config) - 1
            if num_mamba_slots < min_usable:
                raise CacheRebuildRejected(
                    f"num_mamba_slots {num_mamba_slots} is below the minimum {min_usable} "
                    f"(non-evictable working set for max_running_req={config.max_running_req}) "
                    f"needed to run; admission would deadlock"
                )
        if num_swa_pages is not None:
            # An absolute window pin for the radix-SWA window pool (Gemma) or the DSV4 window tier;
            # meaningless for dense/MHA models and the naive SWA path (concurrency x window).
            if not _supports_swa_ratio(config):
                raise CacheRebuildRejected(
                    "num_swa_pages requested but this model has no window pool "
                    "(needs DSV4 or a sliding-window model with --cache-type radix)"
                )
            if num_swa_pages <= 0:
                raise CacheRebuildRejected(
                    f"num_swa_pages must be positive, got {num_swa_pages}"
                )

        # 0b. Pool-family budget fit-check BEFORE any destructive free: an unfit geometry
        #     must reject (recoverable) so the old caches stay intact and serving continues,
        #     rather than freeing and then OOMing into permanent failure. The engine supplies
        #     the memory account; the pool answers whether its target geometry fits.
        target_moe, per_expert_bytes = self._target_moe_and_expert_bytes(
            moe_cache_size, moe_pool_sizes if moe_cache_size is not None else None
        )
        # Price the sibling GDN state pool at ITS target (physical slots = usable + padding
        # sink) and hand the bytes in -- the KV pool only budgets its own tiers.
        target_mamba = (
            num_mamba_slots + 1
            if num_mamba_slots is not None
            else (self.linear_state_pool.num_slots if self.linear_state_pool is not None else None)
        )
        spec_fixed, draft_page = self._spec_budget(config)
        self.kv_cache.validate_rebuild(
            config, num_pages=num_pages,
            num_swa_pages=num_swa_pages, target_moe=target_moe,
            per_expert_bytes=per_expert_bytes, baseline_free=self._baseline_free,
            weights_bytes=self._weights_bytes, current_num_pages=self.num_pages,
            extra_fixed_bytes=(state_pool_bytes(config, target_mamba) if target_mamba is not None else 0) + spec_fixed,
            extra_page_bytes=draft_page,
            extra_note=(
                f", mamba={target_mamba - 1} slots" if target_mamba is not None else ""
            ),
        )

        torch.cuda.synchronize(self.device)
        # Preserve the CUDA-graph batch-size set resolved at startup. The auto heuristic keys
        # off free memory, which is far smaller now that the caches are resident (post-cache
        # free << startup pre-load free), so re-deriving it here would silently drop large
        # batch sizes after the first rebuild. Reusing the already-resolved list keeps the
        # captured coverage identical (the fit-check above guarantees the graph headroom fits).
        prior_graph_bs = self.graph_runner.graph_bs_list
        # Point of no return for the scheduler's rollback logic: from here the live graphs and
        # pools start being freed. A failure BEFORE this flag flips leaves the engine serving
        # untouched (no rollback needed); after it, only a rebuild restores service.
        self.rebuild_teardown_started = True
        # 1. Tear down CUDA graphs + backend capture scratch (free-before-alloc).
        self.attn_backend.reset_capture()
        if self.linear_backend is not None:
            self.linear_backend.reset_capture()
        self.graph_runner.destroy_cuda_graphs()
        if self.spec is not None:
            # the draft KV is keyed by the target's slots, so it can stay only when the target KV pool does
            self.spec.detach(keep_kv=num_pages is None and num_swa_pages is None)
        # 2. Resize caches in place (each frees its old GPU tensors before allocating).
        # Pin the new window first (validated above) so any KV-pool rebuild below sizes the window
        # to it (_dsv4_pool_sizes / _swa_paged_num_tokens read config.swa_num_pages_override).
        # frozen EngineConfig — mutate in place like the moe_cache_size path; `config.x = y` raises
        # FrozenInstanceError, which here aborts the rebuild after the CUDA graphs are gone (→ 503).
        if num_swa_pages is not None:
            object.__setattr__(config, "swa_num_pages_override", num_swa_pages)
        if moe_cache_size is not None:
            assert self.moe_offload_cache is not None, "no MoE offload cache to resize"
            self.moe_offload_cache.rebuild(moe_cache_size, moe_pool_sizes)
        if num_pages is not None:
            # sets self.num_pages (rebuilds KV + window)
            self._resize_kv_pool(config, num_pages, num_swa_pages)
        elif num_swa_pages is not None:
            # Window-only change: no page-count change, but re-derive the window pool at the new
            # pin against the CURRENT page count. This re-allocs the same-size full pool and
            # the resized window, both inside the pool's own rebuild_from_config.
            self._resize_kv_pool(config, self.num_pages, num_swa_pages)
        if num_mamba_slots is not None:
            # Reallocate the GDN state pool (frees old tensors first). Must sit between graph
            # teardown and re-capture so the recaptured graphs bind the new state tensors.
            # +1 for the reserved padding sink: num_mamba_slots is the usable count.
            self.linear_state_pool.rebuild(num_mamba_slots + 1)
        # 3. Refresh max_seq_len (+ generic page table) for the new token budget.
        self._refresh_seq_state(config)
        aligned_max_seq_len = self.page_table.shape[1]
        # 4. Re-capture CUDA graphs against the new tensors (reset_capture above re-armed
        #    the backend; _sync_get_memory empties the cache so freed memory is reclaimed).
        gc.collect()
        free_min = self._sync_get_memory()[0]
        if self.spec is not None:
            self.spec.attach(self)
        # reuse the startup-resolved bs set (see above)
        self.graph_runner = self._make_graph_runner(prior_graph_bs, free_min, aligned_max_seq_len)
        if self.spec_k > 0:
            # the verify-window graph addressed the old pools / page table: capture it again
            # (the packed draft head, if any, is kept)
            self._capture_spec_graph()

    def _make_graph_runner(self, cuda_graph_bs, free_memory: int, max_seq_len: int) -> GraphRunner:
        """The target's graphs: the decode family, or with speculative decoding the verify family in its place."""
        config = self.config
        rows = config.decode_rows_per_req
        verify = {}
        if rows > 1:
            # every decode step is a verify; the verify scratch has max_running_req rows
            cuda_graph_bs = [
                bs for bs in _determine_cuda_graph_bs(cuda_graph_bs, config.cuda_graph_max_bs, free_memory)
                if bs <= config.max_running_req
            ]
            verify = dict(rows_per_req=rows, phase="verify", batch_hook=self._prepare_verify_batch)
        pp = self.pp_comm
        runner = GraphRunner(
            stream=self.stream,
            device=self.device,
            forward=self.model.forward,
            attn_backend=self.attn_backend,
            cuda_graph_bs=cuda_graph_bs,
            cuda_graph_max_bs=config.cuda_graph_max_bs,
            free_memory=free_memory,
            max_seq_len=max_seq_len,
            dummy_req=self.dummy_req,
            moe_offload_cache=self.moe_offload_cache,
            # a non-first pipeline rank's graphs read the residual stream from a static buffer
            pp_hidden=(pp.hidden_width, self.dtype) if pp is not None and not pp.is_first else None,
            mrope=config.model_config.model_is_mrope,
            # a non-last pipeline rank's output is the residual stream it hands on, in its own dtype
            out_dtype=None if pp is not None and not pp.is_last else torch.float32,
            linear_backend=self.linear_backend,
            **verify,
        )
        if self.spec is not None:
            self.spec.capture_graphs(runner.graph_bs_list, runner.graph_pool)
        return runner

    def _prepare_verify_batch(self, batch: Batch) -> None:
        batch.features = self.spec.feature_sink(batch)

    def commit_verify(self, reqs, counts, out: torch.Tensor) -> None:
        """Commit each verified request's first ``counts`` tokens (row i of ``out`` is reqs[i]) to the target's per-request state."""
        if self.linear_state_pool is not None and self.linear_state_pool.verify_scratch is not None:
            self.linear_state_pool.commit_verify([gdn_slot(r) for r in reqs], counts)
        for req, n, tokens in zip(reqs, counts, out):
            if req.output_token_counts is not None:
                req.output_token_counts.scatter_add_(0, tokens[:n], req.output_token_counts.new_ones(n))

    def _spec_budget(self, config) -> tuple[int, int]:
        """(fixed bytes, draft KV bytes per page) speculative decoding adds next to the KV pool."""
        if getattr(self, "spec", None) is None:
            return 0, 0
        fixed, per_token = self.spec.budget(config)
        return fixed, per_token * config.page_size

    def forward_logits(self, batch: Batch) -> torch.Tensor:
        """The batch's logits from its captured graph, or eagerly when none fits -- upstream's
        verify step (spec/runner.py) runs its forward through this; Kai's own forward (--spec-mtp,
        the decode timeline) is ``_forward_batch``. Under --pp-size a non-last rank returns the
        residual stream, which it has handed on along with the draft's features."""
        use_graph = self.graph_runner.can_use_cuda_graph(batch)
        pp, rows = self.pp_comm, batch.size * batch.rows_per_req
        with self.ctx.forward_batch(batch), self.model.forward_host_ctx(batch, use_graph):
            if pp is not None and not pp.is_first:
                hidden_in = self._recv_hidden(batch, rows)
                if use_graph:
                    # the captured graph reads its static buffer; the padding rows keep what they had
                    self.graph_runner.buffer.pp_in[:rows].copy_(hidden_in)
                self.ctx.pp_hidden_in = hidden_in
            try:
                logits = self.graph_runner.replay(batch) if use_graph else self.model.forward()
            finally:
                self.ctx.pp_hidden_in = None
        if pp is not None and not pp.is_last:
            pp.send_hidden(logits[:rows], self.spec.outgoing_features(batch))
        if self.cpu_moe_executor is not None:
            # One pinned read: surfaces a fired flag-handshake watchdog (dead coordinator
            # -> stale expert outputs) as a loud error instead of silent corruption.
            self.cpu_moe_executor.raise_if_unhealthy()
        return logits

    def _recv_hidden(self, batch: Batch, rows: int) -> torch.Tensor:
        """The previous pipeline rank's residual stream; the draft features that came with it go to the proposer."""
        shape = self.spec.incoming_features(batch) if getattr(self, "spec", None) is not None else None
        if shape is None:
            return self.pp_comm.recv_hidden(rows)
        hidden, features = self.pp_comm.recv_hidden(rows, shape)
        self.spec.take_features(batch, features)
        return hidden

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        prof = self._prefill_profiler() if batch.is_prefill and not batch.spec_verify else None
        if prof is None:
            return self._forward_batch(batch, args)
        prof.begin(int(batch.input_ids.numel()))
        try:
            out = self._forward_batch(batch, args)
        except BaseException:
            prof.abort()  # no sync and no line: the forward's own error is the one to see
            raise
        prof.end(self.device)
        return out

    def _prefill_profiler(self):
        """``--prefill-profile``: this rank's profiler, built on first use (the bank tier and
        the pipeline transport it reads are settled by then)."""
        if not getattr(self.config, "prefill_profile", False):
            return None
        prof = getattr(self, "_prefill_prof", None)
        if prof is None:
            from freetoken.utils.prefill_profile import PrefillProfile

            banks = getattr(getattr(self, "bank_tier", None), "banks", None)
            residency = banks.cold_residency if banks is not None and getattr(banks, "cold_spans", None) else None
            prof = self._prefill_prof = PrefillProfile(
                self.config.tp_info.rank, self.config.tp_info.size, residency=residency, log=logger.info
            )
        return prof

    def _forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        assert torch.cuda.current_stream() == self.stream
        deferred = self._maybe_defer_prefill(batch)
        if deferred is not None:
            return deferred
        if batch.is_prefill and not batch.spec_verify:
            batch.prefill_started = next(self.prefill_started_events)
            batch.prefill_started.record(self.stream)
        if batch.mm_gather_plan and self.encoder_cache is not None:
            self._run_mm_encoder(batch)
        # upstream's speculative decoding: its draft reads this prefill's features
        spec_prefill = self.spec is not None and batch.is_prefill
        if spec_prefill:
            batch.features = self.spec.feature_sink(batch)
        use_graph = self.graph_runner.can_use_cuda_graph(batch)
        pp = self.pp_comm
        spec = self.spec_k > 0
        mtp = getattr(self.model, "mtp", None) if spec else None
        if spec:
            batch.spec_all_rows = batch.spec_verify  # the verify window needs every row's logits
            self.ctx.spec_stash = []
            if use_graph and batch.size == 1 and mtp is not None:
                # the draft head reads the target's final hidden state, which a graph replay
                # leaves in a buffer the model no longer points at: the (rare) plain
                # single-request decode step runs eagerly on the drafting rank instead
                use_graph = False
        # rows of the residual stream crossing the pipeline: every token of a prefill chunk,
        # one per real request in decode (padding rows never leave the GPU)
        rows = batch.input_ids.numel() if batch.is_prefill else batch.size
        # the captured K+1-row verify window (engine/spec_graph); shorter windows stay eager
        sg = self._spec_graphs.get(rows) if (batch.spec_verify and self._spec_graphs) else self._spec_graph
        if sg is not None and not (batch.spec_verify and spec_graph_applicable(batch, rows, sg.rows)):
            sg = None
        # diagnostics: cross-check a one-row verify window against the plain decode path
        check = (
            _SPEC_CHECK_STEP_LEFT[0] > 0 and batch.spec_verify and rows == 1
            and not use_graph and sg is None
        )
        snap = self._spec_snapshot(batch.reqs[0]) if check else None
        if check:
            self.ctx.debug_layer_outs = []
        prof = None
        if (_SPEC_PROFILE and batch.spec_verify) or (_STEP_PROFILE and (batch.spec_verify or not batch.is_prefill)):
            prof = self._spec_profiler
            if prof is None:
                prof = self._spec_profiler = _SpecProfiler()
            prof.start()
        # --moe-collect-stats: now and then read the timeline this decode step records
        # (utils/decode_sample.py) -- after the forward, which it waits for
        decode_step = not batch.is_prefill or batch.spec_verify
        sampler = getattr(self, "_decode_sampler", None)
        sampling = sampler is not None and decode_step and sampler.due() and (
            sg.graph_timed is not None if sg is not None
            else self.graph_runner.has_timed(batch) if use_graph
            else True
        )
        if sg is not None:
            sg.stage(batch)
        with self.ctx.forward_batch(batch), self.model.forward_host_ctx(batch, use_graph or sg is not None):
            if pp is not None and not pp.is_first:
                hidden_in = self._recv_hidden(batch, rows)
                if prof is not None:
                    prof.mark("recv_hidden")
                if use_graph:
                    buf = self.graph_runner.buffer.pp_in
                    assert buf is not None
                    buf[:rows].copy_(hidden_in)
                    hidden_in = buf[: batch.padded_size]
                elif sg is not None:
                    sg.pp_in.copy_(hidden_in)
                    hidden_in = sg.pp_in
                self.ctx.pp_hidden_in = hidden_in
            try:
                if sg is not None:
                    logits = sg.replay(timed=sampling)
                elif use_graph:
                    logits = self.graph_runner.replay(batch, timed=sampling)
                else:
                    logits = run_forward(self.model.forward, timed=sampling)
            finally:
                self.ctx.pp_hidden_in = None
        if sampling:
            # After forward_host_ctx has exited, never inside it: its exit is what releases the
            # forward on Flash-Next's disk PLE (the deferred fill signals the flag the decode
            # graph waits on). Waiting for the forward before that deadlocked every sampled plain
            # decode step there -- --spec-mtp 0 and the one-card flash1 profile hung for good.
            sampler.collect(rows)
        if sg is not None:
            # the rollback reads the GDN stashes recorded at capture (rewritten by the replay)
            self.ctx.spec_stash = sg.stash_timed if sampling else sg.stash
        if prof is not None:
            prof.mark("target_forward")
        if self.cpu_moe_executor is not None:
            # One pinned read: surfaces a fired flag-handshake watchdog (dead coordinator
            # -> stale expert outputs) as a loud error instead of silent corruption.
            self.cpu_moe_executor.raise_if_unhealthy()
        if check:
            v_outs, self.ctx.debug_layer_outs = self.ctx.debug_layer_outs, None
            v_final = logits[:rows].detach().clone()

        if not batch.spec_verify:
            for req in batch.reqs:
                req.complete_one()

        copy_done_event = torch.cuda.Event(enable_timing=batch.is_prefill)
        if pp is not None and not pp.is_last:
            # not the head: hand the residual stream on, then take the tokens the last rank
            # sampled (the scheduler on every rank feeds them into the next step)
            pp.send_hidden(logits[:rows], self.spec.outgoing_features(batch) if spec_prefill else None)
            if prof is not None:
                prof.mark("send_hidden")
            spec_res = None
            if batch.pp_no_tokens:
                # a non-final prefill chunk: its sampled token has no reader (the successor is
                # the next prompt token), so do not wait for the last rank -- it is still on
                # the previous chunk, and this rank moves on to the next one meanwhile. The
                # scheduler ignores the tokens of a chunk-only batch.
                next_tokens_cpu = torch.zeros(batch.size, dtype=torch.int32)
            elif spec:
                spec_res = unpack_spec_message(pp.recv_tokens(spec_message_len(self.spec_k)), self.spec_k)
                if prof is not None:
                    prof.mark("wait_tokens")
                if batch.spec_verify:
                    self.model.spec_rollback(batch, len(spec_res.accepted), self.ctx)
                    if prof is not None:
                        prof.mark("rollback")
                next_tokens_cpu = torch.tensor(spec_res.accepted[:1], dtype=torch.int32)
            else:
                next_tokens_cpu = pp.recv_tokens(batch.size)
                if prof is not None:
                    prof.mark("wait_tokens")
            next_tokens_gpu = next_tokens_cpu.to(self.device)
            if prof is not None:
                prof.step()
            if check:
                _SPEC_CHECK_STEP_LEFT[0] -= 1
                self._spec_check_step(batch, snap, v_outs, v_final)
            copy_done_event.record(self.stream)
            return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event, spec_res)

        spec_res = None
        if batch.spec_verify:
            # the target's own sample at every window row decides how many drafts survive
            req = batch.reqs[0]
            window_logits = logits[:rows]
            penalty = args.penalties[0] if args.penalties else None
            if penalty is not None:
                window_logits = _penalize_window(window_logits, penalty, req.spec_drafts)
            sampled = self.sampler.sample(window_logits, _expand_sampling_args(args, rows)).to(torch.int32)
            accepted = accept_drafts(sampled.tolist(), req.spec_drafts)
            if penalty is not None:
                _count_window_tokens(penalty, accepted)
            if prof is not None:
                prof.mark("sample_accept")
            self.model.spec_rollback(batch, len(accepted), self.ctx)
            if prof is not None:
                prof.mark("rollback")
            drafts = self._mtp_draft(
                batch, rows, row=len(accepted) - 1, next_token=accepted[-1], prof=prof, sg=sg,
            )
            spec_res = SpecResult(accepted, drafts)
            if _SPEC_TRACE_LEFT[0] > 0:
                _SPEC_TRACE_LEFT[0] -= 1
                top = logits[:rows].float().topk(3, dim=-1)
                logger.info(
                    f"spec trace: window={batch.input_ids[:rows].tolist()} drafts={req.spec_drafts} "
                    f"sampled={sampled.tolist()} accepted={accepted} next_drafts={drafts} "
                    f"top3={top.indices.tolist()} top3_logits={[[round(x, 2) for x in r] for r in top.values.tolist()]}"
                )
            next_tokens_cpu = torch.tensor(accepted[:1], dtype=torch.int32)
            next_tokens_gpu = next_tokens_cpu.to(self.device)
        else:
            batch_logits = logits[: batch.size]
            next_tokens_gpu = self.sampler.sample(batch_logits, args).to(torch.int32)
            if pp is not None or spec:
                next_tokens_cpu = next_tokens_gpu.cpu()  # synchronous: read on the host below
            else:
                next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
            if prof is not None:
                prof.mark("sample")
            if spec:
                token = int(next_tokens_cpu[0])
                drafts = []
                if batch.size == 1 and mtp is not None:
                    tail = batch.spec_next_tail
                    # a non-final prefill chunk only extends the head's KV (no drafting)
                    drafts = self._mtp_draft(
                        batch, rows, row=rows - 1,
                        next_token=tail if tail is not None else token,
                        draft=tail is None,
                    )
                spec_res = SpecResult([token], drafts)
        if pp is not None and not batch.pp_no_tokens:
            # (the first rank did not wait for a chunk-only batch's tokens: nothing to send)
            pp.send_tokens(pack_spec_message(spec_res, self.spec_k) if spec else next_tokens_cpu)
        if prof is not None:
            if pp is not None and not batch.pp_no_tokens:
                prof.mark("send_tokens")
            prof.step()
        if check:
            _SPEC_CHECK_STEP_LEFT[0] -= 1
            self._spec_check_step(batch, snap, v_outs, v_final)
        copy_done_event.record(self.stream)
        if spec_prefill:
            # after the D2H is queued: the drain waits for the copy only, while the draft's work overlaps it
            self.spec.on_prefill(batch, next_tokens_gpu)
        return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event, spec_res)

    # ------------------------------------------------------------------ spec diagnostics
    def _spec_slot(self, req: Req) -> int:
        return req.linear_slot_idx if req.linear_slot_idx is not None else req.table_idx

    def _spec_snapshot(self, req: Req) -> dict:
        """Copy the per-request GDN slot state (recurrent + conv, plus any slot states) so the
        plain decode path can be replayed from the same point."""
        pool = self.linear_state_pool
        slot = self._spec_slot(req)
        snap: dict = {"slot": slot}
        if pool is not None:
            snap["rec"] = pool.recurrent_states[:, slot].clone()
            snap["conv"] = pool.conv_states[:, slot].clone()
            for name, t in pool.slot_states.items():
                snap["ss:" + name] = t[:, slot].clone()
        return snap

    def _spec_restore(self, snap: dict) -> None:
        pool = self.linear_state_pool
        if pool is None:
            return
        slot = snap["slot"]
        pool.recurrent_states[:, slot] = snap["rec"]
        pool.conv_states[:, slot] = snap["conv"]
        for name, t in pool.slot_states.items():
            t[:, slot] = snap["ss:" + name]

    def _spec_state_digest(self, req: Req, pos: int) -> dict:
        """Every piece of per-request state a one-token step at ``pos`` writes: GDN recurrent +
        conv per GDN layer, the PLE context, and per sparse layer the K/V row at ``pos``, the
        pending-ring row and the compressed-index rows (scratch, and the group row when the
        token closes a group). Clones, keyed by name."""
        d: dict = {}
        pool = self.linear_state_pool
        slot = req.linear_slot_idx if req.linear_slot_idx is not None else req.table_idx
        if pool is not None:
            for li in range(pool.recurrent_states.shape[0]):
                d[f"rec{li}"] = pool.recurrent_states[li, slot].clone()
                d[f"conv{li}"] = pool.conv_states[li, slot].clone()
            for name, t in pool.slot_states.items():
                d[f"ple:{name}"] = t[:, slot].clone()
        kv = self.kv_cache
        idx_slot = getattr(self.attn_backend, "_idx_slot", None)
        if idx_slot:
            loc = int(self.page_table[req.table_idx, pos].item())
            mtp = getattr(self.model, "mtp", None)
            mtp_id = getattr(mtp, "layer_id", None) if mtp is not None else None
            for lid, s in idx_slot.items():
                if lid == mtp_id:
                    continue
                try:
                    d[f"k{lid}"] = kv.k_cache(lid)[loc].clone()
                    d[f"v{lid}"] = kv.v_cache(lid)[loc].clone()
                    # Under --kv-cache-dtype the slabs above are codes; equal codes with
                    # unequal scales are unequal values, so the scales belong in the digest.
                    if kv.kv_quant is not None:
                        d[f"ks{lid}"] = kv.k_scales(lid)[loc].clone()
                        d[f"vs{lid}"] = kv.v_scales(lid)[loc].clone()
                except Exception:  # noqa: BLE001
                    pass
                cap = kv.ring_capacity
                d[f"ring{lid}"] = kv.pending_ring(s)[req.table_idx, pos % cap].clone()
                cmp = kv.cmp_k_cache(s)
                d[f"cmpS{lid}"] = cmp[kv.cmp_scratch_base + req.table_idx].clone()
                if loc % kv.index_ratio == kv.index_ratio - 1:
                    d[f"cmpG{lid}"] = cmp[loc // kv.index_ratio].clone()
        return d

    def _spec_check_step(self, batch: Batch, snap: dict, v_outs: list, v_final: torch.Tensor) -> None:
        """FT_SPEC_CHECK_STEP: after a one-row verify window, rewind the slot state and run the
        same token through the plain decode path (eager, phase 'decode'); log the per-layer
        divergence of the residual streams and of the final output. Both pipeline ranks run
        it in lockstep (the residual crosses the ranks like any forward)."""
        from types import SimpleNamespace

        from freetoken.attention.linear import build_fla_metadata

        req = batch.reqs[0]
        pos = int(batch.positions[0].item())
        token = int(batch.input_ids[0].item())
        state_v = self._spec_state_digest(req, pos)  # what the verify path left behind
        self._spec_restore(snap)
        proxy = SimpleNamespace(
            table_idx=req.table_idx, extend_len=1, device_len=pos + 1, cached_len=pos,
            linear_slot_idx=req.linear_slot_idx, uid=req.uid,
            mamba_restore_src=None, mamba_ping_pong=None, decode_batch_idx=0,
            input_ids=req.input_ids,
        )
        mini = Batch(reqs=[proxy], phase="decode")
        mini.padded_reqs = [proxy]
        mini.positions = torch.tensor([pos], dtype=torch.int32, device=self.device)
        mini.mrope_positions = self._decode_mrope_positions(pos + req.mrope_delta)
        mini.input_ids = torch.tensor([token], dtype=torch.int32, device=self.device)
        mini.out_loc = self.page_table[req.table_idx, pos : pos + 1]
        mini.active_table_idx = torch.tensor([req.table_idx], dtype=torch.int32, device=self.device)
        if self.linear_state_pool is not None:
            # the proxy's linear_slot_idx keys the metadata to the slot the snapshot came from
            mini.fla_metadata = build_fla_metadata(mini, self.device, self.linear_state_pool)
        self.attn_backend.prepare_metadata(mini)
        self.ctx.debug_layer_outs = []
        pp = self.pp_comm
        with self.ctx.forward_batch(mini), self.model.forward_host_ctx(mini, False):
            if pp is not None and not pp.is_first:
                self.ctx.pp_hidden_in = pp.recv_hidden(1)
            try:
                out = self.model.forward()
            finally:
                self.ctx.pp_hidden_in = None
        if pp is not None and not pp.is_last:
            pp.send_hidden(out[:1])
        d_outs, self.ctx.debug_layer_outs = self.ctx.debug_layer_outs, None
        state_d = self._spec_state_digest(req, pos)  # what the decode path leaves behind
        groups: dict[str, list[str]] = {}
        for name, dv in state_v.items():
            dd = state_d.get(name)
            if dd is None:
                continue
            a, b = dv.float().reshape(-1), dd.float().reshape(-1)
            grp = name.rstrip("0123456789")
            groups.setdefault(grp, []).append(
                f"{name[len(grp):]}={(a - b).abs().max().item():.0e}/{b.abs().max().item():.0e}"
            )
        logger.warning(
            f"spec state diff pos={pos} (verify+rollback vs decode, max|diff|/max|decode| per GDN layer): "
            + " | ".join(f"{g}: " + " ".join(v) for g, v in groups.items())
        )
        parts = []
        for (i, a), (_j, b) in zip(v_outs, d_outs):
            a, b = a.float().reshape(-1), b.float().reshape(-1)
            parts.append(f"L{i}:{(a - b).abs().max().item():.1e}/{b.abs().max().item():.1e}")
        a, b = v_final.float().reshape(-1), out[:1].float().reshape(-1)
        msg = f"final:{(a - b).abs().max().item():.1e}/{b.abs().max().item():.1e}"
        if pp is None or pp.is_last:
            msg += (
                f" top3 verify={a.topk(3).indices.tolist()} decode={b.topk(3).indices.tolist()}"
                f" argmax_equal={bool(a.argmax() == b.argmax())}"
            )
        logger.warning(f"spec step check pos={pos} tok={token} {msg} | " + " ".join(parts))

    # ------------------------------------------------------------------ MTP draft head
    def _mtp_draft(
        self, batch: Batch, rows: int, *, row: int, next_token: int, draft: bool = True, prof=None,
        sg=None,
    ) -> list:
        """Run the draft head over this forward's rows (fills its KV for them) and, when
        ``draft``, chain ``spec_k`` greedy draft tokens from ``row`` (the last accepted row) on.
        ``sg`` is the replayed verify-window graph, when the target ran as one: its final hidden
        state lives in the graph's static buffer, and its draft-head graphs take over the whole
        drafting when captured."""
        mtp = self.model.mtp
        if mtp is None:
            return []
        req = batch.reqs[0]
        delta = req.mrope_delta  # past an image prompt the rope position runs ahead of the logical one
        if sg is not None and draft and sg.mtp_ready and rows == sg.rows:
            # successor ids of the window rows: the drafts, then the target's sample; the
            # drafting row's successor is the sample (see the eager path below)
            next_ids = list(req.spec_drafts)[: rows - 1] + [next_token]
            next_ids[row] = next_token
            return sg.mtp_draft(
                req, row=row, next_ids=next_ids, pos_row=req.cached_len + row, rope_delta=delta, prof=prof,
            )
        # a replayed window leaves its hidden state in the graph's static buffer (the model
        # attribute still points at the last eager forward's tensor)
        hidden = (sg.hidden if sg is not None else self.model.last_hidden)[:rows]
        ids = batch.input_ids[:rows]
        tail = torch.tensor([next_token], dtype=ids.dtype, device=ids.device)
        next_ids = torch.cat([ids[1:], tail]) if rows > 1 else tail
        if row < rows - 1:
            # partial accept: the drafting row's successor is the target's own sample, not the
            # rejected draft that followed it in the window (rows past it are dead weight)
            next_ids = next_ids.clone()
            next_ids[row] = next_token
        with self.ctx.forward_batch(batch):
            h_all = mtp.forward(hidden, next_ids, batch)  # [rows, width]
        if not draft:
            return []
        h = h_all[row : row + 1]
        min_p = self.spec_min_p

        def score(hh):
            logits = self.draft_logits(mtp.to_head(hh))
            d = int(logits.argmax(dim=-1).item())
            p = float(torch.softmax(logits.float(), dim=-1).amax().item()) if min_p > 0 else 1.0
            return d, p

        d, p = score(h)
        drafts = [d]
        if prof is not None:
            prof.mark("mtp_window")
        if min_p > 0 and p < min_p:
            return drafts  # doubtful, but kept: a draftless step is an eager one-row decode (spec.cut_drafts)
        pos_row = int(batch.positions[row].item())
        for j in range(1, self.spec_k):
            p = pos_row + j
            if p + 1 > (req.spec_alloc_len or 0):
                break  # no reserved KV page for this draft position
            mini = self._mtp_step_batch(req, p, d, rope_delta=delta)
            with self.ctx.forward_batch(mini):
                h = mtp.forward(h, mini.input_ids, mini)
            d, p = score(h)
            if min_p > 0 and p < min_p:
                break
            drafts.append(d)
        if prof is not None:
            prof.mark("mtp_chain")
        return drafts

    def _decode_mrope_positions(self, rope_position: int) -> torch.Tensor | None:
        """``[3, 1]`` rope position of one text token on an mrope model (every axis at the same
        value, the logical position plus the request's delta); None on a 1-D rope model."""
        if not self.config.model_config.model_is_mrope:
            return None
        return torch.full((3, 1), rope_position, dtype=torch.int32, device=self.device)

    def _mtp_step_batch(self, req: Req, position: int, token: int, *, rope_delta: int = 0) -> Batch:
        """A one-token decode batch at ``position`` for a draft step: the same page-table row
        as the request (its KV pages past device_len are reserved by the scheduler)."""
        from types import SimpleNamespace

        proxy = SimpleNamespace(
            table_idx=req.table_idx, extend_len=1, device_len=position + 1, cached_len=position,
            linear_slot_idx=req.linear_slot_idx, uid=req.uid, mamba_restore_src=None,
        )
        mini = Batch(reqs=[proxy], phase="decode")
        mini.padded_reqs = [proxy]
        mini.positions = torch.tensor([position], dtype=torch.int32, device=self.device)
        mini.mrope_positions = self._decode_mrope_positions(position + rope_delta)
        mini.input_ids = torch.tensor([token], dtype=torch.int32, device=self.device)
        mini.out_loc = self.page_table[req.table_idx, position : position + 1]
        self.attn_backend.prepare_metadata(mini)
        return mini

    # Default share of the free VRAM one prefill chunk's transient may occupy
    # (--prefill-chunk-budget). The rest absorbs whatever else wants the card: on the machine
    # this was written for, a desktop, free VRAM moved by ~150 MB between runs depending on
    # what was on screen. A box that serves and nothing else can raise it.
    _PREFILL_TRANSIENT_BUDGET = 0.55
    _PREFILL_PROBE_TOKENS = 1024
    _PREFILL_CHUNK_FLOOR = 512

    def _fit_prefill_chunk(self, per_token: float, usable: int, ceiling: int, share: float) -> int:
        """The largest chunk whose transient fits ``share`` of ``usable``, at most ``ceiling``.

        Rounded down to a multiple of 256 so the number in the log is a size people recognize,
        and floored so a momentarily starved card still makes progress instead of chunking a
        prompt into single tokens.
        """
        fits = int((usable * share) // per_token)
        fits = max(self._PREFILL_CHUNK_FLOOR, (fits // 256) * 256)
        return min(ceiling, fits)

    @torch.inference_mode()
    def _autosize_prefill_chunk(self, config) -> None:
        """Measure the prefill transient per token, so a chunk can be solved from it.

        The chunk is the unit of transient allocation: the linear-attention kernels allocate
        buffers proportional to it on every chunk and free them again, so the peak the engine
        has to find room for scales with the chunk and not with the prompt. When that peak is
        the size of the free VRAM the run gets slow first and dies later -- measured on an
        RTX 2060, a 30k prompt took 1081 s at the default 8192 and 232 s at 4096, and at 8192
        it sometimes killed the server outright in the GDN prefill.

        Measure, do not search. Probing the *configured* size downwards would mean allocating
        the very transient that kills the process, at startup, on every boot. Instead this
        runs one small chunk, takes bytes-per-token from it (the buffers are linear in the
        chunk), and solves for the largest chunk that fits the budget.

        What is done with the measurement differs by topology. On one GPU nothing is written
        back: ``--max-prefill-length`` stays the ceiling for the run and ``prefill_chunk_now``
        narrows each prefill against the VRAM free at that moment, so a boot that happened to
        read a busy card does not cap the rest of the run. Under ``--pp-size`` there is no
        per-prefill re-solve to fall back on (the chunk sizes a cross-rank message and the
        ranks reach the re-solve on their own schedules), so there the boot value is written
        into the config and stands.

        Never raises: an explicit smaller ``--max-prefill-length`` is honored as-is, and
        ``--prefill-chunk-budget 0`` turns the whole thing off.
        """
        self._prefill_bytes_per_token = 0.0
        budget_share = float(
            getattr(config, "prefill_chunk_budget", self._PREFILL_TRANSIENT_BUDGET)
        )
        if not 0 < budget_share <= 1:
            return
        self._prefill_budget_share = budget_share
        configured = int(getattr(config, "max_extend_tokens", 0) or 0)
        if configured <= self._PREFILL_CHUNK_FLOOR:
            return
        probe = min(self._PREFILL_PROBE_TOKENS, configured, self.max_seq_len)
        if probe < 64:
            return

        failed = 0.0
        try:
            per_token, free_before = self._measure_prefill_transient(probe)
        except Exception as exc:  # noqa: BLE001 -- a probe that fails must not stop the boot
            note = (
                f"--prefill-chunk-budget: probe failed ({type(exc).__name__}: {exc}); "
                f"keeping --max-prefill-length {configured}"
            )
            # Most probe failures cost only the measurement. OutOfResources does not: the
            # probe runs a real prefill, so a kernel that cannot be launched here cannot be
            # launched by the first request either, and the run will die the moment someone
            # uses it. That was reported as "loads fine, no response ever comes", with this
            # line sitting in the log at INFO an hour earlier.
            if type(exc).__name__ == "OutOfResources":
                logger.warning_rank0(
                    f"{note}. This is not only the probe: the prefill it runs is a real "
                    "forward, so the first request will fail the same way. The engine is "
                    "starting anyway, but expect it to die on first use"
                )
            else:
                logger.info_rank0(note)
            per_token, free_before, failed = 0.0, 0, 1.0
        if getattr(config, "is_pp", False):  # duck-typed test configs omit it
            # Every rank must chunk a prefill the same way: the residual a rank hands on is
            # sized from the chunk, so one rank solving 3328 against another's 3072 kills the
            # run in gloo ("Received data size doesn't match expected size"). The ranks hold
            # different halves of the model and different runtime buffers, so their own
            # numbers differ by construction -- agree on the tightest: most transient per
            # token, least VRAM free, and no chunk at all if any rank's probe failed.
            from freetoken.distributed.rendezvous import wait_for_ranks

            wait_for_ranks(self.tp_cpu_group, "agreeing on the prefill chunk")
            agreed = torch.tensor([failed, per_token, -float(free_before)], dtype=torch.float64)
            torch.distributed.all_reduce(
                agreed, op=torch.distributed.ReduceOp.MAX, group=self.tp_cpu_group
            )
            failed, per_token, free_before = float(agreed[0]), float(agreed[1]), int(-agreed[2])
        if failed or per_token <= 0:
            return
        # Kept for prefill_chunk_now(): the same measurement, re-applied against whatever is
        # free when a prompt actually arrives.
        self._prefill_bytes_per_token = per_token

        chosen = self._fit_prefill_chunk(per_token, free_before, configured, budget_share)
        head = (
            f"--prefill-chunk-budget: {per_token / 1024:.1f} KiB/token of prefill transient and "
            f"{free_before / 2**30:.2f} GiB free at {budget_share:.0%}"
        )
        if not getattr(config, "is_pp", False):
            # One GPU: the configured value stays the ceiling, and every prefill is solved
            # against the free VRAM it actually starts with (prefill_chunk_now). Writing the
            # boot answer into the config would make a single busy moment at startup -- a
            # desktop drawing, another model still shutting down -- the cap for the whole run,
            # with no way back up short of a restart.
            if chosen >= configured:
                logger.info_rank0(f"{head} -> {configured} fits; re-solved before every prefill")
            else:
                logger.info_rank0(
                    f"{head} -> --max-prefill-length {configured} would need "
                    f"{configured * per_token / 2**30:.2f} GiB; a prefill starting now would use "
                    f"{chosen}. {configured} stays the ceiling and each prefill is solved against "
                    f"the VRAM free then"
                )
            return

        if chosen >= configured:
            logger.info_rank0(f"{head} -> {configured} fits, keeping it")
            return
        object.__setattr__(config, "max_extend_tokens", chosen)
        logger.info_rank0(
            f"{head} -> --max-prefill-length {configured} would need "
            f"{configured * per_token / 2**30:.2f} GiB; using {chosen} instead"
        )

    def _resettle_pipeline_prefill_chunk(self, config) -> None:
        """Under --pp-size, shrink the boot chunk to what is still free once the boot is done.

        ``_autosize_prefill_chunk`` has to run before the prefill warmup, and so before the
        --spec-mtp verify-window and draft-head graphs are captured; those keep their pools (and
        the window's per-token GDN states) resident, and the free VRAM the chunk was solved
        against shrinks by that much. One GPU re-solves before every prefill and sees it; the
        pipeline froze the boot value, so it never did. This is the one place left where every
        rank is at the same point: agree on the least usable VRAM, and only ever shrink.
        """
        per_token = getattr(self, "_prefill_bytes_per_token", 0.0)
        configured = int(getattr(config, "max_extend_tokens", 0) or 0)
        # Both are the values the ranks already agreed on, so every rank takes the same branch
        # and the collective below is entered by all of them or by none.
        if per_token <= 0 or configured <= self._PREFILL_CHUNK_FLOOR:
            return
        torch.cuda.synchronize(self.device)
        free = int(torch.cuda.mem_get_info(self.device)[0])
        reserved = int(torch.cuda.memory_reserved(self.device))
        allocated = int(torch.cuda.memory_allocated(self.device))
        # cached-but-unused blocks count, as in prefill_chunk_now: the transient is served from them
        usable = free + max(0, reserved - allocated)
        from freetoken.distributed.rendezvous import wait_for_ranks

        # the --spec-mtp graph captures before this take longer on the rank holding the draft head
        wait_for_ranks(self.tp_cpu_group, "re-checking the prefill chunk after the boot")
        agreed = torch.tensor([-float(usable)], dtype=torch.float64)
        torch.distributed.all_reduce(
            agreed, op=torch.distributed.ReduceOp.MAX, group=self.tp_cpu_group
        )
        usable = int(-agreed[0])
        share = getattr(self, "_prefill_budget_share", self._PREFILL_TRANSIENT_BUDGET)
        chosen = self._fit_prefill_chunk(per_token, usable, configured, share)
        if chosen >= configured:
            logger.info_rank0(
                f"--prefill-chunk-budget: {configured} still fits after the boot "
                f"({usable / 2**30:.2f} GiB usable on the tightest rank)"
            )
            return
        object.__setattr__(config, "max_extend_tokens", chosen)
        logger.info_rank0(
            f"--prefill-chunk-budget: {configured} -> {chosen} after the boot: the tightest rank "
            f"has {usable / 2**30:.2f} GiB usable once the graphs are captured"
        )

    def _measure_prefill_transient(self, length: int) -> tuple[float, int]:
        """Run one prefill of ``length`` tokens; return (bytes of transient per token, free VRAM).

        Uses the dummy request row the same way ``_warmup_prefill`` does, and restores it. The
        peak is torch's allocator high-water mark over the forward, minus what was already
        held, so it counts the buffers the chunk brings into being and nothing else.
        """
        dummy_row = self.page_table[self.dummy_req.table_idx]
        dummy_slot = int(dummy_row[0].item())
        torch.cuda.synchronize(self.device)
        free_before = int(torch.cuda.mem_get_info(self.device)[0])
        held = int(torch.cuda.memory_allocated(self.device))
        torch.cuda.reset_peak_memory_stats(self.device)
        cache = self.moe_offload_cache
        # the probe's MoE layers take the whole-layer path a real chunk takes, not the split /
        # CPU shortcuts of a short forward (layers/moe.py); FREETOKEN_PREFILL_PROBE_PATH=auto
        # keeps the old behaviour
        probe_whole = cache is not None and os.environ.get("FREETOKEN_PREFILL_PROBE_PATH", "whole") != "auto"
        if probe_whole:
            cache.probe_whole_layer = True
        try:
            dummy_row[:length] = torch.arange(length, dtype=torch.int32, device=self.device)
            warm_req = Req(
                input_ids=torch.zeros(length, dtype=torch.int32, device="cpu"),
                table_idx=self.dummy_req.table_idx,
                cached_len=0,
                output_len=1,
                uid=-1,
                sampling_params=None,  # type: ignore[arg-type]
                cache_handle=None,  # type: ignore[arg-type]
            )
            batch = Batch(reqs=[warm_req], phase="prefill")
            batch.padded_reqs = batch.reqs
            batch.input_ids = torch.zeros(length, dtype=torch.int32, device=self.device)
            batch.positions = torch.arange(length, dtype=torch.int32, device=self.device)
            if self.config.model_config.model_is_mrope:
                batch.mrope_positions = batch.positions.unsqueeze(0).expand(3, -1).contiguous()
            batch.out_loc = dummy_row[:length]
            self.attn_backend.prepare_metadata(batch)
            with self.ctx.forward_batch(batch):
                self.model.forward()
            torch.cuda.synchronize(self.device)
            peak = int(torch.cuda.max_memory_allocated(self.device))
        finally:
            dummy_row.fill_(dummy_slot)
            if probe_whole:
                cache.probe_whole_layer = False
            if self.moe_offload_cache is not None:
                self.moe_offload_cache.reset()
        transient = max(0, peak - held)
        return transient / length, free_before

    def prefill_chunk_now(self, ceiling: int) -> int:
        """The chunk to use for a prompt starting *now*, given what is free *now*.

        The startup sizer settles a chunk against the free VRAM at boot. On a machine that is
        also somebody's desktop that number goes stale within minutes -- free VRAM here moved
        by ~150 MB between runs depending on what was on screen -- and the direction that
        hurts is the one where a chunk sized in a quiet moment is issued into a busy one.

        Re-solving costs a driver query and an integer divide, and changes nothing that is
        allocated: the chunk is a scheduling bound, not a buffer. The caller pays it once per
        prefill batch, and a prefill batch runs for seconds.

        Counts the allocator's cached-but-unused blocks as available, because they are: the
        transient this is sizing will be served out of exactly those.
        """
        per_token = getattr(self, "_prefill_bytes_per_token", 0.0)
        if per_token <= 0 or ceiling <= self._PREFILL_CHUNK_FLOOR:
            return ceiling
        # (duck-typed test engines carry no config)
        if getattr(getattr(self, "config", None), "is_pp", False):
            # Under --pp-size the chunk is frozen at the value the ranks agreed on at boot
            # (see _autosize_prefill_chunk): it sizes a cross-rank message, and each rank
            # reaches this on its own schedule, so there is nowhere safe to re-agree.
            return ceiling
        free = int(torch.cuda.mem_get_info(self.device)[0])
        reserved = int(torch.cuda.memory_reserved(self.device))
        allocated = int(torch.cuda.memory_allocated(self.device))
        usable = free + max(0, reserved - allocated)
        share = getattr(self, "_prefill_budget_share", self._PREFILL_TRANSIENT_BUDGET)
        chosen = self._fit_prefill_chunk(per_token, usable, ceiling, share)
        # Log the first answer, then only real moves. This runs before every prefill batch; a
        # line per batch would bury the log, while the first line is the one that says what
        # this run is actually chunking at -- the boot line only says what it would have been.
        last = getattr(self, "_prefill_chunk_logged", None)
        if last is None or abs(chosen - last) >= 256:
            self._prefill_chunk_logged = chosen
            logger.info_rank0(
                f"prefill chunk {chosen} ({usable / 2**30:.2f} GiB usable)"
                if last is None
                else f"prefill chunk {last} -> {chosen} ({usable / 2**30:.2f} GiB usable)"
            )
        return chosen

    @torch.inference_mode()
    def _warmup_prefill(self) -> None:
        """Compile the Triton prefill path before the first real request.

        Decode CUDA graph capture warms the decode path, but the first prefill
        can still pay Triton/cublas setup costs. Use the dummy request row and
        restore it afterwards so padded decode graph replay keeps using the
        dedicated dummy KV slot.
        """
        if self.max_seq_len < 2:
            return

        warmup_lens = [min(80, self.max_seq_len)]
        if self.max_seq_len >= 128:
            warmup_lens.append(128)
        warmup_lens = sorted({length for length in warmup_lens if length >= 2})
        if not warmup_lens:
            return

        dummy_row = self.page_table[self.dummy_req.table_idx]
        dummy_slot = int(dummy_row[0].item())
        started = torch.cuda.Event(enable_timing=True)
        ended = torch.cuda.Event(enable_timing=True)
        started.record(self.stream)
        try:
            for length in warmup_lens:
                dummy_row[:length] = torch.arange(
                    length, dtype=torch.int32, device=self.device
                )
                warm_req = Req(
                    input_ids=torch.zeros(length, dtype=torch.int32, device="cpu"),
                    table_idx=self.dummy_req.table_idx,
                    cached_len=0,
                    output_len=1,
                    uid=-1,
                    sampling_params=None,  # type: ignore[arg-type]
                    cache_handle=None,  # type: ignore[arg-type]
                )
                batch = Batch(reqs=[warm_req], phase="prefill")
                batch.padded_reqs = batch.reqs
                batch.input_ids = torch.zeros(length, dtype=torch.int32, device=self.device)
                batch.positions = torch.arange(length, dtype=torch.int32, device=self.device)
                if self.config.model_config.model_is_mrope:
                    batch.mrope_positions = (
                        batch.positions.unsqueeze(0).expand(3, -1).contiguous()
                    )
                batch.out_loc = dummy_row[:length]
                self.attn_backend.prepare_metadata(batch)
                with self.ctx.forward_batch(batch):
                    self.model.forward()
        finally:
            dummy_row.fill_(dummy_slot)
            if self.moe_offload_cache is not None:
                self.moe_offload_cache.reset()
        ended.record(self.stream)
        torch.cuda.synchronize(self.device)
        logger.info_rank0(
            f"Prefill warmup complete for lengths {warmup_lens} "
            f"in {started.elapsed_time(ended) / 1000.0:.3f} s"
        )

    def _enable_bank_prefetch(self, bank_tier) -> None:
        """``--moe-bank-prefetch``: hand the CPU executor the mapped bank's file-backed blocks.

        It needs both halves: a mapped bank with a file-backed part (``--moe-bank-ram`` that
        actually split) and a CPU executor reading from it (cpu or hybrid decode). Anything
        else leaves nothing to advise, which is said once and is not an error.
        """
        banks = getattr(bank_tier, "banks", None)
        executor = self.cpu_moe_executor
        blocks = getattr(banks, "cold_blocks", None) or []
        kept = executor.enable_bank_prefetch(blocks) if executor is not None and blocks else 0
        if kept:
            logger.info(
                f"--moe-bank-prefetch: the CPU executor advises each task's cold rows before "
                f"reading them ({kept} of {len(blocks)} file-backed blocks)"
            )
            return
        why = (
            "it needs --moe-bank-ram with a file-backed part" if not blocks
            else "it needs cpu or hybrid decode" if executor is None
            else "the CPU executor does not read the mapped blocks directly, or this build "
            "cannot advise them (Linux only)"
        )
        logger.warning_rank0(f"--moe-bank-prefetch has nothing to do: {why}")

    def shutdown(self) -> None:
        if self.cpu_moe_executor is not None and getattr(self.config, "moe_bank_prefetch", False):
            s = self.cpu_moe_executor.bank_prefetch_stats()
            logger.info(
                f"--moe-bank-prefetch: {s['tasks']} tasks had cold rows ({s['rows']} rows), "
                f"{s['ranges_advised']} ranges advised ({s['bytes_advised'] / 2**30:.2f} GiB), "
                f"{s['ns'] / 1e9:.2f} s in the calls"
                + (f", last madvise errno {s['errno']}" if s["errno"] else "")
            )
        self._write_moe_stats()
        self.graph_runner.destroy_cuda_graphs()
        destroy_parallel_state()
        torch.distributed.destroy_process_group()

    def _build_bank_tier(self, config: EngineConfig, method=None):
        """``--moe-bank-ram``: this rank's mapped expert banks, or None when off or unnecessary.

        Built before the load, not after: whether the checkpoint's experts are read at all
        depends on what the bank file already holds, and when they are, the banks are written
        per layer as the checkpoint streams in, because holding the originals and a second copy
        at once needs more RAM than the host that wants this feature has (moe/mapped_bank.py).
        """
        from freetoken.distributed import try_get_pp_info
        from freetoken.moe.bank_tier import build_tier

        if config.use_dummy_weight:
            return None
        # Registration is capped by the host's page-lock budget; residency is not (the
        # resident rows save the CPU executor a disk read whether or not the GPU can
        # address them). FreeToken-Kai#2: asking for the whole residency stopped partway
        # and left the run with no usable layer at all.
        # Less what is page-locked already: the PLE table, and the --spec-mtp head's expert
        # bank, quantized into pinned memory before this and appended to the cache after it.
        mtp_head = sum(t.nbytes for t in (getattr(self, "_mtp_bank_host", None) or {}).values())
        return build_tier(
            config, method, pp=try_get_pp_info(), log=logger.info, warn=logger.warning,
            register_budget=_pin_budget_bytes(self._host_tables_bytes + mtp_head),
        )

    def write_moe_stats_idle(self) -> None:
        """Rewrite ``--moe-stats-out`` with everything counted so far (the scheduler went idle).

        The stop path alone is not enough: it runs when the scheduler worker takes a
        KeyboardInterrupt -- Ctrl+C, or SIGTERM (server/launch.py ``_stop_on_sigterm``) -- but a
        SIGKILL, a crash or a stop that outlives its grace period never gets there. Idle is when
        nothing is on the device, the histogram is a few tens of KB, and it is rewritten only
        after the server did something.
        """
        if not getattr(self, "_moe_stats_out", None):
            return
        cache = getattr(self.ctx, "moe_offload_cache", None)
        if cache is not None and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        first = not getattr(self, "_moe_stats_written", False)
        if self._write_moe_stats(quiet=not first) and first:
            self._moe_stats_written = True
            logger.info("--moe-stats-out: rewritten each time the server goes idle, and on stop")

    def _write_moe_stats(self, quiet: bool = False) -> str | None:
        """Dump the decode instrumentation to ``--moe-stats-out`` (idle and orderly stop)."""
        from freetoken.engine.moe_stats import write_moe_stats

        rank, size = getattr(self, "_moe_stats_rank", (0, 1))
        return write_moe_stats(
            getattr(self.ctx, "moe_offload_cache", None),
            getattr(self, "_moe_stats_out", None),
            rank,
            size,
            getattr(self, "_moe_stats_layer_range", None),
            quiet=quiet,
        )


def _profile_gpu(index: "int | None" = None) -> Tuple[str | None, str | None]:
    """(name, uuid) of visible device ``index`` (default: the current, i.e. bound, device); (None, None) without CUDA."""
    if not torch.cuda.is_available():
        return None, None
    ident = gpu_identity(torch.cuda.current_device() if index is None else index)
    return ident["name"], ident["uuid"]


def _is_unified_memory_gpu(index: "int | None" = None) -> bool:
    """True when the GPU has no separate device memory (cudaDevAttrIntegrated): host
    banks and the GPU slot cache are the same DRAM, so the offload family's pinned
    staging + slot gather are DRAM-to-DRAM copies with no PCIe link to hide behind.

    The attribute is reliable on true-UMA parts (Jetson, GB10/DGX Spark) but not on
    C2C-linked discrete-HBM parts (GH200 reports integrated=0 despite coherent CPU
    memory), and it has only been verified on GB10 so far --
    FREETOKEN_UNIFIED_MEMORY=0/1 overrides the probe where the attribute lies."""
    env = os.environ.get("FREETOKEN_UNIFIED_MEMORY")
    if env is not None:
        return env.strip().lower() not in {"0", "false", "no", "off"}
    if not torch.cuda.is_available():
        return False
    try:
        dev = torch.cuda.current_device() if index is None else index
        return bool(torch.cuda.get_device_properties(dev).is_integrated)
    except Exception:
        return False


_RESIDENT_EXPERT_QUANTS = ("none", "fp8_block", "mxfp8", "nvfp4", "gguf")


def _fused_resident_ok(model_config) -> bool:
    """Whether the resident ('fused') MoE path can hold this model's experts; DeepSeek-V4 experts stay offload."""
    if getattr(model_config, "expert_quant", "none") not in _RESIDENT_EXPERT_QUANTS:
        return False
    return getattr(model_config, "moe_weight_format", None) in (None, "bf16", "mxfp4")


def _ensure_expandable_segments() -> None:
    """Default the CUDA allocator to expandable segments.

    The motivating case is the offload prefill, which repeatedly dequantizes
    variable-sized NVFP4 expert blocks to BF16 (a different size per layer as the
    active-expert count varies). Under that alloc/free churn the default caching
    allocator fragments badly -- reserved memory can balloon far past the actual peak
    allocation (observed ~78GiB reserved for a <30GiB working set).
    ``expandable_segments`` lets freed regions of any size be reused, keeping
    reserved ~= allocated, so it is applied to every run, not just offload ones.

    Env vars are parsed once at import and ignored if set afterwards, so we apply the
    setting via the runtime API instead. Must run before the first CUDA allocation (the
    caller guarantees CUDA is not yet initialized). Any user-provided allocator config
    is respected and left untouched.
    """
    if os.environ.get("PYTORCH_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
        return
    try:
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    except Exception as exc:  # pragma: no cover - depends on torch build
        logger.info_rank0(f"Could not enable expandable_segments ({exc}); continuing")
        return
    logger.info_rank0("Enabled expandable_segments (override via PYTORCH_ALLOC_CONF)")


def _resolve_cache_type(has_linear_attention: bool, requested: str) -> str:
    # Hybrid GDN models default to the HybridRadixCache (snapshots GDN state at chunk
    # boundaries -> cross-request prefix reuse). An explicit ``--cache-type naive`` opts out
    # to the old no-reuse path (debugging / parity baseline / lower GDN-state memory).
    if has_linear_attention:
        return "naive" if requested == "naive" else "hybrid_radix"
    return requested


def _adjust_dsv41_config(config: EngineConfig, override) -> None:
    """DeepSeek-V4.1 config reconciliation, the DSV4 policy with the replay knob: sync the
    runtime into ``dsv41_args``, page_size = the window page P, radix -> swa_radix, decode graph
    batches <= max_running_req. Unlike DSV4 the prefill chunk keeps ``max_extend_tokens`` (whole
    window pages): at a 1M ceiling the window pool alone would admit ~40K-token chunks whose
    activations (64 x 512 latent queries per token) do not fit next to the expert cache."""
    model_config = config.model_config
    args = model_config.dsv41_args
    args.max_seq_len = config.max_seq_len
    args.max_batch_size = config.max_running_req + 1  # +1 dummy
    args.swa_decoder_replay = config.swa_decoder_replay
    if getattr(config, "kv_cache_dtype", "auto") == "auto":
        override("kv_cache_dtype", NVFP4_DS_MLA.name)
    P = args.window_size
    override("page_size", P)
    logger.info_rank0(
        f"DSV41 KV pages are {P}-token window pages; page_size set to {P}; SWA decoder replay: {args.swa_decoder_replay}"
        + ("" if args.swa_decoder_replay == "exact" else f" (prefix hits stop {P} tokens before the prompt end)")
    )
    if getattr(config, "cache_type", "radix") != "naive":
        override("cache_type", "swa_radix")
    current = getattr(config, "max_extend_tokens", None)  # a SchedulerConfig field
    if current is not None and (extend := max(P, current // P * P)) != current:
        override("max_extend_tokens", extend)
    mr = config.max_running_req
    if config.cuda_graph_max_bs is not None and config.cuda_graph_max_bs > mr:
        logger.warning_rank0(f"cuda_graph_max_bs {config.cuda_graph_max_bs} exceeds max_running_req {mr}; clamping (larger decode batches never occur).")
        override("cuda_graph_max_bs", mr)
    if config.cuda_graph_bs is not None:
        kept = [bs for bs in config.cuda_graph_bs if bs <= mr]
        if kept != list(config.cuda_graph_bs):
            logger.warning_rank0(f"dropping cuda_graph_bs entries above max_running_req {mr}: {[bs for bs in config.cuda_graph_bs if bs > mr]}")
            override("cuda_graph_bs", kept)


def _adjust_dsv4_config(config: EngineConfig, override) -> None:
    """DSV4 engine-config reconciliation at config-resolution time (before the pool exists).
    Syncs the resolved runtime config into the opaque ``dsv4_args`` payload, sets
    page_size to the window page P, forces single-chunk prefill, and clamps cuda_graph_bs/max_bs to
    the DSV4 decode batch size.
    """
    model_config = config.model_config
    if (dtype := getattr(config, "dtype", None)) is not None and dtype != torch.bfloat16:
        raise ValueError(f"DeepSeek-V4 runs in bfloat16 only, got --dtype {dtype}")
    if getattr(config, "kv_cache_dtype", "auto") == "auto":
        override("kv_cache_dtype", FP8_DS_MLA.name)
    model_config.dsv4_args.max_seq_len = config.max_seq_len
    model_config.dsv4_args.max_batch_size = config.max_running_req + 1  # +1 dummy
    # config.swa_full_tokens_ratio is the DSV4 window/full ratio directly (default sizing);
    # a runtime rebuild pins an absolute window via swa_num_pages_override instead.
    # DSV4's KV page IS the P-token window page (window == radix reuse granularity == lcm of
    # the compress ratios), so max_num_tokens = num_pages * page_size holds like every model.
    P = model_config.dsv4_args.window_size
    override("page_size", P)
    logger.info_rank0(f"DSV4 KV pages are {P}-token window pages; page_size set to {P}")
    # The generic CacheManager materializes DSV4 'radix' as the shared SWARadixCache (is_swa);
    # 'naive' stays naive with the pool's swa currency riding swa_paged.
    if getattr(config, "cache_type", "radix") != "naive":
        override("cache_type", "swa_radix")
    # 'radix' (SWARadixCache on the full-loc currency, carry-aware re-prefill) is the default and is
    # honored, as is an explicit 'naive'. Don't let max_extend_tokens force a second chunk within
    # one prompt (the pool's prefill_chunk_budget still chunks prompts larger than the window
    # pool); prefill batches ragged (bs>=1), each segment resuming from its own cached_len.
    if getattr(config, "max_extend_tokens", 0) < config.max_seq_len:
        override("max_extend_tokens", config.max_seq_len)

    # DSV4 decode batches at most max_running_req rows; its full-loc snapshot is sized to that,
    # so a graph bs above it would exceed the backend's captured snapshot rows. Clamp any
    # oversized explicit list / max_bs here (before GraphRunner ever sees it).
    mr = config.max_running_req
    if config.cuda_graph_max_bs is not None and config.cuda_graph_max_bs > mr:
        logger.warning_rank0(
            f"cuda_graph_max_bs {config.cuda_graph_max_bs} exceeds DSV4 max_running_req {mr}; "
            "clamping to max_running_req (larger decode batches never occur)."
        )
        override("cuda_graph_max_bs", mr)
    if config.cuda_graph_bs is not None:
        kept = [bs for bs in config.cuda_graph_bs if bs <= mr]
        if kept != list(config.cuda_graph_bs):
            dropped = [bs for bs in config.cuda_graph_bs if bs > mr]
            logger.warning_rank0(
                f"dropping cuda_graph_bs entries {dropped} above DSV4 max_running_req {mr} "
                "(larger decode batches never occur)."
            )
            override("cuda_graph_bs", kept)


def _parse_cpu_layers_spec(spec: str, num_moe_layers: int) -> frozenset[int]:
    """Parse ``--moe-cpu-layers``: an explicit MoE-layer id list (``"3,7,11"``), a count
    (``"8"`` -> 8 layers evenly strided across depth), or a fraction (``"0.5"``). Ids are
    indices into the MoE layers, ``[0, num_moe_layers)``."""
    s = spec.strip()
    if not s:
        return frozenset()
    if "," in s:
        ids = {int(x) for x in s.split(",") if x.strip()}
        for i in ids:
            if not 0 <= i < num_moe_layers:
                raise ValueError(
                    f"--moe-cpu-layers id {i} out of range [0, {num_moe_layers})"
                )
        return frozenset(ids)
    if "." in s:
        frac = float(s)
        if not 0.0 <= frac <= 1.0:
            raise ValueError(f"--moe-cpu-layers fraction {frac} must be in [0, 1]")
        k = round(frac * num_moe_layers)
    else:
        k = int(s)
        if not 0 <= k <= num_moe_layers:
            raise ValueError(f"--moe-cpu-layers count {k} must be in [0, {num_moe_layers}]")
    # k layers spread evenly across depth (frozenset dedups any rounding collisions;
    # k == 0 yields an empty range, hence an empty set).
    return frozenset(round(i * num_moe_layers / k) for i in range(k))


def _pin_probe_opted_in(config: EngineConfig) -> bool:
    """Kai: upstream's load-time pin probe (#742: pin the banks until CUDA refuses one, OS-lock the rest) runs only
    with FREETOKEN_PIN_PROBE=1. A refused cudaHostRegister has hung WSL hosts of this fork's size (pinned pages are
    never reclaimed), so --moe-cpu-layers auto keeps planning against the cap `ft doctor pin` recorded (or the
    estimate); --moe-bank-ram maps its banks and never probes."""
    return (
        os.environ.get("FREETOKEN_PIN_PROBE", "").strip().lower() in ("1", "true", "yes", "on")
        and not config.moe_bank_ram
    )


def _resolve_cpu_layers(config: EngineConfig, num_moe_layers: int, *, reserved: int = 0, method=None) -> frozenset[int]:
    """MoE layer ids whose decode runs on the CPU executor.

    ``--moe-strategy cpu`` -> every layer. ``--moe-strategy offload`` + ``--moe-cpu-layers``
    -> the parsed subset, or the pin-budget pick for ``auto`` (the rest stay on the GPU offload/PCIe path). Otherwise none.
    """
    if config.moe_strategy == "cpu":
        return frozenset(range(num_moe_layers))
    spec = config.moe_cpu_layers
    if not spec or not is_offload_moe_strategy(config.moe_strategy):
        return frozenset()
    if spec.strip() == "auto":
        return _auto_cpu_layers(config, num_moe_layers, reserved=reserved, method=method)
    return _parse_cpu_layers_spec(spec, num_moe_layers)


def _decode_target(config: EngineConfig) -> str:
    """Where routed experts decode, from the flags alone: hybrid co-compute, the CPU executor for some or all layers, or the GPU slot cache."""
    if config.moe_strategy == "hybrid":
        return "hybrid"
    if config.moe_strategy == "cpu" or (config.moe_cpu_layers and is_offload_moe_strategy(config.moe_strategy)):
        return "cpu"
    return "gpu"


# expert activations the CPU MoE executor supports (csrc ActKind)
_CPU_MOE_ACTS = (
    "silu", "swish", "gelu", "gelu_tanh", "gelu_pytorch_tanh", "swigluoai",
    "swiglu_clamp", "softcap_swiglu",
)


def _cpu_moe_executor_viable(model_config) -> bool:
    """Whether an automatic CPU-decode decision may target the CPU MoE executor.

    A default boot must degrade to GPU offload instead of crashing in CpuMoeExecutor after the whole load; explicit cpu/hybrid/--moe-cpu-layers picks still fail loudly."""
    from freetoken.moe.cpu_executor import compiled_extension_supports

    try:
        from freetoken.kernel import _cpu_moe
    except ImportError:
        return False
    act = getattr(model_config, "hidden_act", "silu")
    moe_wfmt = getattr(model_config, "moe_weight_format", None)
    if act not in _CPU_MOE_ACTS and moe_wfmt != "mxfp4":
        return False
    if moe_wfmt != "mxfp4" and not compiled_extension_supports(act):
        return False
    expert_quant = getattr(model_config, "expert_quant", "none")
    fmt = expert_quant if expert_quant != "none" else (moe_wfmt or "bf16")
    if fmt == "gguf":
        from freetoken.kernel import ggml_cpu

        return fmt in _cpu_moe.weight_formats() and ggml_cpu.select() is not None
    return fmt == "mxfp4" or fmt in _cpu_moe.weight_formats()


def _pp_group_timeout(config) -> float:
    """Seconds the --pp-size gloo group lets a send/recv block: FREETOKEN_RANK_WAIT_TIMEOUT_SECONDS,
    never below --distributed-timeout (the group used to carry that alone, 60 s)."""
    from freetoken.env import ENV

    return max(float(config.distributed_timeout), float(ENV.RANK_WAIT_TIMEOUT_SECONDS.value))


def _linear_state_host_slots(config) -> int:
    """--linear-state-host-slots where it applies (a hybrid GDN model on the hybrid radix cache,
    the only cache that keeps snapshots), else 0."""
    n = int(getattr(config, "linear_state_host_slots", 0) or 0)
    if n <= 0:
        return 0
    if config.model_config.linear_attention_group() is None or config.cache_type != "hybrid_radix":
        logger.warning_rank0(
            "--linear-state-host-slots is for hybrid GDN models on the hybrid radix cache; ignored"
        )
        return 0
    return n


def _linear_state_host_bytes(config) -> int:
    """Pinned bytes the host tier of the GDN snapshots takes (this rank's GDN layers only)."""
    n = _linear_state_host_slots(config)
    if not n:
        return 0
    from freetoken.kvcache.linear_state_pool import linear_state_bytes_per_req

    per = linear_state_bytes_per_req(
        config.model_config.linear_attention_group(), config.tp_size, config.dtype,
        # the model's states and a proposer's (--speculative-algorithm): the host slots hold both
        getattr(config, "slot_states", getattr(config.model_config, "slot_states", ())),
    )
    return n * per


def _mapped_cpu_layers(bank_tier, num_layers: int) -> frozenset[int]:
    """Layers of a ``--moe-bank-ram`` mapping the GPU cannot address, so they decode on CPU.

    Per layer, never all-or-nothing on bytes: registration walks the file layer by layer and
    stops when the page-lock budget is spent, so what comes back is a set of complete layers
    (mapped_bank). The layers outside it have no device address at all -- reading
    ``registered_bytes`` here instead ("some bytes registered") labelled every layer PINNED
    and the copy plan then asked ``device_ptr()`` for a block that was never registered:
    ``cudaHostGetDevicePointer``, "invalid argument", before the first token (FreeToken-Kai#2
    with an explicit ``--moe-bank-ram`` size over the host's cap).
    """
    if bank_tier is None:
        return frozenset()
    banks = getattr(bank_tier, "banks", None)
    if banks is None:
        return frozenset(range(num_layers))
    covered = getattr(banks, "registered_layers", None)
    if covered is None:  # older bank object: fall back to the all-or-nothing answer
        covered = set(range(num_layers)) if banks.fully_registered else set()
    return frozenset(i for i in range(num_layers) if i not in covered)


def _mapped_overlap_blocker(bank_tier) -> str | None:
    """Why the MoE prefill overlap cannot run on this ``--moe-bank-ram`` mapping, or None.

    Nothing registered: no part of the bank is a legal async DMA source. Registered in part --
    the pin budget ran out before the last layer -- the layers it missed decode on the CPU and
    are labelled LOCKED, and ``set_bank_sources`` refuses the overlap next to any LOCKED layer.
    Only "nothing" was handled, so a budget that covered 23 of 24 layers died at boot (the
    3060, once the budget was split between the ranks). With every layer registered it runs:
    prefetch_prefill_layer sends the registered prefix on the copy stream and bounces the rest.
    """
    if bank_tier is None:
        return None
    banks = getattr(bank_tier, "banks", None)
    if not banks or not banks.registered_bytes:
        return "nothing registered, so no part of a mapped bank is a legal async DMA source"
    covered = getattr(banks, "registered_layers", None)
    layers = getattr(banks, "layers", None)
    if covered is None or layers is None:  # older bank object: all or nothing
        return None if banks.fully_registered else "the mapping is registered only in part"
    missed = len(layers) - len(covered)
    if missed > 0:
        return (f"the pin budget covered {len(covered)} of {len(layers)} layers; the rest decode "
                f"on the CPU, and a LOCKED layer cannot feed the async prefill copy")
    return None


def _pin_budget_bytes(reserved: int = 0) -> int | None:
    """Bytes this process can still safely cudaHostRegister, or None when the platform does not cap pinning (plain Linux).

    Answered by :mod:`freetoken.moe.pin_probe`: a figure measured on this host when one exists,
    FREETOKEN_PIN_BUDGET_GB anywhere, and only otherwise a fraction of MemTotal -- which measurement
    shows is wrong in both directions (that module's docstring has the numbers). ``reserved``
    subtracts host bytes already pinned outside the expert banks (qwen4_exp's PLE table)."""
    from freetoken.moe.pin_probe import budget

    return budget(reserved)


def _pin_source() -> str:
    """Where the pin budget's figure came from, so a log line or a refusal says whether it was measured."""
    from freetoken.moe.pin_probe import source

    return source()


def _bank_bytes(config: EngineConfig, method=None, layer_methods=None) -> int | None:
    from freetoken.moe.expert_banks import bank_bytes_estimate, ftw_bank_bytes

    return ftw_bank_bytes(config.model_path) or bank_bytes_estimate(config.model_config, method, layer_methods)


def _pin_hint(reserved: int, *, cpu_layers_set: bool = False) -> str:
    if _pin_budget_bytes(reserved) is None:
        return "the expert banks need more page-locked host RAM than this host has; free host RAM or serve a smaller model"
    if cpu_layers_set:
        # the flag the other branch asks for is already on the command line and the split it planned
        # still did not fit, so the budget was wrong, not the flag; #2 read as "pass
        # --moe-cpu-layers auto" to a reporter who had passed exactly that
        return (
            "--moe-cpu-layers is already set, so this host's pin cap is below the budget the split was "
            "planned against; the cap measured by this failure has been recorded and the next start "
            "plans for it, or set FREETOKEN_PIN_BUDGET_GB / --moe-cpu-layers 1.0 to force it now"
        )
    return (
        "pass --moe-cpu-layers auto to lock the layers over the pin budget for CPU decode, "
        "or --moe-cpu-layers <count|fraction|ids> to choose them yourself"
    )


def _check_pin_budget(config: EngineConfig, *, reserved: int, bank_bytes: Callable[[], int | None], hint: str | None = None) -> None:
    """Stop a plain offload boot whose banks exceed a known pin budget before any bank is read; ``bank_bytes()`` sizes
    the banks this process pins, ``hint`` replaces the default advice."""
    if config.moe_cpu_layers or config.moe_strategy not in ("offload", "hybrid"):
        return
    budget = _pin_budget_bytes(reserved)
    bank_bytes = bank_bytes() if budget is not None else None
    if bank_bytes and bank_bytes > budget:
        raise ValueError(
            f"expert banks need {bank_bytes / 2**30:.1f} GiB of pinned host RAM but the pin budget is "
            f"{budget / 2**30:.1f} GiB, {_pin_source()} (WSL caps CUDA pinning; run \'ft doctor pin\' to "
            f"measure this host, or set FREETOKEN_PIN_BUDGET_GB); {hint or _pin_hint(reserved)}"
        )


def _check_host_ram(config: EngineConfig, *, method=None, layer_methods=None) -> None:
    """Refuse a boot whose expert banks, held whole in host RAM, cannot fit what is free now; warn
    when they fit only without the rest of the server (``disk_probe.host_ram_verdict``).

    Under ``--pp-size`` every rank on this host loads its slice at once, so the comparison is of
    the whole model's banks (this rank's, scaled by its share of the MoE layers) against the RAM
    they all share. A size that cannot be estimated skips the check."""
    from freetoken.moe import disk_probe
    from freetoken.moe.expert_banks import bank_bytes_estimate, ftw_bank_bytes

    ranks = config.tp_info.size if config.is_pp else 1
    # an FTW checkpoint's metadata sizes the whole model already; the estimate is of this rank's layers
    bank_bytes = ftw_bank_bytes(config.model_path)
    if not bank_bytes:
        bank_bytes = bank_bytes_estimate(config.model_config, method, layer_methods)
        if not bank_bytes:
            return
        local = config.model_config.num_moe_layers
        full = config.full_model_config.num_moe_layers if config.is_pp else local
        if local and full and full != local:
            bank_bytes = bank_bytes * full // local
    verdict = disk_probe.host_ram_verdict(
        bank_bytes, ranks, disk_probe.meminfo(), disk_probe.cgroup_memory_headroom(),
        # the dense weights are loaded by now: that part of the rest of the server is already out of MemAvailable
        held=disk_probe.process_held_bytes(),
    )
    if verdict.level == "short":
        raise ValueError(verdict.message)
    if verdict.level == "tight":
        logger.warning_rank0(verdict.message)


def _auto_cpu_layers(config: EngineConfig, num_moe_layers: int, *, reserved: int = 0, method=None) -> frozenset[int]:
    """Pick CPU (locked) MoE layers for ``--moe-cpu-layers auto``: none while the banks fit the pin budget.

    Locks just enough head+tail layers: per-layer decode miss rates are U-shaped, so the ends are the cheapest to move off the slot cache."""
    if config.moe_bank_ram:
        # --moe-bank-ram already answers the question this split exists to answer: the banks are
        # a file mapping and only the resident prefix is locked, so the pin budget is not what
        # decides how much of them fits. Splitting anyway takes the VRAM expert cache away from
        # the layers it locks -- on gpt-oss-120b that was 9 of 36 layers and 12.5 vs 14.6 tok/s.
        # An explicit layer list or count still means what it says.
        logger.info_rank0("--moe-cpu-layers auto: ignored under --moe-bank-ram (the banks are mapped, not pinned)")
        return frozenset()
    bank_bytes = _bank_bytes(config, method)
    if not bank_bytes:
        return frozenset()
    budget = _pin_budget_bytes(reserved)
    if budget is None or bank_bytes <= budget:
        return frozenset()
    if not _cpu_moe_executor_viable(config.model_config):
        raise ValueError(
            f"--moe-cpu-layers auto: banks {bank_bytes / 2**30:.2f} GiB exceed the "
            f"pin budget {budget / 2**30:.2f} GiB, but the CPU MoE executor cannot "
            f"serve this model (see --moe-strategy cpu requirements)"
        )
    n = min(num_moe_layers, math.ceil(num_moe_layers * (1 - budget / bank_bytes)))
    head = (n + 1) // 2
    ids = frozenset(range(head)) | frozenset(range(num_moe_layers - (n - head), num_moe_layers))
    logger.info_rank0(
        f"--moe-cpu-layers auto: banks {bank_bytes / 2**30:.2f} GiB > pin budget "
        f"{budget / 2**30:.2f} GiB ({_pin_source()}); locking {n} head+tail MoE layers for CPU decode "
        f"({sorted(ids)})"
    )
    return ids


# MoE-only knobs and the value each resolves to on a dense model. moe_strategy is handled
# separately (its dense value is 'fused', but 'auto' resolves there without a warning).
_DENSE_MOE_SETTINGS = {
    "moe_cache_size": 0,
    "moe_cache_rate": None,
    "moe_cache_auto": False,
    "moe_cache_mem": None,
    "moe_cache_scope": "unified",
    "moe_cache_split": "equal",
    "moe_cpu_layers": None,
    "moe_cpu_threads": 0,
    "moe_hybrid_max_fetch": -1,
    "moe_locked_fetch": -1.0,
    "moe_locked_max_fetch": 8,
    "moe_prefill_overlap": True,
    "moe_prefill_hit_d2d": False,
    "expert_load": "auto",
}


def _adjust_ftw_quant_backend(model_path: str, quant_backend: QuantBackend) -> QuantBackend:
    """--quant-backend with an FTW checkpoint's packed expert kernel filled in where the flag leaves that table automatic.

    An entry that names another kernel is refused here, before any bank is read."""
    from freetoken.checkpoint.ftw import ftw_quant_format
    from freetoken.moe.legacy_format import kind_kernel_for

    with _weight_load_context():
        fmt = ftw_quant_format(model_path) if model_path else None
    if fmt is None:
        return quant_backend
    try:
        kind, kernel = kind_kernel_for(fmt)
    except KeyError:
        return quant_backend
    requested = quant_backend.select(LayerKind.MOE, kind)
    if requested == kernel:
        return quant_backend
    if requested != "auto":
        raise ValueError(
            f"the FTW checkpoint's expert banks were packed for {kind} / {kernel} but --quant-backend asks for "
            f"{requested}; drop the entry, or reconvert with ft checkpoint --quant-backend moe.{kind}={requested}"
        )
    return QuantBackend(quant_backend.items + (((LayerKind.MOE, kind), kernel),))


def offload_layer_methods(model) -> list | None:
    """The expert method of each offload MoE layer of ``model``, by MoE-layer id; None for models whose MoE layers carry none (GGUF)."""
    layers = [l for l in iter_offload_moe_layers(model) if getattr(l, "quant_method", None) is not None]
    if not layers:
        return None
    layers.sort(key=lambda layer: layer.layer_id)
    assert [layer.layer_id for layer in layers] == list(range(len(layers))), [layer.layer_id for layer in layers]
    return [layer.quant_method for layer in layers]


def shared_offload_method(model):
    """The expert method the offload MoE layers of ``model`` use, or None for models whose MoE layers carry none (GGUF).

    With experts of several formats (a checkpoint that keeps some layers unquantized) this is the format of the most
    layers; the cache then takes every layer's method (``offload_layer_methods``) and keeps one slot pool per format."""
    from freetoken.moe.expert_banks import method_groups

    methods = offload_layer_methods(model)
    if methods is None:
        return None
    groups = method_groups(methods)
    found = ", ".join(f"{m.kind} via {m.kernel.name}" + (f" on {len(ids)} layers" if len(groups) > 1 else "") for m, ids in groups)
    logger.info_rank0(f"MoE experts: {found}")
    return groups[0][0]


def _nearest_thread_row(rows: dict, key: str, threads: int) -> tuple[dict | None, int | None]:
    """Kai: the `ft bench bw` row of ``key``'s layer kind benched with the worker count nearest ``threads`` (the key's own
    count has no row), as ``(row, its thread count)``; ``(None, None)`` when the kind was never benched."""
    prefix = key[: key.rfind(":t") + 2]
    best: tuple[int, int, dict] | None = None
    for other, row in rows.items():
        if not other.startswith(prefix) or not isinstance(row, dict):
            continue
        try:
            t = int(other[len(prefix):])
        except ValueError:
            continue
        rank = (abs(t - threads), t)
        if best is None or rank < best[:2]:
            best = (*rank, row)
    return (best[2], best[1]) if best else (None, None)


def _slot_limit(layer_methods) -> int | None:
    """The tightest slot cap of the layers' expert kernels (a pool never mixes kernels, but the limit is checked per pool against the largest)."""
    limits = [limit for limit in (m.slot_limit() for m in layer_methods) if limit is not None]
    return min(limits) if limits else None


def _check_layer_formats(banks, layer_methods) -> None:
    from freetoken.moe.legacy_format import legacy_format_for

    want = [legacy_format_for(m.kind, m.kernel.name) for m in layer_methods]
    have = banks.layer_formats or [banks.quant_format] * len(want)
    bad = [layer for layer, (w, h) in enumerate(zip(want, have)) if w != h]
    if bad:
        raise ValueError(
            f"expert banks of MoE layers {bad[:8]} were packed as {[have[l] for l in bad[:8]]} but the model binds "
            f"{[want[l] for l in bad[:8]]}; reconvert the checkpoint or select those kernels"
        )


def _validate_parallel(config: EngineConfig, tp: ParallelGroup) -> bool:
    """Run the family's early parallel validator for --tp > 1; returns True when it opts into ShardSpec + split experts."""
    if tp.size == 1:
        return False
    from freetoken.models.register import validate_parallel

    return validate_parallel(
        config.model_config,
        tp,
        model_path=None if config.use_dummy_weight else config.model_path,
    )


def _meta_model(config: EngineConfig, decode_target: str):
    from freetoken.models import create_model
    from freetoken.utils.torch_utils import torch_dtype

    set_quant_backend(_adjust_ftw_quant_backend(config.model_path, QuantBackend.parse(config.quant_backend)))
    object.__setattr__(config.model_config, "moe_strategy", config.moe_strategy)
    object.__setattr__(config.model_config, "decode_target", decode_target)
    with torch.device("meta"), torch_dtype(config.dtype):
        return create_model(config.model_config)


def offload_expert_methods(config: EngineConfig) -> tuple:
    """``(method, layer_methods)`` of ``config``'s model, from a meta-device build: the most common expert method and,
    for experts of several formats, one per MoE layer (else None).

    For tools that load expert banks without an engine (the FTW converter); they pack for GPU decode."""
    from freetoken.moe.expert_banks import is_mixed

    model = _meta_model(config, "gpu")
    layer_methods = offload_layer_methods(model)
    return shared_offload_method(model), (layer_methods if is_mixed(layer_methods) else None)


def meta_offload_layer_methods(config: EngineConfig, decode_target: str) -> list | None:
    """The expert method of each offload MoE layer of ``config``'s model, from a meta-device build for ``decode_target``; see ``offload_layer_methods``."""
    return offload_layer_methods(_meta_model(config, decode_target))


def offload_expert_method(config: EngineConfig):
    """The (most common) offload expert method of ``config``'s model; see ``offload_expert_methods``."""
    return offload_expert_methods(config)[0]


def _adjust_config(config: EngineConfig):
    def override(attr: str, value: Any):  # this is dangerous, use with caution
        object.__setattr__(config, attr, value)

    model_config = config.model_config
    if getattr(config, "swa_full_tokens_ratio", 0.2) is None:
        override("swa_full_tokens_ratio", getattr(model_config, "swa_full_tokens_ratio", None) or 0.2)
    single_stream_only = getattr(model_config, "single_stream_only", False)
    is_dsv4 = getattr(model_config, "dsv4_args", None) is not None
    is_dsv41 = getattr(model_config, "dsv41_args", None) is not None
    has_swa_attention = getattr(model_config, "has_swa_attention", False)
    has_linear_attention = getattr(model_config, "has_linear_attention", False)
    is_moe = getattr(model_config, "is_moe", False)
    expert_quant = getattr(model_config, "expert_quant", "none")

    if not is_moe:
        # A dense model has no routed experts: the MoE knobs are inert, and the offload family
        # is worse than inert -- engine init would build an expert cache for a model that has
        # none and abort startup (weights already resident) on an unrelated expert-source
        # error. Drop them at this one choke point, which the CLI and the programmatic
        # LLM(...) path both pass through. 'auto'/'fused' is the silent dense resolution;
        # anything else was asked for explicitly, so report what is being ignored.
        dropped = [
            f"{name}={getattr(config, name)!r}"
            for name, dense_value in _DENSE_MOE_SETTINGS.items()
            if getattr(config, name, dense_value) != dense_value
        ]
        if config.moe_strategy not in ("auto", "fused"):
            dropped.insert(0, f"moe_strategy={config.moe_strategy!r}")
        override("moe_strategy", "fused")
        for name, dense_value in _DENSE_MOE_SETTINGS.items():
            override(name, dense_value)
        if dropped:
            logger.warning_rank0(
                f"{getattr(model_config, 'model_type', 'model')} is a dense model (no routed "
                f"experts); ignoring MoE settings: {', '.join(dropped)}"
            )

    if single_stream_only:
        # The model runs one sequence at a time: it collapses the batch to one row and the
        # decode CUDA graph is captured at bs=1. Force the runtime knobs so the KV pool, page
        # table and graph capture all stay bs=1.
        if config.max_running_req != 1:
            override("max_running_req", 1)
        if config.cuda_graph_max_bs is None or config.cuda_graph_max_bs >= 1:
            override("cuda_graph_bs", [1])
            override("cuda_graph_max_bs", 1)

    if config.cuda_graph_max_bs is None:
        override("cuda_graph_max_bs", config.max_running_req)

    if is_dsv4:
        _adjust_dsv4_config(config, override)
    if is_dsv41:
        _adjust_dsv41_config(config, override)

    if has_swa_attention:
        # Both SWA cache paths use the global-paged swa pool (page_size==1 only for now).
        if config.page_size != 1:
            raise ValueError(
                f"SWA models currently support only page_size=1, got {config.page_size}."
            )
        # naive keeps cache_type='naive' (NaivePrefixCache, no reuse) on the paged pool (==
        # sglang SWAChunkCache); radix materializes as swa_radix (SWARadixCache, cross-request
        # reuse == sglang SWARadixCache). Both allocate from the same swa pool + free out-of-window.
        if getattr(config, "cache_type", "radix") != "naive":
            if not 0.0 < config.swa_full_tokens_ratio <= 1.0:
                raise ValueError(
                    f"swa_full_tokens_ratio must be in (0, 1], got {config.swa_full_tokens_ratio}"
                )
            override("cache_type", "swa_radix")

    if has_linear_attention:
        override(
            "cache_type",
            _resolve_cache_type(True, getattr(config, "cache_type", "radix")),
        )

    # Type x backend capability matrix: resolve auto from the per-type priority
    # lists, then validate whatever is now selected (explicit or auto) -- every
    # comma part must serve every required type, with packages/arch available.
    required_attn_types = _required_attn_types(model_config)
    _dtype = getattr(config, "dtype", None)  # duck-typed test configs omit it
    if (
        required_attn_types & {AttnType.BSA, AttnType.QSA}
        and _dtype is not None
        and _dtype.itemsize != 2
    ):
        # Reject at config time: the BSA/QSA pool's own assert only fires after the
        # model is resident (and not at all under `python -O`).
        raise ValueError(
            f"--dtype {config.dtype}: block-sparse attention serves 16-bit "
            "compute only (the index slab budgets 2 bytes/token); use bfloat16 "
            "or float16."
        )
    if _dtype == torch.float16 and "mxfp8" in (
        getattr(model_config, "attn_quant", "none"),
        getattr(model_config, "dense_quant", "none"),
    ):
        # The MXFP8 GEMV folds the pow2-descaled fp8 weight into the activation
        # dtype; fp16's narrow exponent can overflow/flush what bf16 represents
        # exactly, and the combination was never numerically validated.
        raise ValueError(
            "--dtype float16 with MXFP8 resident weights is unsupported (the "
            "W8A16 fold is only validated exact in bfloat16); use bfloat16."
        )
    if _dtype == torch.float16 and getattr(getattr(model_config, "quant", None), "weight_scales", False):
        # GGUF NVFP4 results are stored in the activation dtype before weight_scale_2 (~1e-4) multiplies them, which overflows fp16.
        raise ValueError("--dtype float16 with NVFP4 GGUF weight scales is unsupported (the unscaled results overflow float16); use bfloat16.")
    _validate_kv_format(config, model_config)
    if config.attention_backend == "auto":
        override(
            "attention_backend",
            _resolve_auto_attention_backend(required_attn_types, getattr(config, "kv_format", NONE)),
        )
        logger.info_rank0(f"Auto-selected attention backend: {config.attention_backend}")
    _validate_attention_backend_choice(config, override, required_attn_types)
    if getattr(config, "speculative_algorithm", None) is not None:
        _adjust_spec_config(config, override, is_dsv4 or is_dsv41 or has_swa_attention)
        # a proposer may add its own KV layers to the target's config
        model_config = config.model_config

    if config.moe_cache_rate is not None:
        total_experts = config.model_config.num_moe_layers * config.model_config.num_experts
        override("moe_cache_size", math.ceil(total_experts * config.moe_cache_rate))

    # The CPU MoE executor supports the silu/gelu family plus the clamped
    # swigluoai (csrc ActKind; "gpt_oss_swiglu" rides inside the mxfp4 kernel and
    # swigluoai the generic GEMV epilogue). A model with any other expert
    # activation cannot decode on the CPU: reject an explicit cpu/hybrid pick at
    # config time.
    # hidden_act (the dense activation) stands proxy for the expert activation --
    # true for every in-tree model. mxfp4 experts pass regardless: their act runs
    # inside the mxfp4 kernel, not the generic epilogue.
    _cpu_moe_act_ok = getattr(model_config, "hidden_act", "silu") in _CPU_MOE_ACTS or (
        getattr(model_config, "moe_weight_format", None) == "mxfp4"
    )
    if (
        is_moe
        and not _cpu_moe_act_ok
        and (config.moe_strategy in ("cpu", "hybrid") or config.moe_cpu_layers)
    ):
        asked = (
            f"--moe-cpu-layers={config.moe_cpu_layers!r}"
            if config.moe_strategy not in ("cpu", "hybrid")
            else f"--moe-strategy {config.moe_strategy!r}"
        )
        raise ValueError(
            f"{asked}: the CPU MoE executor does not support this model's expert "
            f"activation {getattr(model_config, 'hidden_act', None)!r}; drop the flag "
            "and let every layer decode on the GPU offload path instead."
        )

    if is_moe and config.moe_strategy == "auto":
        # A MoE model always defaults to the offload family: experts stream from pinned host
        # banks into an auto-sized GPU slot cache, which is the only default that serves a model
        # bigger than the GPU. The resident 'fused' path (every expert format but
        # DeepSeek-V4's) is still reachable, but only when asked for explicitly
        # -- auto never picks it, because nothing here knows whether the experts would fit in
        # HBM and a wrong guess is a weight-load OOM rather than a slower-but-working run.
        default_backend = "offload"
        # Unified memory (GB10/DGX Spark, Jetson): there is no host/device boundary, so
        # the offload family stages and gathers between two names for the same DRAM (on
        # GB10 this added a measured ~130 s stall to every request, #369). Resident
        # experts are the safe default here, not the risky one: the model and its banks
        # page from the same pool, so the "wrong guess = weight-load OOM" rationale above
        # does not apply. Only formats the resident path
        # can actually hold take this branch; the rest stay on offload as before.
        unified_memory = _is_unified_memory_gpu()
        if unified_memory and _fused_resident_ok(model_config):
            default_backend = "fused"
            logger.info_rank0(
                "Unified-memory GPU detected; auto-selecting 'fused' MoE strategy "
                "(resident experts) instead of offload"
            )
            # the cache sizing flags get their own warning in the 'fused' block below
            inert = [flag for flag, on in (
                (f"--moe-cpu-layers={config.moe_cpu_layers}", config.moe_cpu_layers),
                ("--moe-prefill-hit-d2d", config.moe_prefill_hit_d2d),
                ("--disable-moe-prefill-overlap", not config.moe_prefill_overlap),
            ) if on]
            if inert:
                logger.warning_rank0(
                    f"Unified-memory GPU serves MoE experts resident; ignoring {', '.join(inert)} "
                    "(use --moe-strategy offload to keep the offload flags)"
                )
                override("moe_cpu_layers", None)
        elif config.moe_bank_ram and _cpu_moe_executor_viable(model_config):
            # Kai: --moe-bank-ram registers only the resident rows of the bank file for PCIe, and the
            # rest decode on the CPU executor -- which plain offload never builds: its decode fetches
            # every miss, rows the GPU has no address for included. On two RTX 3060s every answer
            # was "!!!" (Flash-Next UD-IQ4_XS GGUF, FreeToken-Kai#5); an RTX 2060 died in the decode
            # graph capture with an illegal memory access (Ornith NVFP4, 2026-11-01).
            default_backend = "hybrid"
            logger.info_rank0(
                "--moe-bank-ram: the experts outside the RAM cap decode on the CPU, so the MoE "
                "strategy is hybrid"
            )
        override("moe_strategy", default_backend)
        logger.info_rank0(f"Auto-selected MoE strategy: {config.moe_strategy}")

        if (
            is_offload_moe_strategy(config.moe_strategy)
            and config.moe_cache_size <= 0
            and config.moe_cache_rate is None
            and config.moe_cache_mem is None
            and not getattr(config, "moe_cache_auto", False)
        ):
            # args.py's "no sizing flag -> default --moe-cache-auto" only fires when the
            # backend is already offload-family at *parse* time. A bare `ft serve <FTW MoE
            # checkpoint>` (no --moe-strategy, no cache flags) still has moe_strategy=="auto" at
            # parse time -- the auto -> offload/cpu/hybrid resolution above is the first point
            # the concrete backend is known, so mirror the same default here: no sizing flag
            # was given, so let the scheduler resolve the cache size from free VRAM instead of
            # failing the _require_offload_cache_size guard with size=0.
            override("moe_cache_auto", True)
            logger.info_rank0(
                "No MoE cache sizing flag given; defaulting to --moe-cache-auto for "
                f"auto-selected strategy {config.moe_strategy!r}"
            )

    if (
        is_moe
        and config.moe_strategy == "offload"
        and _is_unified_memory_gpu()
        and _fused_resident_ok(model_config)
    ):
        # An explicit offload pick is honored, but on unified memory the user is paying
        # for copies between two names for the same DRAM; say so once at config time.
        logger.warning_rank0(
            "--moe-strategy offload on a unified-memory GPU: expert 'streaming' copies "
            "DRAM to DRAM (there is no PCIe link to overlap it with). If the model fits, "
            "--moe-strategy fused avoids the slot-cache machinery entirely."
        )

    if is_moe and config.moe_strategy == "fused":
        # An explicit 'fused' keeps the experts resident, so there is no slot cache to size. The
        # sizing flags no longer redirect the backend, so ignore them here and say so -- the
        # geometry the user asked for is what runs. Report the flag actually passed: --moe-cache-
        # rate was already folded into moe_cache_size above, and the sizing flags are mutually exclusive.
        if config.moe_cache_rate:
            inert = f"--moe-cache-rate={config.moe_cache_rate}"
        elif config.moe_cache_size:
            inert = f"--moe-cache-size={config.moe_cache_size}"
        elif config.moe_cache_mem is not None:
            inert = f"--moe-cache-mem={config.moe_cache_mem}"
        elif getattr(config, "moe_cache_auto", False):
            inert = "--moe-cache-auto"
        else:
            inert = None
        if inert:
            logger.warning_rank0(
                f"MoE backend 'fused' keeps its experts resident; ignoring {inert} "
                "(use --moe-strategy offload to serve experts from a slot cache)"
            )
            override("moe_cache_size", 0)
            override("moe_cache_rate", None)
            override("moe_cache_mem", None)
            override("moe_cache_auto", False)

    if is_moe and config.moe_strategy == "cpu":
        # CPU-compute decode keeps experts in host RAM and computes them on the CPU;
        # the GPU only holds the two-layer prefill double buffer. So the slot cache is
        # fixed at exactly two expert layers (prefill overlap requires >= 2*num_experts)
        # and --moe-cache-size / --moe-cache-auto / --moe-cache-rate do not apply.
        num_experts = config.model_config.num_experts
        if getattr(config, "moe_cache_auto", False):
            override("moe_cache_auto", False)
        override("moe_cache_mem", None)
        override("moe_cache_size", 2 * num_experts)
        override("moe_prefill_overlap", True)
        logger.info_rank0(
            f"MoE backend 'cpu': decode computes experts on CPU; GPU keeps a "
            f"two-layer prefill buffer (moe_cache_size={2 * num_experts})"
        )

    if (
        is_moe
        and expert_quant not in _RESIDENT_EXPERT_QUANTS
        and not is_offload_moe_strategy(config.moe_strategy)
    ):
        raise ValueError(
            f"{expert_quant} experts require --moe-strategy offload or cpu, "
            f"got {config.moe_strategy!r}"
        )

    if is_moe and config.moe_cpu_layers and config.moe_strategy not in ("offload", "hybrid"):
        # the layer split needs the offload host banks + slot cache; 'cpu' already runs every layer on CPU, 'fused' keeps experts resident on the GPU (no host banks)
        raise ValueError(
            "--moe-cpu-layers requires --moe-strategy offload or hybrid (got "
            f"{config.moe_strategy!r}); use --moe-strategy cpu to run all layers on CPU"
        )

    if is_moe and config.moe_cpu_layers and config.moe_cpu_layers.strip() != "auto":
        if not _parse_cpu_layers_spec(config.moe_cpu_layers, model_config.num_moe_layers):
            override("moe_cpu_layers", None)

    if is_moe:
        object.__setattr__(model_config, "moe_strategy", config.moe_strategy)
        object.__setattr__(model_config, "decode_target", _decode_target(config))

    # Must stay LAST: page_size is only final here (_adjust_dsv4_config sets P=128, the
    # TRTLLM block sets 64). Also covers the programmatic LLM(...) path that bypasses parse_args.
    if config.num_token_override is not None:
        if config.num_page_override is not None:
            raise ValueError("--num-tokens and --num-pages are mutually exclusive")
        if config.num_token_override % config.page_size != 0:
            raise ValueError(
                f"--num-tokens {config.num_token_override} is not a multiple of the resolved "
                f"page size {config.page_size}; nearest valid values: "
                f"{config.num_token_override // config.page_size * config.page_size} or "
                f"{(config.num_token_override // config.page_size + 1) * config.page_size}"
            )
        override("num_page_override", config.num_token_override // config.page_size)

    # The rope cos/sin table covers rotary_config.table_positions, and neither rope kernel
    # bounds-checks the position it gathers with -- a longer ceiling reads past the table.
    # DSV4 is exempt: it sizes its own table from the resolved max_seq_len (_adjust_dsv4_config).
    rotary = getattr(model_config, "rotary_config", None)
    seq_override = getattr(config, "max_seq_len_override", None)
    if seq_override is not None and rotary is not None and not (is_dsv4 or is_dsv41):
        if seq_override > rotary.table_positions:
            raise ValueError(
                f"--max-seq-len-override {seq_override} exceeds the model's "
                f"rope table ({rotary.table_positions} positions). Serving past it would read "
                "out of bounds; extend the rope with --hf-overrides (YaRN rope_parameters) instead."
            )

    # The startup ServerArgs dump is the *requested* config, printed in the frontend process
    # before any of the resolution above ran -- so "moe_strategy='auto'" is all it can say. This
    # is the one line that reports what actually runs, for every path (explicit backends never
    # hit an "Auto-selected ..." log at all).
    resolved = [
        f"attention_backend={config.attention_backend!r}",
        f"cache_type={getattr(config, 'cache_type', 'radix')!r}",
        f"page_size={config.page_size}",
    ]
    if is_moe:
        resolved.insert(0, f"moe_strategy={config.moe_strategy!r}")
    logger.info_rank0(f"Resolved config: {', '.join(resolved)}")
