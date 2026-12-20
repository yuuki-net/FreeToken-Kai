# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM (vllm/models/qwen4_exp/nvidia/ops/qsa.py)
"""Sparse paged GQA over the QSA selection."""

from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

from freetoken.kernel.triton.attention import _dequant_tile, _use_gfx11_f16_reader
from freetoken.kernel.triton.bf16_linear import pdl_enabled
from freetoken.kernel.triton.kv_rows import _kv_tile_gfx11_f16, kv_row_scale, kv_scale_args, kv_tile, kv_tile_fp4
from freetoken.kvcache.format import NONE, KVFormat
from freetoken.utils import init_logger
from freetoken.utils.torch_utils import clear_cuda_error

logger = init_logger(__name__)

try:  # triton >= 3.0
    from triton.runtime.errors import OutOfResources as _OUT_OF_RESOURCES
except ImportError:  # pragma: no cover - older triton raises a plain error

    class _OUT_OF_RESOURCES(Exception):  # noqa: N801
        pass


# Shared memory per block, by what the profile asks for. Wider tiles and deeper pipelining
# read more of the KV slab at once, so both are ways down. Order matters: BLOCK_N is worth
# more than num_stages (it is what the profile was chosen for), so give up the pipelining
# first and only then narrow the tile (see _profile_ladder for why 16 comes before n/2).
_LADDER_DESC = (
    "BLOCK_N/num_warps/num_stages: (n,w,2) -> (n,w,1) -> (16,4,2) -> (16,4,1) -> (n/2,4,2) -> (n/2,4,1)"
    " -> (n/2,w,2) -> (n/2,w,1)"
)

# key -> the profile that was accepted, so the exception is paid once per shape and not once
# per layer per token.
_ACCEPTED: dict[tuple, tuple[int, int, int, int]] = {}
_REFUSED: set[tuple] = set()
_BAD_FORCED: set[str] = set()

# Kai (FreeToken-Kai#8): a prefill over a quantized K/V dequantizes the pages it reads into a
# 16-bit scratch first and runs the 16-bit kernel. Dequantizing inside the loop is the decode
# design (a few rows, each tile read once); a prefill chunk walks every selected tile once per
# query row, so the unpack is paid thousands of times per page. RTX 2060, Flash-Next's shape
# (24 q heads, 2 kv heads, 256 dim, top-k 2048), tile (16, 4 warps): 1024 rows over 4k context
# 422 -> 98 ms, 4096 over 16k 1693 -> 393 ms; the dequant itself 0.35-1.2 ms; output identical
# to the bit. A Quadro RTX 8000 saw the same in serving: q8_0 170 tok/s against 415 with fp16.
# RTX 3060 (Ampere) is worse still, the q8_0 tile does not fit at 2 stages: 1024 rows over 4k
# 318 -> 11.7 ms (fp16 KV 11.2), 4096 over 16k 1253 -> 43.7 ms (fp16 KV 42.3).
_DEQUANT_ENV = "FREETOKEN_QSA_DEQUANT"
_DEQUANT_MB_ENV = "FREETOKEN_QSA_DEQUANT_MB"
# The scratch is this chunk's whole context, both K and V, 16-bit: 2 KiB a token for
# Flash-Next, so 256 MiB covers 128k. Past it the in-kernel dequant keeps its tile footprint.
_DEQUANT_MB = 256


def _dequant_prefill_on() -> bool:
    """On by default except on Hopper and datacenter Blackwell, whose in-kernel unpack is the
    tuned path and was not measured here; ``FREETOKEN_QSA_DEQUANT=1`` / ``0`` forces it on or off."""
    env = os.environ.get(_DEQUANT_ENV)
    if env is not None:
        return env == "1"
    from freetoken.utils.arch import is_sm90_family, is_sm100_family

    return not (is_sm90_family() or is_sm100_family())


def _dequantized_pages(k_cache, v_cache, k_scales, v_scales, logical_indices, block_table, kv_quant, dtype, head_dim):
    """``(k, v, block_table)`` over a 16-bit copy of the pages this batch can read, or None to
    keep the quantized path (graph capture, nothing selected, or past the scratch budget).

    The table's first ``n`` columns cover every selected logical token; their pages are
    gathered in table order and the table is renumbered onto the copy, so the kernel reads the
    same rows by the same logical index."""
    from freetoken.kvcache.kv_quant import dequantize_rows

    if torch.cuda.is_current_stream_capturing():
        return None
    page_size = k_cache.shape[1]
    last = int(logical_indices.max().item())  # one sync per layer of a prefill chunk
    if last < 0:
        return None
    width = min(last // page_size + 1, block_table.shape[1])
    table = block_table[:, :width]
    scratch = 2 * table.numel() * page_size * k_cache.shape[2] * head_dim * torch.empty((), dtype=dtype).element_size()
    budget = max(1, int(os.environ.get(_DEQUANT_MB_ENV) or _DEQUANT_MB)) << 20
    if scratch > budget:
        return None
    # rows of the table past a request's own pages hold whatever the pool left there: clamp, the
    # kernel never reads them
    pages = table.reshape(-1).to(torch.int64).clamp_(0, k_cache.shape[0] - 1)
    k = dequantize_rows(k_cache.index_select(0, pages), k_scales.index_select(0, pages), kv_quant, dtype)
    v = dequantize_rows(v_cache.index_select(0, pages), v_scales.index_select(0, pages), kv_quant, dtype)
    renumbered = torch.arange(pages.numel(), device=block_table.device, dtype=block_table.dtype).view(table.shape)
    return k.contiguous(), v.contiguous(), renumbered.contiguous()


def _forced_prefill_profile():
    """``FT_QSA_PREFILL_PROFILE=block_n,splits,warps,stages``: one tile profile for the prefill
    shapes (more than 512 programs), tried first and alone, for tuning on devices far from
    the GB300 the built-in profiles were chosen on (a 64 KiB-shared-memory Turing part lands
    on BLOCK_N=32 by the ladder, which may not be the best tile it can run).

    A malformed value is ignored with one warning: this runs inside the first prefill, and an
    exception there would fail a request rather than the start."""
    v = os.environ.get("FT_QSA_PREFILL_PROFILE")
    if not v:
        return None
    try:
        n, splits, warps, stages = (int(x) for x in v.split(","))
        if n < 16 or n & (n - 1) or splits < 1 or warps not in (1, 2, 4, 8, 16) or stages < 1:
            raise ValueError(v)
    except ValueError:
        if v not in _BAD_FORCED:
            _BAD_FORCED.add(v)
            logger.warning_rank0(
                f"FT_QSA_PREFILL_PROFILE={v!r} ignored: expected block_n,splits,warps,stages "
                "(block_n a power of two >= 16, warps a power of two <= 16)"
            )
        return None
    return n, splits, warps, stages


def _profile_ladder(key, block_n: int, target_splits: int, partial_warps: int, forced=None):
    """The tuned profile first, then progressively cheaper ones."""
    if key in _ACCEPTED:
        yield _ACCEPTED[key]
        return
    if forced is not None:
        yield forced
    # A refused tuned tile goes to the narrow decode-tuned tile (16 columns, four warps) first,
    # then to the half tile with four warps as well: on a 64 KiB-shared-memory part (Turing,
    # where BLOCK_N=64 never fits) the old order accepted (32, 2 stages, 2 warps), and (16, 2
    # stages, 4 warps) prefills 41 % faster there; (32, 4 warps) is 31 % faster than the same
    # tile with 2 warps. The half tile with the tuned warp count stays as the last resort, so
    # no profile the old order could accept is lost. Parts where the tuned tile fits never
    # reach the step-downs.
    steps = ((block_n, partial_warps), (16, 4), (block_n // 2, 4), (block_n // 2, partial_warps))
    seen = set()
    for width, warps in steps:
        if width < 16 or width > block_n or (width, warps) in seen:
            continue
        seen.add((width, warps))
        for stages in (2, 1):
            yield width, target_splits, warps, stages


def _note_refusal(key, block_n, target_splits, warps, stages, exc) -> None:
    seen = (key, block_n, warps, stages)
    if seen in _REFUSED:
        return
    _REFUSED.add(seen)
    logger.warning_rank0(
        f"qsa_sparse: BLOCK_N={block_n} num_warps={warps} num_stages={stages} does not fit this device's "
        f"shared memory ({exc}); stepping the tile down"
    )


def _remember(key, block_n, target_splits, warps, stages) -> None:
    if key in _ACCEPTED:
        return
    _ACCEPTED[key] = (block_n, target_splits, warps, stages)
    tuned_block_n = key[-2]
    if (block_n, stages) != (tuned_block_n, 2):
        logger.info_rank0(
            f"qsa_sparse: BLOCK_N={block_n} num_stages={stages} num_warps={warps} for "
            f"{key[2]} heads x {key[3]} dim, top-k {key[5]}, QBITS={key[1]} "
            f"(tuned profile was BLOCK_N={tuned_block_n} num_stages=2)"
        )


@triton.jit
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    # Kai's block scales (QBITS > 0) or upstream's row scales (KV_FMT != "none"); never both
    k_scale_ptr,
    v_scale_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    positions_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_ks_block,
    stride_ks_token,
    stride_ks_head,
    stride_vs_block,
    stride_vs_token,
    stride_vs_head,
    stride_k_scale,
    stride_v_scale,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    QBITS: tl.constexpr,
    QBLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_FMT: tl.constexpr,
    USE_PDL: tl.constexpr,
    BOUNDED: tl.constexpr,
    F16_KV: tl.constexpr,
) -> None:
    # row * stride can overflow int32 for large row counts.
    row = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )

    if F16_KV:
        query = query.to(tl.float16)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

    # Dynamic bounds avoid padded main-loop iterations for uneven splits; BOUNDED trims to each row's live prefix.
    if BOUNDED:
        live_cols = tl.minimum(tl.maximum(tl.load(positions_ptr + row), 0) + 1, TOPK)
        live_tiles = (live_cols + BLOCK_N - 1) // BLOCK_N
        split_tile_start = split_id * live_tiles // NUM_SPLITS
        split_tile_end = (split_id + 1) * live_tiles // NUM_SPLITS
    else:
        split_tile_start = split_id * NUM_TILES // NUM_SPLITS
        split_tile_end = (split_id + 1) * NUM_TILES // NUM_SPLITS
    for tile in range(split_tile_start, split_tile_end):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request.to(tl.int64) * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        if QBITS != 0:
            # Code bytes: 8-bit is one per element, 4-bit packs a pair low nibble first.
            byte_off = dim_offsets // 2 if QBITS == 4 else dim_offsets
            scale_off = dim_offsets // QBLOCK
            nib_hi = (dim_offsets % 2) == 1
            row_k = (
                safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
            )
            row_ks = (
                safe_page[None, :] * stride_ks_block
                + page_offset[None, :] * stride_ks_token
                + kv_head * stride_ks_head
            )
            keys = _dequant_tile(
                k_cache_ptr,
                row_k + byte_off[:, None],
                k_scale_ptr,
                row_ks + scale_off[:, None],
                nib_hi[:, None],
                valid[None, :],
                QBITS,
            ).to(query.dtype)
            row_v = (
                safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
            )
            row_vs = (
                safe_page[:, None] * stride_vs_block
                + page_offset[:, None] * stride_vs_token
                + kv_head * stride_vs_head
            )
            values = _dequant_tile(
                v_cache_ptr,
                row_v + byte_off[None, :],
                v_scale_ptr,
                row_vs + scale_off[None, :],
                nib_hi[None, :],
                valid[:, None],
                QBITS,
            ).to(query.dtype)
        # bf16 loads directly: through kv_tile the 64-row tile is scheduled differently and its register use changes
        elif KV_FMT == "none":
            keys = tl.load(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
            )
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
        elif KV_FMT == "nvfp4":
            slot_rows = (safe_page * PAGE_SIZE + page_offset)[:, None]
            keys = tl.trans(
                kv_tile_fp4(
                    k_cache_ptr + (safe_page * stride_k_block + page_offset * stride_k_token)[:, None] + kv_head * stride_k_head,
                    k_scale_ptr + slot_rows * stride_k_scale + kv_head * (HEAD_DIM // 16),
                    valid,
                    HEAD_DIM,
                )
            )
            values = kv_tile_fp4(
                v_cache_ptr + (safe_page * stride_v_block + page_offset * stride_v_token)[:, None] + kv_head * stride_v_head,
                v_scale_ptr + slot_rows * stride_v_scale + kv_head * (HEAD_DIM // 16),
                valid,
                HEAD_DIM,
            )
        elif F16_KV:
            keys = _kv_tile_gfx11_f16(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                valid[None, :],
            )
            values = _kv_tile_gfx11_f16(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                valid[:, None],
            )
        else:
            keys = kv_tile(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                valid[None, :],
                KV_FMT,
            )
            values = kv_tile(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                valid[:, None],
                KV_FMT,
            )
        # Kai's block formats are already scaled in the tile: KV_FMT is "none" there and these are ones
        scale_rows = safe_page * PAGE_SIZE + page_offset
        key_scales = kv_row_scale(k_scale_ptr + scale_rows * stride_k_scale + kv_head, valid, KV_FMT, F16_KV)
        value_scales = kv_row_scale(v_scale_ptr + scale_rows * stride_v_scale + kv_head, valid, KV_FMT, F16_KV)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16.
        scores *= softmax_scale_log2
        scores = tl.where(valid[None, :], scores * key_scales[None, :], -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            (probabilities * value_scales[None, :]).to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        tl.store(
            partial_output_ptr
            + (
                (split_id.to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS
                + first_head
                + head_offsets[:, None]
            )
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr
            + (split_id.to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS
            + first_head
            + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    stride_output_row,
    stride_output_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    USE_PDL: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    lse = tl.load(
        partial_lse_ptr + (split_offsets.to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    partial_output = tl.load(
        partial_output_ptr
        + ((split_offsets[:, None].to(tl.int64) * num_rows + row) * NUM_QUERY_HEADS + head)
        * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    kv_quant=None,
    kv_format: KVFormat = NONE,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run sparse GQA directly over paged K/V caches.

    --kv-cache-dtype has two families here, at most one of them on. Kai's q8_0 / q4_0
    (``kv_quant``): the caches hold block-quantized codes and ``k_scales``/``v_scales`` their
    fp16 block scales; the tiles are dequantized inside the kernel, except for prefill shapes
    (off Hopper and datacenter Blackwell), whose pages are dequantized into a 16-bit copy first
    (``_dequantized_pages``). Upstream's per-token-head formats (``kv_format``): 8-bit rows with
    one scale per token and head in ``k_scale``/``v_scale``. Only the paged K/V is quantized --
    the compressed index slab, the pending ring and the scratch rows stay 16-bit, because they
    decide *which* blocks get read and an error there changes the selection rather than
    blurring a value.
    """

    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if positions is not None and (
        positions.dtype != torch.int32
        or positions.shape != (q.shape[0],)
        or positions.stride(0) != 1
    ):
        raise ValueError("QSA positions must be one contiguous int32 value per query row")
    if logical_indices.shape[1] <= 0:
        raise ValueError("QSA sparse attention requires a positive selection width")
    head_dim = q.shape[2]
    if kv_quant is None:
        if k_cache.shape[3] != kv_format.elem_dim(q.shape[2]) or q.shape[1] % k_cache.shape[2]:
            raise ValueError("QSA sparse attention requires valid grouped-query heads")
        if not kv_format.quantized:
            assert q.dtype == k_cache.dtype == v_cache.dtype
    else:
        assert not kv_format.quantized, "--kv-cache-dtype names one format"
        if k_scales is None or v_scales is None:
            raise ValueError("QSA sparse attention got a quantized slab without scales")
        if k_cache.shape[3] != kv_quant.code_bytes_per_row(head_dim):
            raise ValueError("QSA code slab does not match the head_dim it claims")
        if q.shape[1] % k_cache.shape[2]:
            raise ValueError("QSA sparse attention requires valid grouped-query heads")
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    # upstream's row scales; Kai's block scales go in below, after the prefill dequant may drop them
    k_scale_arg, v_scale_arg, stride_k_scale, stride_v_scale = (q, q, 0, 0)
    if kv_quant is None:
        k_scale_arg, v_scale_arg, stride_k_scale, stride_v_scale = kv_scale_args(
            kv_format, k_cache, v_cache, k_scale, v_scale, q, shape=(k_cache.shape[0] * k_cache.shape[1], k_cache.shape[2])
        )
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.stride(2) == 1 and k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1
    if out is None:
        out = torch.empty_like(q)
    assert out.shape == q.shape and out.dtype == q.dtype and out.stride(2) == 1
    if not q.shape[0]:
        return out

    if kv_quant is not None and q.shape[0] * k_cache.shape[2] > 512 and _dequant_prefill_on():
        dense = _dequantized_pages(
            k_cache, v_cache, k_scales, v_scales, logical_indices, block_table, kv_quant, q.dtype, head_dim
        )
        if dense is not None:
            k_cache, v_cache, block_table = dense
            k_scales = v_scales = kv_quant = None

    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    base_programs = q.shape[0] * k_cache.shape[2]
    small_profile_limit = 8 if block_m <= 8 else 4

    # Tuned on GB300 for the Qwen-Air TP1, TP2, and TP4 attention shapes.
    # Narrow tiles favor decode; wide tiles improve throughput for prefill.
    if base_programs <= small_profile_limit:
        block_n, target_splits, partial_warps = 16, 64, 4
    elif base_programs < 32:
        block_n, target_splits, partial_warps = 16, 32, 4
    elif base_programs <= 256:
        block_n, target_splits, partial_warps = 64, 8, 2
    elif base_programs <= 512:
        block_n, target_splits, partial_warps = 64, 4, 2
    else:
        block_n, target_splits, partial_warps = 64, 1, 2

    # These tiles were tuned for the GB300's 228KB LDS; AMD parts have less and it varies by arch
    # (e.g. 64KB/CU on RDNA gfx11/gfx12), so k+v staging can overflow. Query the device's actual
    # shared-memory limit rather than assuming a fixed size, and shrink the KV tile only when it
    # doesn't fit -- so a larger-LDS arch keeps the wide tile. ROCm-gated so the NVIDIA tiles stay
    # byte-identical (a small NV part could report a 48KB default and would otherwise clamp).
    if torch.version.hip is not None:
        _props = torch.cuda.get_device_properties(q.device)
        _lds_budget = getattr(_props, "shared_memory_per_block", 64 * 1024) or 64 * 1024
        _kv_bytes = q.element_size()
        while block_n > 16 and 2 * block_n * q.shape[2] * _kv_bytes + 2048 > _lds_budget:
            block_n //= 2

    if kv_format.quantized:
        # wider tiles spill registers once upstream's decode arms are in (sm_80 to sm_120)
        block_n = 16

    # ...and GB300 has 227 KiB of shared memory per block. A 3060 has 99, and the prefill
    # profile above wants more than that for some shapes: Triton refuses the launch with
    # OutOfResources before it touches the GPU, which killed Qwen3.8-Flash-Next on two of
    # them on the first request (the boot itself was clean, and the decode profile -- the
    # narrow tile -- captures and replays fine, so nothing looks wrong until someone asks a
    # question). The tuned profile cannot be the only one on offer.
    #
    # So: try it, and on a refusal step down and try again. The refusal is raised while
    # loading the compiled module, so nothing has run and a retry is safe. Step-downs are
    # remembered per (device, shape, profile) -- a decode step calls this once per layer, and
    # paying an exception each time would cost more than the tile ever saved.
    key = (
        q.device.index,
        kv_quant.bits if kv_quant is not None else (kv_format.name if kv_format.quantized else 0),
        q.shape[1],
        q.shape[2],
        k_cache.shape[1],
        logical_indices.shape[1],
        block_m,
        block_n,
        target_splits,
    )
    forced = _forced_prefill_profile() if base_programs > 512 else None
    f16_kv = _use_gfx11_f16_reader(kv_format)
    pdl = pdl_enabled()
    # upstream #1022: trim each row's split tiles to its live prefix of the selection
    positions_arg = positions if positions is not None else token_to_req
    for block_n, target_splits, partial_warps, num_stages in _profile_ladder(
        key, block_n, target_splits, partial_warps, forced
    ):
        num_tiles = triton.cdiv(logical_indices.shape[1], block_n)
        # Avoid empty splits when the selection width is smaller than the profile.
        max_useful_splits = 1 << (num_tiles.bit_length() - 1)
        num_splits = min(max_useful_splits, target_splits)

        # Split=1 writes output directly and compiles out all workspace accesses.
        if num_splits == 1:
            partial_output = out
            partial_lse = out
        else:
            # FP32 partials preserve accuracy when merging independently normalized
            # splits.
            partial_output = torch.empty(
                (num_splits, *q.shape), dtype=torch.float32, device=q.device
            )
            partial_lse = torch.empty(
                (num_splits, q.shape[0], q.shape[1]),
                dtype=torch.float32,
                device=q.device,
            )

        partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
        try:
            _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](
                q,
                k_cache,
                v_cache,
                # Kai's block scales, or upstream's row scales (a placeholder when neither is on)
                k_scales if k_scales is not None else k_scale_arg,
                v_scales if v_scales is not None else v_scale_arg,
                logical_indices,
                block_table,
                token_to_req,
                positions_arg,
                partial_output,
                partial_lse,
                out,
                q.stride(0),
                q.stride(1),
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                v_cache.stride(0),
                v_cache.stride(1),
                v_cache.stride(2),
                k_scales.stride(0) if k_scales is not None else 0,
                k_scales.stride(1) if k_scales is not None else 0,
                k_scales.stride(2) if k_scales is not None else 0,
                v_scales.stride(0) if v_scales is not None else 0,
                v_scales.stride(1) if v_scales is not None else 0,
                v_scales.stride(2) if v_scales is not None else 0,
                stride_k_scale,
                stride_v_scale,
                logical_indices.stride(0),
                block_table.stride(0),
                out.stride(0),
                out.stride(1),
                q.shape[0],
                k_cache.shape[0],
                block_table.shape[0],
                QBITS=0 if kv_quant is None else kv_quant.bits,
                QBLOCK=1 if kv_quant is None else kv_quant.block,
                TOPK=logical_indices.shape[1],
                PAGE_SIZE=k_cache.shape[1],
                PAGE_TABLE_WIDTH=block_table.shape[1],
                GROUP_SIZE=group_size,
                HEAD_DIM=q.shape[2],
                NUM_QUERY_HEADS=q.shape[1],
                NUM_SPLITS=num_splits,
                NUM_TILES=num_tiles,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                KV_FMT=kv_format.name,
                USE_PDL=pdl,
                BOUNDED=positions is not None,
                F16_KV=f16_kv,
                num_warps=partial_warps,
                # the pipeliner cannot predicate the gfx11 tile's asm pin
                num_stages=1 if f16_kv else num_stages,
                **({"launch_pdl": True} if pdl else {}),
            )
        except _OUT_OF_RESOURCES as exc:
            # Nothing has run: Triton raises this from _init_handles, while it loads the
            # compiled module, so the next profile starts from the same state -- except for
            # the driver error the refused load leaves in this thread's slot. Left there it
            # surfaces later and elsewhere: a tensor destructor rethrowing it as
            # "terminate called after throwing c10::AcceleratorError" killed a whole pytest
            # process two files after the refusal.
            clear_cuda_error()
            _note_refusal(key, block_n, target_splits, partial_warps, num_stages, exc)
            continue
        _remember(key, block_n, target_splits, partial_warps, num_stages)
        break
    else:
        raise RuntimeError(
            "qsa_sparse: no tile profile fits this device's shared memory "
            f"(tried {_LADDER_DESC})"
        )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        out.stride(0),
        out.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        USE_PDL=pdl,
        num_warps=2,
        num_stages=1,
        **({"launch_pdl": True} if pdl else {}),
    )
    return out


__all__ = ["qsa_sparse_paged_attention"]
