"""DFlashProposer: drafts one block of k tokens per step with a DFlash 2 draft over the target's tapped layer outputs.

The draft's context rows live in a per-table-row K/V ring (positions ``p % R``) that the prefill and every verify extend from the target's features; on a hybrid target the same rows also go to a window on the GDN slots, so a prefix-cache hit restores them and the ring is rebuilt from the window.

Kai: a target without GDN has no slots that the prefix cache restores, so there the window is keyed by table row and its contents are saved to host RAM by token prefix (:class:`~freetoken.spec.dflash.saved.SavedContexts`); a prefix hit no saved context matches drafts from an empty context and only loses acceptance.
Under ``--pp-size`` the draft runs on the last rank and :class:`DFlashRelay` stands in for it on the others: the tapped outputs of their layers travel with the residual stream.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List

import torch

from freetoken.attention.linear import gdn_slot
from freetoken.engine.sample import make_device_tensor
from freetoken.kernel.triton.dflash import ring_attention_workspace
from freetoken.models.gguf.reader import is_gguf_path
from freetoken.spec.dflash.saved import SavedContexts
from freetoken.spec.dflash.window import DFlashWindow
from freetoken.spec.proposer import DraftContext, Proposer, SpecProposal, check_draft_path
from freetoken.utils import cached_load_hf_config, init_logger

if TYPE_CHECKING:
    from freetoken.core import Batch, Req
    from freetoken.models.config import SlotStateSpec
    from freetoken.models.dflash import DFlashDraftConfig

logger = init_logger(__name__)


def _write_tap(dst: torch.Tensor, col: int, x: torch.Tensor, residual: torch.Tensor | None, num_streams: int, hidden: int) -> None:
    """Column block ``col`` of ``dst`` takes the rows of ``x`` (plus ``residual`` when given), averaged over their ``num_streams`` residual streams."""
    assert x.shape[1] == num_streams * hidden, f"a tapped layer gave {x.shape[1]} columns, expected {num_streams} x {hidden}"
    out = dst[: x.shape[0], col * hidden : (col + 1) * hidden]
    if num_streams > 1:
        x = x if residual is None else x + residual
        out.copy_(x.view(x.shape[0], num_streams, hidden).float().mean(1))
    elif residual is None:
        out.copy_(x)
    else:
        torch.add(x, residual, out=out)


class DFlashPrefillSink:
    """The tapped layers' outputs of each request's last ``m`` chunk rows, side by side in one feature block; ``spans`` holds each request's (cached_len, device_len, m) when the batch was formed."""

    def __init__(self, taps: tuple[int, ...], rows_idx: torch.Tensor, aux: torch.Tensor, hidden: int, spans: List[tuple[int, int, int]]) -> None:
        self.wanted_layers = frozenset(taps)
        self.cols = {layer: j for j, layer in enumerate(taps)}
        self.rows_idx, self.aux, self.hidden, self.spans = rows_idx, aux, hidden, spans
        self.got: set[int] = set()

    def final_hidden(self, x: torch.Tensor) -> None:
        pass

    def layer_output(self, layer_id: int, x: torch.Tensor, residual: torch.Tensor | None = None, num_streams: int = 1) -> None:
        self.got.add(layer_id)
        kept = None if residual is None else residual.index_select(0, self.rows_idx)
        _write_tap(self.aux, self.cols[layer_id], x.index_select(0, self.rows_idx), kept, num_streams, self.hidden)


class DFlashVerifySink:
    """Every verify row's tapped outputs into the persistent feature buffer, so a captured verify graph writes it too."""

    def __init__(self, taps: tuple[int, ...], buffer: torch.Tensor, hidden: int) -> None:
        self.wanted_layers = frozenset(taps)
        self.cols = {layer: j for j, layer in enumerate(taps)}
        self.buffer, self.hidden = buffer, hidden

    def final_hidden(self, x: torch.Tensor) -> None:
        pass

    def layer_output(self, layer_id: int, x: torch.Tensor, residual: torch.Tensor | None = None, num_streams: int = 1) -> None:
        _write_tap(self.buffer, self.cols[layer_id], x, residual, num_streams, self.hidden)


def _draft_entry(config) -> tuple[str, str]:
    """(module, class name) of the target family's DFlash draft."""
    drafts = dict(config.model_spec.spec_drafts)
    if "dflash" not in drafts:
        raise ValueError(f"DFlash is not supported for {config.hf_config.architectures[0]} yet")
    module, name = drafts["dflash"].split(":")
    return module, name


def _config_has_gdn(config) -> bool:
    return config.model_config.linear_attention_group() is not None


def _own_window(config) -> bool:
    """The context window is keyed by table row and saved by token prefix: a target without GDN slots whose prefix cache can hit."""
    return not _config_has_gdn(config) and config.cache_type != "naive"


class DFlashTaps:
    """The feature side of a DFlash draft, shared by the draft and by the pipeline ranks before it: which rows of the tapped layers a batch keeps, and which of them cross a rank boundary."""

    def _init_taps(self, config, c: DFlashDraftConfig) -> None:
        self.taps, self.hidden, self.block = c.target_layer_ids, c.hidden_size, self.k + 1
        self.ring_len = DFlashWindow.length(c.window, self.block)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = config.dtype
        self._prefill_sink: DFlashPrefillSink | None = None
        self.aux_buf = None
        # with the window on GDN slots every tracked chunk end is a snapshot; elsewhere only the prompt's last rows are ever read
        self._tail_only = not _config_has_gdn(config)
        start, end = getattr(config, "pp_layer_range", None) or (0, config.model_config.num_layers)
        # tap columns the earlier ranks filled, and those filled once this rank is done
        self._cols_in = [j for j, layer in enumerate(self.taps) if layer < start]
        self._cols_out = [j for j, layer in enumerate(self.taps) if layer < end]

    def _make_aux(self, device: torch.device) -> torch.Tensor:
        return torch.zeros(self.config.max_running_req * self.block, len(self.taps) * self.hidden, dtype=self.dtype, device=device)

    @staticmethod
    def aux_bytes(config, c: DFlashDraftConfig) -> int:
        """The verify's feature buffer, and under --pp-size the block of a prompt's last rows that crosses the ranks."""
        width = len(c.target_layer_ids) * c.hidden_size * config.dtype.itemsize
        block = config.speculative_num_steps + 1
        rows = config.max_running_req * block
        if getattr(config, "is_pp", False):
            rows += DFlashWindow.length(c.window, block)
        return rows * width

    def feature_sink(self, batch: Batch) -> DFlashPrefillSink | DFlashVerifySink:
        if batch.phase == "verify":
            return DFlashVerifySink(self.taps, self.aux_buf, self.hidden)
        # a later block reads at most the ring's length of rows behind it
        idx, spans, off = [], [], 0
        for req in batch.reqs:
            s, e = req.cached_len, req.device_len
            m = min(e - s, self.ring_len)
            if self._tail_only:
                m = max(0, min(m, e - (req.prompt_len - self.ring_len)))
            idx.extend(range(off + e - s - m, off + e - s))
            spans.append((s, e, m))
            off += e - s
        aux = torch.empty(len(idx), len(self.taps) * self.hidden, dtype=self.dtype, device=self.device)
        self._prefill_sink = DFlashPrefillSink(self.taps, make_device_tensor(idx, torch.int64, self.device), aux, self.hidden, spans)
        return self._prefill_sink

    def _features(self, batch: Batch) -> torch.Tensor:
        """``[rows, taps, hidden]`` view of the batch's feature block, padding rows left out."""
        aux = self.aux_buf[: batch.size * self.block] if batch.phase == "verify" else self._prefill_sink.aux
        return aux.view(aux.shape[0], len(self.taps), self.hidden)

    def outgoing_features(self, batch: Batch) -> torch.Tensor | None:
        rows = self._features(batch)
        if batch.phase != "verify":
            self._prefill_sink = None
        if not self._cols_out or not rows.shape[0]:
            return None
        return rows[:, self._cols_out].flatten(1)

    def incoming_features(self, batch: Batch) -> tuple[int, int] | None:
        rows = self._features(batch).shape[0]
        return (rows, len(self._cols_in) * self.hidden) if self._cols_in and rows else None

    def take_features(self, batch: Batch, features: torch.Tensor) -> None:
        rows = self._features(batch)
        rows[:, self._cols_in] = features.view(rows.shape[0], len(self._cols_in), self.hidden)


class DFlashRelay(DFlashTaps, Proposer):
    """Kai: the draft's stand-in on the pipeline ranks before the last; it holds the feature buffer of its layers and no draft."""

    @classmethod
    def budget(cls, config) -> tuple[int, int]:
        return cls.aux_bytes(config, DFlashProposer._draft_config(config)), 0

    def __init__(self, config, target_model) -> None:
        super().__init__(config, target_model)
        self._init_taps(config, DFlashProposer._draft_config(config))
        logger.info(
            f"speculative decoding: this pipeline rank hands on the outputs of target layers "
            f"{[self.taps[j] for j in self._cols_out]}; the DFlash 2 draft runs on the last rank"
        )

    def attach(self, ctx: DraftContext) -> None:
        super().attach(ctx)
        self.aux_buf = self._make_aux(ctx.device)

    def detach(self, *, keep_kv: bool) -> None:
        self.aux_buf = None
        super().detach(keep_kv=keep_kv)


class DFlashProposer(DFlashTaps, Proposer):
    @classmethod
    def target_may_be_windowed(cls, config) -> bool:
        # the draft's context lives in its own ring and window; it reads nothing of the target's KV
        return True

    @classmethod
    def serves_pipeline(cls, config) -> bool:
        # the GDN window's snapshots are per rank and have not been worked out across ranks
        return not _config_has_gdn(config)

    @classmethod
    def relay_class(cls) -> type[Proposer]:
        return DFlashRelay

    @classmethod
    def num_steps(cls, config) -> tuple[int, int]:
        # one forward drafts [bonus, mask x k], and the draft is trained on blocks of block_size
        k = cls._draft_config(config).block_size - 1
        return k, k

    @classmethod
    def adjust_config(cls, config, override) -> None:
        super().adjust_config(config, override)
        if config.speculative_token_map:
            raise ValueError("--speculative-token-map only works with --speculative-algorithm mtp")
        module, name = _draft_entry(config)
        path = config.speculative_draft_model_path
        if not path:
            raise ValueError("--speculative-algorithm dflash needs --speculative-draft-model-path: a DFlash 2 draft checkpoint")
        check_draft_path(path)
        if not is_gguf_path(path):
            archs = list(getattr(cached_load_hf_config(path), "architectures", None) or [])
            if archs[:1] != [name]:
                raise ValueError(f"{path}: expected a {name} checkpoint, got architectures {archs}")
        draft, target, arch = cls._draft_config(config), config.model_config, config.hf_config.architectures[0]
        if max(draft.target_layer_ids) >= target.num_layers:
            raise ValueError(f"{path} reads target layers {list(draft.target_layer_ids)}, but {arch} has {target.num_layers} layers")
        if draft.num_target_layers is not None and draft.num_target_layers != target.num_layers:
            raise ValueError(f"{path} is a draft for a {draft.num_target_layers}-layer target, but {arch} has {target.num_layers} layers")
        if (draft.hidden_size, draft.vocab_size) != (target.hidden_size, target.vocab_size) or draft.mask_token_id >= target.vocab_size:
            raise ValueError(
                f"{path} (hidden {draft.hidden_size}, vocab {draft.vocab_size}, mask token {draft.mask_token_id}) does not fit "
                f"{arch} (hidden {target.hidden_size}, vocab {target.vocab_size})"
            )

    @classmethod
    def _draft_config(cls, config) -> DFlashDraftConfig:
        from freetoken.models.register import _load_attr

        module, _ = _draft_entry(config)
        path = config.speculative_draft_model_path
        if is_gguf_path(path):
            return _load_attr(module, "parse_gguf_config")(path)
        return _load_attr(module, "parse_config")(cached_load_hf_config(path))

    @classmethod
    def budget(cls, config) -> tuple[int, int]:
        c = cls._draft_config(config)
        block, rows, item = config.speculative_num_steps + 1, config.max_running_req + 1, config.dtype.itemsize
        ring_len = DFlashWindow.length(c.window, block)
        kv = 2 * c.num_layers * rows * ring_len * c.num_kv_heads * c.head_dim * item
        scratch = sum(t.nbytes for t in ring_attention_workspace(rows, block, c.num_heads, c.num_kv_heads, c.head_dim, ring_len, torch.device("meta")))
        aux = cls.aux_bytes(config, c)
        # the window keyed by table row; the one on GDN slots is counted with the slots
        window = rows * ring_len * c.hidden_size * item if _own_window(config) else 0
        # the rope table is sized by the page table at attach; max_seq_len bounds its width
        rope = config.max_seq_len * c.head_dim * 4
        return kv + scratch + aux + window + rope, 0

    @classmethod
    def slot_states(cls, config) -> tuple[SlotStateSpec, ...]:
        # naive GDN keeps no snapshots, so nothing is ever restored
        if config.cache_type != "hybrid_radix":
            return ()
        c = cls._draft_config(config)
        return DFlashWindow.slot_specs(DFlashWindow.length(c.window, config.speculative_num_steps + 1), c.hidden_size)

    def __init__(self, config, target_model) -> None:
        from freetoken.models.register import _load_attr

        super().__init__(config, target_model)
        module, name = _draft_entry(config)
        path = config.speculative_draft_model_path
        self.draft_config = c = self._draft_config(config)
        self._init_taps(config, c)
        self.draft = _load_attr(module, name).load(c, target_model, path, self.device, self.dtype)
        self._seen: Dict[int, int] = {}  # table row -> uid of the request whose chunks its ring holds
        self.dflash_ring = self.window = None
        self._saved = SavedContexts(c.window) if _own_window(config) else None
        self._complete: Dict[int, int] = {}  # table row -> uid of the request whose whole prompt its window holds
        self._graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        self._inject_graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        state = self.draft.state_dict()
        size = sum(t.nbytes for t in state.values()) / 2**20
        qwen4_args = getattr(config.model_config, "qwen4_args", None)
        if qwen4_args is None:
            tap = ""
        elif qwen4_args.dflash_tap_via_attn_mix:
            tap = " through the next layer's attention mix"
        else:
            tap = " averaged over the residual streams"
        logger.info(
            f"speculative decoding: DFlash 2 draft {path} resident ({size:.0f} MiB, {c.num_layers} layers, "
            f"{'causal' if c.causal else 'non-causal'} block attention, window {c.window}, block {self.block}, "
            f"top-{c.selector_top_k} selector, features of target layers {list(self.taps)}{tap})"
        )

    # ------------------------------------------------------------------ lifecycle

    def attach(self, ctx: DraftContext) -> None:
        super().attach(ctx)
        mr = self.config.max_running_req
        self.dflash_ring = self.draft.make_dflash_ring(mr + 1, self.block, self.ring_len, ctx.page_table.shape[1], ctx.device)
        states = ctx.slot_states
        if self._saved is not None:
            states = {DFlashWindow.NAME: torch.zeros(mr + 1, self.ring_len, self.hidden, dtype=self.dtype, device=ctx.device)}
        self.window = DFlashWindow(states, self.ring_len, self.hidden) if DFlashWindow.NAME in states else None
        self.aux_buf = self._make_aux(ctx.device)

    def detach(self, *, keep_kv: bool) -> None:
        # the ring is keyed by table row and position, not by KV slot, and a rebuild finds no request running
        self._graphs, self._inject_graphs = {}, {}
        self.dflash_ring = self.window = self.aux_buf = None
        self._seen.clear()
        self._complete.clear()
        super().detach(keep_kv=keep_kv)

    def release(self, req: Req) -> None:
        self._seen.pop(req.table_idx, None)
        # an aborted prompt leaves a window with holes; it is not worth keeping
        if self._complete.pop(req.table_idx, None) == req.uid:
            self._save_context(req, min(req.cached_len, req.input_ids.numel()))

    def _window_slot(self, req: Req) -> int:
        return req.table_idx if self._saved is not None else gdn_slot(req)

    def _save_context(self, req: Req, end: int) -> None:
        with torch.cuda.stream(self.ctx.stream):
            self._saved.save(req.input_ids[:end], self.window.tensor[req.table_idx])

    # ------------------------------------------------------------------ draft step

    def _draft(self, pending, starts, rows, temperature, greedy) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.draft.forward_block(pending, starts, rows, self.dflash_ring)
        # row 0 of each block is the pending token; rows 1..k predict the drafts
        pred = hidden.view(pending.shape[0], self.block, -1)[:, 1:]
        candidate_ids, unary_logits = self.draft.compute_candidates(pred)
        uniforms = torch.rand(pred.shape[:2], device=pred.device)
        tokens, q = self.draft.candidate_selector.sample_path(candidate_ids, unary_logits, pred, pending, temperature, greedy, uniforms)
        return tokens, candidate_ids, q

    def _inject(self, features: torch.Tensor, positions: torch.Tensor, rows: torch.Tensor, slots: torch.Tensor | None) -> None:
        """The context rows of ``features`` into the ring rows ``rows`` and the window slots ``slots`` at ``positions``."""
        ctx = self.draft.context_rows(features)
        self.draft.store_context(ctx, positions, rows, self.dflash_ring)
        if self.window is not None:
            self.window.write(ctx, positions, slots)

    def capture_graphs(self, bs_list: List[int], pool) -> None:
        """One graph per batch size for the draft step (block forward + selector) and one for the verify's context inject."""
        if not bs_list:
            return
        ctx, dev, k, top_k = self.ctx, self.ctx.device, self.k, self.draft_config.selector_top_k
        max_bs, dummy = max(bs_list), ctx.dummy_req.table_idx
        self._in = (
            torch.zeros(max_bs, dtype=torch.int64, device=dev),                 # bonus
            torch.zeros(max_bs, dtype=torch.int64, device=dev),                 # starts
            torch.full((max_bs,), dummy, dtype=torch.int64, device=dev),        # ring rows
            torch.ones(max_bs, dtype=torch.float32, device=dev),                # temperature
            torch.ones(max_bs, dtype=torch.bool, device=dev),                   # greedy
        )
        self._out = (
            torch.zeros(max_bs, k, dtype=torch.int64, device=dev),
            torch.zeros(max_bs, k, top_k, dtype=torch.int64, device=dev),
            torch.zeros(max_bs, k, top_k, dtype=torch.float32, device=dev),
        )
        n = max_bs * self.block
        self._inject_in = (
            torch.zeros(n, dtype=torch.int32, device=dev),                      # positions
            torch.full((n,), dummy, dtype=torch.int64, device=dev),             # ring rows
            torch.zeros(n, dtype=torch.int64, device=dev),                      # window slots
        )

        def draft(bs: int) -> None:
            for out, got in zip(self._out, self._draft(*(t[:bs] for t in self._in))):
                out[:bs].copy_(got)

        def inject(bs: int) -> None:
            n = bs * self.block
            self._inject(self.aux_buf[:n], *(t[:n] for t in self._inject_in))

        for bs in sorted(bs_list, reverse=True):
            for fn, graphs in ((draft, self._graphs), (inject, self._inject_graphs)):
                # outside the graph: triton compiles and the scratch is allocated here
                with torch.cuda.stream(ctx.stream):
                    fn(bs)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=ctx.stream):
                    fn(bs)
                if pool is None:
                    pool = graph.pool()
                graphs[bs] = graph
        logger.info_rank0(f"speculative decoding: DFlash draft graphs captured for bs {sorted(self._graphs)}")

    def propose(self, reqs: List[Req], rows: torch.Tensor, pending: torch.Tensor) -> SpecProposal:
        bs = len(reqs)
        greedy = [r.sampling_params.is_greedy for r in reqs]
        padded = next((b for b in sorted(self._graphs) if b >= bs), None)
        pad = (padded or bs) - bs
        pin = dict(pin_memory=True)
        starts = torch.tensor([r.cached_len for r in reqs] + [0] * pad, dtype=torch.int64, **pin)
        flags = torch.tensor(greedy + [True] * pad, dtype=torch.bool, **pin)
        temps = torch.tensor([1.0 if g else max(r.sampling_params.temperature, 1e-5) for r, g in zip(reqs, greedy)] + [1.0] * pad, dtype=torch.float32, **pin)
        if padded is None:
            to = lambda t: t.to(self.device, non_blocking=True)
            tokens, cand, q = self._draft(pending.to(torch.int64), to(starts), rows, to(temps), to(flags))
        else:
            bonus, g_starts, g_rows, g_temps, g_flags = self._in
            bonus[:bs].copy_(pending)
            g_rows[:bs].copy_(rows)
            if pad:
                # padded rows draft on the dummy ring row at position 0
                bonus[bs:padded].zero_()
                g_rows[bs:padded].fill_(self.ctx.dummy_req.table_idx)
            g_starts[:padded].copy_(starts, non_blocking=True)
            g_temps[:padded].copy_(temps, non_blocking=True)
            g_flags[:padded].copy_(flags, non_blocking=True)
            self._graphs[padded].replay()
            tokens, cand, q = (t[:bs] for t in self._out)
        return SpecProposal(tokens) if all(greedy) else SpecProposal(tokens, cand, q)

    # ------------------------------------------------------------------ target features

    def post_verify(self, batch: Batch, out: torch.Tensor, emitted: torch.Tensor) -> None:
        """Every verify row's context into the ring and the window; the rows past the accepted ones are overwritten by the next block before anything reads them."""
        padded, block = batch.padded_size, self.block
        n = padded * block
        rows = batch.active_table_idx.repeat_interleave(block)
        slots = None
        if self.window is not None:
            slots = make_device_tensor([self._window_slot(r) for r in batch.padded_reqs], torch.int64, self.device).repeat_interleave(block)
        graph = self._inject_graphs.get(padded)
        if graph is None:
            self._inject(self.aux_buf[:n], batch.positions[:n], rows, slots)
            return
        g_pos, g_rows, g_slots = self._inject_in
        g_pos[:n].copy_(batch.positions[:n])
        g_rows[:n].copy_(rows)
        if slots is not None:
            g_slots[:n].copy_(slots)
        graph.replay()

    def on_prefill(self, batch: Batch, next_tokens_gpu: torch.Tensor) -> None:
        """The chunk's context rows into the ring and the window; a prefix hit's first chunk first rebuilds the ring from the restored window, and a tracked request's window is copied to its snapshot slot."""
        sink, self._prefill_sink = self._prefill_sink, None
        got = sink.got | {self.taps[j] for j in self._cols_in}
        if got != sink.wanted_layers:
            raise RuntimeError(
                f"the target handed the draft the outputs of layers {sorted(got)}, not {sorted(sink.wanted_layers)}: "
                "its forward does not export every tapped layer to the feature sink"
            )
        window, W = self.window, self.draft_config.window
        pos, rows, slots, restore = [], [], [], []
        for req, (s, e, m) in zip(batch.reqs, sink.spans):
            row, first = req.table_idx, self._seen.get(req.table_idx) != req.uid
            self._seen[row] = req.uid
            # a first chunk past position 0 continues a restored snapshot; the prompt's own rows cover the first block's window only when at least W-1 of them follow
            if first and s > 0 and window is not None and req.prompt_len - s < W - 1:
                if self._saved is not None:
                    self._saved.load(req.input_ids[:s], window.tensor[row])
                restore.append((self._window_slot(req), max(0, s - W + 1), s, row))
            pos.extend(range(e - m, e))
            rows.extend([row] * m)
            slots.extend([self._window_slot(req)] * m)
        if not pos:
            return  # chunks that end before the rows any draft reads
        ctx = self.draft.context_rows(sink.aux)
        if restore:
            # before this chunk's rows: with a long chunk they take the same ring slots
            self.draft.store_context(
                torch.cat([window.read(slot, lo, hi - lo) for slot, lo, hi, _ in restore]),
                make_device_tensor([p for _, lo, hi, _ in restore for p in range(lo, hi)], torch.int32, self.device),
                make_device_tensor([row for _, lo, hi, row in restore for _ in range(lo, hi)], torch.int64, self.device),
                self.dflash_ring,
            )
        positions = make_device_tensor(pos, torch.int32, self.device)
        self.draft.store_context(ctx, positions, make_device_tensor(rows, torch.int64, self.device), self.dflash_ring)
        if window is None:
            return
        window.write(ctx, positions, make_device_tensor(slots, torch.int64, self.device))
        if self._saved is not None:
            for req, (_, e, _) in zip(batch.reqs, sink.spans):
                if e == req.prompt_len:
                    self._complete[req.table_idx] = req.uid
                    self._save_context(req, e)
            return
        fla = batch.fla_metadata
        if fla is not None and fla.track_dst is not None:
            # the snapshot at the tracked boundary b holds [b-W, b): inside the live window [e-R, e), since e - b <= R - W
            window.tensor[fla.track_dst] = window.tensor[fla.track_src]
