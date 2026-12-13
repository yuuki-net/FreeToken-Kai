"""Qwen3.8-Flash-Next decoder stack (text-only).

The residual state is ``R [T, hc_count*hidden]`` end to end: the embedding is repeated over the
``hc_count`` streams, every layer mixes them down to one ``[T, hidden]`` block input and injects
its output back, and the top-level mixer collapses them once before ``lm_head``. There is no
input/post layernorm and no final ``model.norm`` -- the hyper-connection norms are the only ones.

Layer contract: ``forward(R [T, hc*hidden], batch, pending) -> (R, (y, s))``. Each combine is
left to the next mix, which applies it with its own norm (``layer.combine`` applies the last one)::

    R  = R + ple(R, batch)                 # zero-based layer 1 only, after the pending combine
    R, x, s = attn_hc.mix(R, pending);  y = (GDN | QSA)(x)
    R, x, s = mlp_hc.mix(R, (y, s));    y = MoE(x)
    return R, (y, s)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple

import torch
from freetoken.core import get_global_ctx
from freetoken.distributed import get_parallel, try_get_pp_info
from freetoken.layers import (
    BaseOP,
    Fp8VocabParallelEmbedding,
    HostEmbedding,
    LinearReplicated,
    OPList,
    ParallelLMHead,
    VocabParallelEmbedding,
)
from freetoken.models.blocks import BaseLLMModel
from freetoken.models.mtp_quant import draft_head_config
from freetoken.models.pipeline import RemoteLayer as _RemoteLayer
from freetoken.models.prefill_pieces import plan_prefill_pieces
from freetoken.utils import nvtx_annotate

from .attention import Qwen4ExpAttention
from .config import PLE_NGRAM_STATE
from .hc import GatedResidual, GroupedPlusOneRMSNorm
from .moe import Qwen4ExpMoE
from .ple import PLELayer
from freetoken.mm import restore_placeholder
from freetoken.models.blocks import embed_input_ids
from freetoken.models.qwen3_vl.vision import Qwen3VLVisionModel, QwenVLVisionMixin

if TYPE_CHECKING:
    from freetoken.core import Batch
    from freetoken.models.blocks import FeatureSink
    from freetoken.models.config import ModelConfig


def build_linear_mixer(config: ModelConfig, layer_id: int, prefix: str) -> BaseOP:
    """GDN mixer of a linear_attention layer (Qwen3.5's GDN with a configurable output gate)."""
    from freetoken.layers.linear_attn import GatedDeltaNet

    g = config.linear_attention_group()
    return GatedDeltaNet(
        hidden_size=config.hidden_size,
        num_k_heads=g.num_key_heads,
        num_v_heads=g.num_value_heads,
        head_k_dim=g.key_head_dim,
        head_v_dim=g.value_head_dim,
        conv_kernel_size=g.conv_kernel_dim,
        rms_norm_eps=config.rms_norm_eps,
        layer_id=layer_id,
        output_gate=g.output_gate,
        quant_config=config.quant,
        prefix=prefix,
        out_heads_tiled=config.qwen4_args.gdn_out_heads_tiled,
    )


def _take(pending):
    """Kai: ``pending`` handed over in a one-item list (emptied here), or as is."""
    return pending.pop() if isinstance(pending, list) else pending


class Qwen4ExpDecoderLayer(BaseOP):
    """One decoder layer over the hyper-connection streams (see the module docstring for the flow)."""

    def __init__(
        self, config: ModelConfig, layer_id: int, moe_layer_offset: int = 0, *, prefix: str = ""
    ) -> None:
        self._layer_id = layer_id
        self._tp = get_parallel().tp
        self._is_linear = config.is_linear_layer(layer_id)
        if self._is_linear:
            self.linear_attn = build_linear_mixer(config, layer_id, f"{prefix}.linear_attn")
        else:
            self.self_attn = Qwen4ExpAttention(config, layer_id, prefix=f"{prefix}.self_attn")
        # the offload cache indexes MoE layers rank-locally under the pipeline engine
        self.mlp = Qwen4ExpMoE(config, layer_id - moe_layer_offset, prefix=f"{prefix}.mlp")
        self.attn_hyper_connection = GatedResidual(config, prefix=f"{prefix}.attn_hyper_connection")
        self.mlp_hyper_connection = GatedResidual(config, prefix=f"{prefix}.mlp_hyper_connection")
        self.ple = (
            PLELayer(config, layer_id, prefix=f"{prefix}.ple") if layer_id in config.qwen4_args.ple_layer_ids else None
        )

    def forward_pieces(
        self,
        hidden: torch.Tensor,
        batch: Batch,
        pieces,
        ctx,
        features: FeatureSink | None = None,
        pending: Tuple[torch.Tensor, torch.Tensor] | None = None,
        own: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """forward() with the sequence mixer over consecutive pieces of the chunk and everything
        else -- PLE, both hyper-connection mix/combine, the MoE -- over all of it
        (models/prefill_pieces.py). PLE reads the chunk's own n-gram context and the
        hyper-connections are per token, so only the mixer sees a piece at a time. Same
        contract as forward(): returns the residual and the MoE combine the next mix applies."""
        pending = _take(pending)
        if self.ple is not None:
            # Kai: the combine and the PLE sum write into a residual of the layer's own. Out of place, the caller's
            # residual stayed beside the combined one through the PLE forward: one residual per token more prefill
            # transient than before #1017, which --prefill-chunk-budget turned into a narrower chunk
            if pending is not None:
                hidden = self.attn_hyper_connection.combine(hidden, *pending, inplace=own)
                pending = None
                own = True
            ple = self.ple.forward(hidden, batch)
            hidden = hidden.add_(ple) if own else hidden + ple
            del ple
            own = True
        hidden, block_input, inject = self.attn_hyper_connection.mix(hidden, pending, inplace=own)
        own = own or pending is not None  # a combine made a residual of this layer's own
        pending = None  # applied: the layer before's MoE output is not kept through this layer
        if features is not None:
            features.layer_output(self._layer_id - 1, block_input)
        outs = []
        for start, end, piece in pieces:
            x = block_input[start:end]
            with ctx.piece_batch(piece):
                outs.append(
                    self.linear_attn.forward(x) if self._is_linear else self.self_attn.forward(x, piece)
                )
        hidden, block_input, inject = self.mlp_hyper_connection.mix(hidden, (torch.cat(outs), inject), inplace=own)
        output = self.mlp.forward(block_input) if self._tp.size > 1 else self.mlp.forward_parts(block_input)
        return hidden, (output, inject)

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self,
        hidden: torch.Tensor,
        batch: Batch,
        features: FeatureSink | None = None,
        pending: Tuple[torch.Tensor, torch.Tensor] | None = None,
        own: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Return the residual and this layer's MoE ``(y, s)`` combine, which the next mix applies; ``pending`` is the one of the layer before.

        ``features`` takes this layer's attention mix as the tap of the layer before. ``own`` (Kai): the caller has no
        further use for ``hidden``, so the combines may write into it (``HyperConnection.mix``'s ``inplace``). ``pending``
        may come as a one-item list, which the layer empties, so that the caller holds no reference to it.
        """
        pending = _take(pending)
        if self.ple is not None:
            # Kai: the combine and the PLE sum write into a residual of the layer's own. Out of place, the caller's
            # residual stayed beside the combined one through the PLE forward: one residual per token more prefill
            # transient than before #1017, which --prefill-chunk-budget turned into a narrower chunk
            if pending is not None:
                hidden = self.attn_hyper_connection.combine(hidden, *pending, inplace=own)
                pending = None
                own = True
            ple = self.ple.forward(hidden, batch)
            hidden = hidden.add_(ple) if own else hidden + ple
            del ple
            own = True
        hidden, block_input, inject = self.attn_hyper_connection.mix(hidden, pending, inplace=own)
        own = own or pending is not None  # a combine made a residual of this layer's own
        pending = None  # applied: the layer before's MoE output is not kept through this layer
        if features is not None:
            features.layer_output(self._layer_id - 1, block_input)
        if self._is_linear:
            block_output = self.linear_attn.forward(block_input)
        else:
            block_output = self.self_attn.forward(block_input, batch)
        hidden, block_input, inject = self.mlp_hyper_connection.mix(hidden, (block_output, inject), inplace=own)
        output = self.mlp.forward(block_input) if self._tp.size > 1 else self.mlp.forward_parts(block_input)
        return hidden, (output, inject)

    def combine(self, hidden: torch.Tensor, pending: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Apply the MoE combine that ``forward`` returns."""
        return self.mlp_hyper_connection.combine(hidden, *pending)


class Qwen4ExpMTP(BaseOP):
    """The checkpoint's MTP draft head (``mtp.*``): one more decoder layer over the target's
    residual streams. Per token, with ``R [T, hc*hidden]`` the target's final-layer residual
    (BEFORE its stream mixer) and ``t_next`` the token that follows::

        R_i' = fc_hidden(norm_h(R)_i) + fc_embedding(norm_e(embed(t_next)))   # every stream i
        R''  = layer(R')            # full-attention QSA layer + MoE, own KV / index slab
        h    = mixer.mix(R'')       # [T, hidden]  ->  shared lm_head  ->  logits of t_next+1

    (the llama.cpp NextN graph: grouped per-stream rmsnorm on the wide residual, the two fc's
    fused into one block projection, the head's own hyper-connection mixer as output norm).
    Multi-step drafting feeds ``R''`` back as the next step's residual."""

    def __init__(self, config: ModelConfig, layer_id: int, moe_layer_offset: int, own_embedding: bool) -> None:
        args = config.qwen4_args
        self.hc_count = args.hc_count
        self.hidden_size = config.hidden_size
        self.layer_id = layer_id
        hidden = config.hidden_size
        self.pre_fc_norm_hidden = GroupedPlusOneRMSNorm(self.hc_count * hidden, config.rms_norm_eps, self.hc_count)
        self.pre_fc_norm_embedding = GroupedPlusOneRMSNorm(hidden, config.rms_norm_eps, 1)
        # bf16, or per-row fp8 under --dense-quant fp8 (quantized at load like every projection)
        self.fc_hidden = LinearReplicated(
            hidden, hidden, has_bias=False, quant_config=config.quant, prefix="mtp.fc_hidden"
        )
        self.fc_embedding = LinearReplicated(
            hidden, hidden, has_bias=False, quant_config=config.quant, prefix="mtp.fc_embedding"
        )
        head_config = draft_head_config(config, dense_from_model=True)
        self.layers = OPList([
            Qwen4ExpDecoderLayer(
                head_config, layer_id, moe_layer_offset=moe_layer_offset, prefix="mtp.layers.0"
            )
        ])
        self.hyper_connection_mixer = GatedResidual(
            config, use_combine=False, prefix="mtp.hyper_connection_mixer"
        )
        # the head shares the target's embedding; a pipeline rank without the embedding table
        # carries its own copy (mtp.embed_tokens, duplicated by the loader) in pinned host
        # memory, gathered by the GPU in place (so the head's graphs can embed too) and the
        # VRAM goes to KV pages instead. The copy stays bf16 under --dense-quant fp8.
        self.embed_tokens = HostEmbedding(config.vocab_size, hidden) if own_embedding else None
        self._embed_ref = None  # the target's embedding when shared (not a state-dict child)
        self._image_token_id = config.image_token_id

    def forward(self, residual: torch.Tensor, next_ids: torch.Tensor, batch: Batch) -> torch.Tensor:
        """``residual [T, hc*hidden]`` + ``next_ids [T]`` -> the head's own residual ``[T, hc*hidden]``
        (its KV / expert routing use ``batch``'s positions and metadata)."""
        emb = self.embed_tokens if self.embed_tokens is not None else self._embed_ref
        assert emb is not None, "MTP head has no embedding table"
        t = residual.shape[0]
        rn = self.pre_fc_norm_hidden.forward(residual)
        fh = self.fc_hidden.forward(rn.reshape(t * self.hc_count, self.hidden_size))
        fh = fh.reshape(t, self.hc_count * self.hidden_size)
        if self._image_token_id is not None:
            # an image row's successor id is a content pad id past the vocab: the head embeds
            # the placeholder token there, as the PLE hash does
            next_ids = restore_placeholder(next_ids, self._image_token_id)
        e = self.pre_fc_norm_embedding.forward(emb.forward(next_ids).to(residual.dtype))
        fe = self.fc_embedding.forward(e)
        r = fh + fe.repeat(1, self.hc_count)
        pieces = getattr(batch, "prefill_pieces", None)
        layer = self.layers.op_list[0]
        if pieces is not None and pieces[-1][1] == t:
            return layer.combine(*layer.forward_pieces(r, batch, pieces, get_global_ctx()))
        return layer.combine(*layer.forward(r, batch))

    def mix(self, residual: torch.Tensor) -> torch.Tensor:
        """Collapse the head's residual streams into the lm_head input ``[T, hidden]``."""
        return self.hyper_connection_mixer.mix(residual)[1]

    def to_head(self, h: torch.Tensor) -> torch.Tensor:
        """The engine's common draft-head seam: the head output -> the lm_head input."""
        return self.mix(h)


class Qwen4ExpModel(BaseOP):
    """The decoder stack, or under the pipeline engine (``--parallel pp``) this rank's slice
    of it: layers ``[start, end)`` with the embedding on the first rank and the stream mixer
    on the last; the other layers are ``_RemoteLayer`` placeholders."""

    def __init__(self, config: ModelConfig, *, prefix: str = "model") -> None:
        self.hc_count = config.qwen4_args.hc_count
        self.tap_via_attn_mix = config.qwen4_args.dflash_tap_via_attn_mix
        pp = try_get_pp_info()
        start, end = (0, config.num_layers) if pp is None else (pp.start, pp.end)
        self._pp_first = start == 0
        self._pp_last = end == config.num_layers
        # the checkpoint's quant config reaches the plain table only (a GGUF embedding is quantized);
        # the host and fp8 tables of this fork keep their own storage
        embed_kwargs = {}
        if getattr(config, "embed_host", False):
            # --host-embedding: the table stays in pinned host memory (in the model dtype, not
            # --dense-quant's fp8) and the GPU gathers the looked-up rows in place. Frees the
            # table's VRAM -- 0.6 GiB of it under --dense-quant fp8 on Flash-Next -- for the expert cache
            # and KV, for 1.3 GB of pinned RAM (guides/23 §7).
            assert not config.tie_word_embeddings, "host embedding needs an untied lm_head"
            embed_cls = HostEmbedding
        elif getattr(config, "embed_quant", "none") == "fp8_pertensor":
            embed_cls = Fp8VocabParallelEmbedding
        else:
            embed_cls = VocabParallelEmbedding
            embed_kwargs = dict(quant_config=config.quant, prefix=f"{prefix}.embed_tokens")
        self.embed_tokens = (
            embed_cls(num_embeddings=config.vocab_size, embedding_dim=config.hidden_size, **embed_kwargs)
            if self._pp_first
            else None
        )
        self.layers = OPList(
            [
                Qwen4ExpDecoderLayer(
                    config, layer_id, moe_layer_offset=start,
                    prefix=f"{prefix}.layers.{layer_id}",
                )
                if start <= layer_id < end
                else _RemoteLayer()
                for layer_id in range(config.num_layers)
            ]
        )
        self.hyper_connection_mixer = (
            GatedResidual(
                config, use_combine=False, prefix=f"{prefix}.hyper_connection_mixer"
            )
            if self._pp_last
            else None
        )
        # Kai's --spec-mtp head reads the final residual (set by Qwen4ExpForCausalLM)
        self.keep_residual = False
        # Indices, not layer objects: the offload-cache walk (iter_offload_moe_layers) visits
        # every tuple on the model, so a second reference would attach each MoE layer twice.
        self._local_ids = tuple(range(start, end))
        # plain tuple (not an OP child), so it never shows up in the state dict
        self._ple = tuple(
            self.layers.op_list[i].ple for i in self._local_ids if self.layers.op_list[i].ple is not None
        )

    @property
    def pp_first(self) -> bool:
        return self._pp_first

    @property
    def pp_last(self) -> bool:
        return self._pp_last

    @property
    def ple_layers(self) -> List[PLELayer]:
        """The PLE layers in decoder order -- the seam the loader attaches table backends to."""
        return list(self._ple)

    def forward(
        self, input_ids: torch.Tensor, batch: Batch, hidden_in: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``hidden_in`` is the residual stream ``[T, hc_count*hidden]`` received from the
        previous pipeline rank (required on non-first ranks); a non-last rank returns the
        stream it hands on instead of the mixed ``[T, hidden]`` head input."""
        if self._pp_first:
            # only the embedding rank sees input embeddings, so only it places image soft tokens
            hidden = embed_input_ids(self.embed_tokens, input_ids, batch)
            hidden = hidden.repeat(1, self.hc_count)
        else:
            assert hidden_in is not None, "non-first pipeline rank needs the received residual stream"
            hidden = hidden_in
        meta = None
        if self._ple:
            from .ple import build_ple_metadata, commit_ngram_context

            meta = build_ple_metadata(batch, self._ple[0].args, input_ids.device)
            for ple in self._ple:  # gather the pinned-host PLE rows while the early layers run
                ple.start_prefetch(batch, meta)
        layers = self.layers.op_list
        ctx = get_global_ctx()
        dbg = ctx.debug_layer_outs
        # --prefill-mixer-pieces (models/prefill_pieces.py). Pipeline ranks included: a piece
        # never leaves the rank, and what crosses to the next rank is the whole chunk's stream.
        pieces = None
        if ctx.prefill_mixer_pieces >= 2:
            pieces = plan_prefill_pieces(
                batch, ctx.prefill_mixer_pieces, ctx.attn_backend, hidden.device, ctx.linear_state_pool
            )
        # upstream's drafts (--speculative-algorithm) read chosen layers' outputs; one process only
        features = getattr(batch, "features", None)
        wanted = features.wanted_layers if features is not None else ()
        if self.tap_via_attn_mix:
            assert len(layers) - 1 not in wanted, "the last layer has no next layer to tap"
        # each layer leaves its MoE combine to the next layer's mix (upstream #1017): ``pending``
        pending = None
        # Kai: a layer may write the residual it is handed (``own``) once it is the one the layer before returned; not
        # the rank's input (the embedding, a received stream) and not one handed to a draft's features
        own = False
        for i in self._local_ids:
            layer = layers[i]
            tap = features if self.tap_via_attn_mix and i - 1 in wanted else None
            # handed over in a list the layer empties: the loop holds no reference while the layer runs
            handed, pending = [pending], None
            if pieces is not None:
                hidden, pending = layer.forward_pieces(hidden, batch, pieces, ctx, tap, handed, own=own)
            else:
                hidden, pending = layer.forward(hidden, batch, tap, handed, own=own)
            own = True
            if i in wanted and not self.tap_via_attn_mix:
                hidden, pending = layer.combine(hidden, pending), None
                features.layer_output(i, hidden, num_streams=self.hc_count)
                own = False
            if dbg is not None:
                if pending is not None:
                    hidden, pending = layer.combine(hidden, pending), None
                dbg.append((i, hidden.detach().clone()))
        if meta is not None and meta.is_verify:
            # upstream's verify batch (--speculative-algorithm): the commit rolls the context by
            # the accepted rows only. Kai's --spec-mtp window is not a verify batch; it commits
            # here and rewrites the context after acceptance (spec_rollback).
            ctx.linear_state_pool.verify_handler(PLE_NGRAM_STATE).stash(meta)
        elif meta is not None:
            # single writer: the layers only read the context, so a second PLE layer's
            # prefetch sees the un-rolled window
            commit_ngram_context(meta, getattr(batch, "fla_metadata", None))
        last = layers[self._local_ids[-1]]
        if pending is not None and (not self._pp_last or self.keep_residual or features is not None):
            # the stream that crosses to the next pipeline rank, the --spec-mtp head's input and
            # a draft's features are the residual with the last combine applied
            hidden, pending = last.combine(hidden, pending), None
        if not self._pp_last:
            return hidden
        # the MTP draft head reads the final residual streams (before the mixer)
        self._last_residual = hidden
        if features is not None:
            # a draft reads the residual streams before the final mix
            features.final_hidden(hidden)
        return self.hyper_connection_mixer.mix(hidden, pending)[1]


class Qwen4ExpForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig) -> None:
        self._config = config
        self.model = Qwen4ExpModel(config)
        # the residual stream crossing a pipeline boundary is [T, hc_count * hidden] in the
        # model dtype (the engine builds the model under torch_dtype(config.dtype))
        self.pp_hidden_width = config.qwen4_args.hc_count * config.hidden_size
        self._pp_hidden_dtype = torch.get_default_dtype()
        # --spec-mtp: the draft head rides the last pipeline rank as layer mtp_layer_id
        self.mtp = None
        mtp_id = getattr(config, "mtp_layer_id", None)
        if mtp_id is not None and self.model.pp_last:
            pp = try_get_pp_info()
            start = 0 if pp is None else pp.start
            self.mtp = Qwen4ExpMTP(
                config, mtp_id, moe_layer_offset=start,
                own_embedding=self.model.embed_tokens is None,
            )
            if self.model.embed_tokens is not None:
                self.mtp._embed_ref = self.model.embed_tokens
            self.model.keep_residual = True
        if not self.model.pp_last:
            self.lm_head = None
        else:
            assert not (config.tie_word_embeddings and self.model.embed_tokens is None), (
                "tied embeddings need the embedding and the head on the same pipeline rank"
            )
            self.lm_head = ParallelLMHead(
                num_embeddings=config.vocab_size,
                embedding_dim=config.hidden_size,
                tie_word_embeddings=config.tie_word_embeddings,
                tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
                quant_config=config.quant,
                prefix="lm_head",
            )
        super().__init__()

    def load_host_tables(self, engine_config) -> int:
        """Attach the PLE n-gram table (pinned checkpoint bank, or zeros for dummy weights); returns the pinned host bytes the engine reserves from its pin budget."""
        ple_layers = self.model.ple_layers
        if not ple_layers:
            return 0
        from .ple import PinnedUVATable, ZeroTable, derive_ngram_hash_constants

        if getattr(engine_config, "use_dummy_weight", False):
            # Dummy fill leaves the int64 hash buffers garbage (a zero vocab size divides by
            # zero in the hash), so re-derive the real constants and read a zero table.
            for ple in ple_layers:
                args = ple.args
                mult, sizes, offsets = derive_ngram_hash_constants(
                    vocab_size=self._config.vocab_size,
                    ngram_size=args.ngram_size,
                    num_ngram_heads=args.num_ngram_heads,
                    ngram_vocab_size_base=args.ngram_vocab_size_base,
                    ple_layer_index=ple.ple_index,
                )
                emb = ple.ple_embedding
                emb.layer_multipliers.copy_(torch.tensor(mult, dtype=torch.int64))
                emb.ngram_heads_vocab_sizes.copy_(torch.tensor(sizes, dtype=torch.int64))
                emb.ngram_heads_offsets.copy_(torch.tensor(offsets, dtype=torch.int64))
                emb.attach_table(ZeroTable(offsets[-1] + sizes[-1], args.ngram_head_dim))
            return 0

        if engine_config.ple_backend == "disk":
            from .ple_disk import DiskRowTable, resolve_row_source

            # one WAIT node per captured graph: the flag protocol supports a single consume
            assert len(ple_layers) == 1, "disk PLE backend expects exactly one PLE layer"
            emb, args = ple_layers[0].ple_embedding, ple_layers[0].args
            # hash with the state-dict-loaded constants, the same source the pinned path reads
            constants = {
                "num_ngram_heads": args.num_ngram_heads,
                "layer_multipliers": emb.layer_multipliers.tolist(),
                "per_head_vocab_sizes": emb.ngram_heads_vocab_sizes.tolist(),
                "per_head_offsets": emb.ngram_heads_offsets.tolist(),
                "eos_token_id": args.ngram_boundary_token_id,
                "image_token_id": args.image_token_id,
            }
            rows = engine_config.decode_rows_per_req
            disk_table = DiskRowTable(
                resolve_row_source(engine_config.model_path),
                constants,
                # verify graphs stop at max_running_req requests, decode graphs at cuda_graph_max_bs
                max_graph_rows=engine_config.max_running_req * rows if rows > 1 else max(256, engine_config.cuda_graph_max_bs or 0),
                # an eager decode or verify step stages max_running_req * rows tokens, which can exceed a prefill chunk
                max_eager_tokens=max(engine_config.max_extend_tokens, engine_config.max_running_req * rows),
            )
            self._ple_table = disk_table
            for ple in ple_layers:
                ple.ple_embedding.attach_table(disk_table)
            # engine enters this around every dispatch; the graph itself never waits on the disk
            self.forward_host_ctx = disk_table.forward_host_ctx
            return 0

        from .weight import load_ple_table

        table = load_ple_table(engine_config.model_path, self._config.qwen4_args)
        self._ple_table = table  # owns the pinned HostBank; keep it alive
        for ple in ple_layers:
            ple.ple_embedding.attach_table(
                PinnedUVATable(table.bank.tensor, float(table.weight_scale))
            )
        return table.bank.nbytes

    @property
    def host_resident_prefixes(self) -> tuple[str, ...]:
        """State-dict key prefixes the engine materializes in pinned host memory instead of
        on the device: the input embedding table under --host-embedding, and the draft head's
        own embedding copy on a rank without the table."""
        prefixes = []
        if getattr(self.model.embed_tokens, "host_resident", False):
            prefixes.append("model.embed_tokens.")
        mtp = self.mtp
        if mtp is not None and getattr(mtp.embed_tokens, "host_resident", False):
            prefixes.append("mtp.embed_tokens.")
        return tuple(prefixes)

    def remap_loaded_weight(
        self, name: str, tensor: torch.Tensor, model_state: dict
    ) -> list[tuple[str, torch.Tensor]]:
        """Loader seam (engine._load_weight_state_dict): the reader fuses the GDN projections
        into one ``in_proj`` (qkv | z | b | a); the fp8 GDN keeps qkv|z quantized and b|a bf16
        as two buffers, so split the rows the way the model declares them."""
        if name.endswith(".linear_attn.in_proj.weight") and name not in model_state:
            base = name[: -len("in_proj.weight")]
            qkvz, ba = base + "in_proj_qkvz.weight", base + "in_proj_ba.weight"
            if qkvz in model_state and ba in model_state:
                n = model_state[qkvz].shape[0]
                assert n + model_state[ba].shape[0] == tensor.shape[0], (name, tensor.shape)
                return [(qkvz, tensor[:n]), (ba, tensor[n:])]
        if name == "model.embed_tokens.weight" and "mtp.embed_tokens.weight" in model_state:
            # a pipeline rank that holds the draft head but not the embedding gets its own copy
            return [(name, tensor), ("mtp.embed_tokens.weight", tensor)]
        return [(name, tensor)]

    @property
    def last_hidden(self) -> torch.Tensor:
        """The draft head's input from the last (eager) forward: the final-layer residual
        streams ``[T, hc*hidden]`` (head-owning rank)."""
        return self.model._last_residual

    # --pp-prefill-group plans a deferred chunk's mixer pieces as the forward would
    pp_prefill_pieces = True

    def prefill_group_next_token(self, hidden: torch.Tensor) -> int:
        """The target's greedy token after a grouped chunk's last row, from its final residual
        streams (the draft head's successor id where the next prompt token is not known yet)."""
        x = self.model.hyper_connection_mixer.mix(hidden[-1:])[1]
        return int(self.lm_head.logits(x).argmax(dim=-1).item())

    def set_last_hidden(self, hidden: torch.Tensor) -> None:
        """Point the draft head's input at a grouped prefill chunk's final residual streams."""
        self.model._last_residual = hidden

    def forward_prefill_group(self, chunks) -> list:
        """--pp-prefill-group (engine/prefill_group.py): this rank's layers over several prefill
        chunks of one request, layer by layer -- every chunk through a layer before the next
        layer, each under its own batch and with the pieces planned when it was deferred.
        Returns each chunk's final residual streams (the draft head's input). The last of two
        pipeline ranks only: no embedding, no PLE, and no chunk of a group needs logits."""
        m = self.model
        assert not m.pp_first and not m._ple, "a grouped prefill runs on the last pipeline rank"
        ctx = get_global_ctx()
        layers = m.layers.op_list
        hiddens = [c.hidden for c in chunks]
        pendings = [None] * len(chunks)
        # one staged expert layer serves every chunk of the group, so the offload cache must not
        # clear its staging buffers at each chunk's last layer; it clears them once, after the group
        cache = getattr(ctx, "moe_offload_cache", None)
        if cache is not None:
            cache.prefill_group_open = True
        try:
            for i in m._local_ids:
                for k, c in enumerate(chunks):
                    ctx.prefill_group_continuation = k > 0
                    with ctx.forward_batch(c.batch):
                        handed, pendings[k] = [pendings[k]], None
                        if c.pieces is not None:
                            hiddens[k], pendings[k] = layers[i].forward_pieces(
                                hiddens[k], c.batch, c.pieces, ctx, None, handed, own=i != m._local_ids[0]
                            )
                        else:
                            hiddens[k], pendings[k] = layers[i].forward(
                                hiddens[k], c.batch, None, handed, own=i != m._local_ids[0]
                            )
            last = layers[m._local_ids[-1]]
            hiddens = [h if p is None else last.combine(h, p) for h, p in zip(hiddens, pendings)]
        finally:
            ctx.prefill_group_continuation = False
            if cache is not None:
                cache.prefill_group_open = False
                cache.release_prefill_staging()
        return hiddens

    def spec_rollback(self, batch: Batch, accepted: int, ctx) -> None:
        """Roll this rank's per-request state back to the first ``accepted`` rows of the verify
        window: GDN recurrent + conv states (from the layers' stashes) and the PLE n-gram
        context (from the host-side ids)."""
        from freetoken.engine.spec import restore_gdn_stashes

        restore_gdn_stashes(ctx.spec_stash, accepted)
        ctx.spec_stash = []
        if self.model._ple:
            from freetoken.engine.spec import ngram_context_after

            from .ple import _state_slot, rewrite_ngram_context

            req = batch.reqs[0]
            args = self._config.qwen4_args
            ctx_len = args.ngram_size - 1
            # only the tail can enter the context: converting the whole id list (a 25k-token
            # prompt) to Python every window was a visible slice of the rollback
            tail = req.input_ids[-(ctx_len + 1):].tolist()
            ids = ngram_context_after(tail, req.spec_drafts, accepted, ctx_len, args.ngram_boundary_token_id)
            rewrite_ngram_context(_state_slot(req), ids)

    def forward(self) -> torch.Tensor:
        ctx = get_global_ctx()
        batch = ctx.batch
        hidden_in = None
        if not self.model.pp_first:
            hidden_in = ctx.pp_hidden_in
            if hidden_in is None:
                # warmup / probe forwards run without a peer: feed a zero stream of the right shape
                hidden_in = torch.zeros(
                    (batch.input_ids.numel(), self.pp_hidden_width),
                    dtype=self._pp_hidden_dtype,
                    device=batch.input_ids.device,
                )
        out = self.model.forward(batch.input_ids, batch, hidden_in)
        if not self.model.pp_last:
            return out  # the residual stream for the next pipeline rank
        # the model hands its pre-mix streams to batch.features itself
        return self.lm_head.forward(out, export_hidden=False)


class Qwen4ExpForConditionalGeneration(QwenVLVisionMixin, Qwen4ExpForCausalLM):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        if config.is_multimodal:
            assert not config.vision_config.deepstack_visual_indexes, "Qwen3.8 consumes no DeepStack features"
            self.visual = Qwen3VLVisionModel(config.vision_config, quant_config=config.quant, prefix="visual")


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpModel",
    "build_linear_mixer",
]
