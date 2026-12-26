"""Muse-Glimmer with a DFlash 2 draft, whole and split by layers over two processes (``--pp-size 2``), served end to end on a tiny random checkpoint.

What must hold: the split hands the draft exactly the features one process gives it, the ranks commit the same tokens, speculation leaves the greedy output alone (up to bf16 near ties, which a verify row's differently shaped GEMMs can flip), and a follow-up prompt that hits the prefix cache finds the draft's context again. Random drafts are never accepted, so the runs verify drafts taken from the plain output with one of them wrong at a different place each step; the draft itself still runs every step and its proposals are compared.
Both ranks share one GPU here; the transport is gloo either way.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

V, H, LAYERS, WINDOW, BLOCK = 512, 256, 8, 16, 8
TAPS = [1, 3, 6]  # on both sides of the split, which is after layer 4

_SCRIPT = """
import json, sys, torch
rank, size, model, out, reference, kwargs = int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:6], json.loads(sys.argv[6])
import freetoken.llm.llm as L
from freetoken.core import SamplingParams
from freetoken.distributed import DistributedInfo
from freetoken.engine import engine as E, sample as S
from freetoken.engine.config import EngineConfig
from freetoken.scheduler import SchedulerConfig
from freetoken.scheduler.prefill import ChunkedReq
from freetoken.mm.config import ENCODER_KINDS, MultimodalConfig
from freetoken.spec.dflash import proposer as D
from freetoken.spec.dflash.saved import SavedContexts

L.DistributedInfo = lambda *_: DistributedInfo(rank, size)
import freetoken.gpu_select as G
bind = G.bind_assigned_gpu
G.bind_assigned_gpu = lambda _rank, *a, **k: bind(0, *a, **k)  # both ranks on the one card
for cls in (EngineConfig, SchedulerConfig):
    cls.distributed_addr = property(lambda self: f"file://{out}.store")
ref = json.load(open(reference))["outputs"] if reference != "-" else None
round_no, step = 0, 0
feats, proposals, covered, top2, cur, resumed = [], [], [], {}, {}, {}

real_propose = D.DFlashProposer.propose

def propose(self, reqs, rows, pending):
    global step
    real = real_propose(self, reqs, rows, pending)
    proposals.append(real.draft_token_ids.tolist())
    drafts = []
    for r in reqs:
        done = r.cached_len - r.prompt_len
        want = ref[round_no][r.uid][done + 1 : done + 1 + self.k]
        want += [0] * (self.k - len(want))
        wrong = step % (self.k + 1)
        if wrong < self.k:
            want[wrong] = (want[wrong] + 1) % 500
        drafts.append(want)
    step += 1
    return D.SpecProposal(torch.tensor(drafts, dtype=torch.int64, device=rows.device))

D.DFlashProposer.propose = propose
inner_verify, inner_prefill, load = D.DFlashProposer.post_verify, D.DFlashProposer.on_prefill, SavedContexts.load

def post_verify(self, batch, out, emitted):
    feats.append(self.aux_buf[: batch.size * self.block].cpu())
    inner_verify(self, batch, out, emitted)

def on_prefill(self, batch, tokens):
    feats.append(self._prefill_sink.aux.cpu())
    inner_prefill(self, batch, tokens)

def counting_load(self, tokens, dst):
    n = load(self, tokens, dst)
    covered.append([n, tokens.numel()])
    return n

D.DFlashProposer.post_verify, D.DFlashProposer.on_prefill, SavedContexts.load = post_verify, on_prefill, counting_load

forward_batch = E.Engine.forward_batch
def watched(self, batch, args):
    cur["batch"] = batch
    for q in batch.reqs:
        resumed.setdefault(f"{round_no}-{q.uid}", q.cached_len)
    return forward_batch(self, batch, args)
E.Engine.forward_batch = watched
sample = S.Sampler.sample
def sampled(self, logits, args):
    for r, v in zip(cur["batch"].reqs, logits.float().topk(2, dim=-1).values.tolist()):
        if not isinstance(r, ChunkedReq):
            top2[(round_no, r.uid, r.device_len - 1 - r.prompt_len)] = v
    return sample(self, logits, args)
S.Sampler.sample = sampled

if size > 1:
    kwargs.update(parallel="pp", pp_split=(5,))
llm = L.LLM(model_path=model, attention_backend="triton", max_running_req=2, num_page_override=1024, max_extend_tokens=48,
            mm=MultimodalConfig(disabled_encoders=frozenset(ENCODER_KINDS)), **kwargs)
g = torch.Generator().manual_seed(1)
prompts = [torch.randint(0, 500, (n,), generator=g).tolist() for n in (130, 37)]
params = [SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True) for n in (40, 29)]
outputs = [[r["token_ids"] for r in llm.generate(prompts, params)]]
# the follow-ups: the first prompt again with its whole plain answer and new text, then without the answer, as when a template drops the reasoning
answer = (ref[0] if ref else outputs[0])[0]
for kept in (answer, []):
    round_no += 1
    tail = torch.randint(0, 500, (9,), generator=g).tolist()
    outputs.append([r["token_ids"] for r in llm.generate([prompts[0] + kept + tail], params[:1])])
torch.save({"feats": feats, "proposals": proposals}, f"{out}.{rank}.pt")
json.dump({"outputs": outputs, "top2": [[*k, *v] for k, v in top2.items()], "covered": covered, "steps": step, "resumed": resumed,
           "graphs": llm.engine.graph_runner.graph_bs_list, "cache": llm.config.cache_type}, open(f"{out}.{rank}.json", "w"))
"""


def _checkpoint(path) -> str:
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models

    path.mkdir()
    pattern = (["sliding_attention"] * 3 + ["full_attention"]) * (LAYERS // 4)
    config = {
        "architectures": ["MuseGlimmerForConditionalGeneration"], "model_type": "muse_glimmer", "image_token_id": 500,
        "text_config": {
            "hidden_size": H, "intermediate_size": 512, "num_hidden_layers": LAYERS, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 64, "vocab_size": V, "max_position_embeddings": 1024,
            "hidden_activation": "silu", "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
            "final_logit_softcapping": 20.0, "output_multiplier": 0.196, "sliding_window": WINDOW,
            "tie_word_embeddings": False, "layer_types": pattern,
            "layer_rope_theta": [500000.0 if t == "sliding_attention" else 0.0 for t in pattern],
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "model_type": "muse_glimmer_text",
        },
    }
    (path / "config.json").write_text(json.dumps(config))
    Tokenizer(models.WordLevel({f"t{i}": i for i in range(V)}, unk_token="t0")).save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "t511", "unk_token": "t0", "chat_template": "{{ messages }}"}))
    g = torch.Generator().manual_seed(0)

    def mat(*shape):
        return (torch.randn(*shape, generator=g) * shape[-1] ** -0.5).to(torch.bfloat16)

    p = "model.language_model."
    w = {p + "embed_tokens.weight": mat(V, H), p + "norm.weight": torch.ones(H, dtype=torch.bfloat16),
         # a head this large keeps bf16 near ties rare
         "lm_head.weight": 40 * mat(V, H)}
    for i in range(LAYERS):
        a = f"{p}layers.{i}."
        w |= {a + "self_attn.q_proj.weight": mat(256, H), a + "self_attn.k_proj.weight": mat(128, H),
              a + "self_attn.v_proj.weight": mat(128, H), a + "self_attn.gate_proj.weight": mat(256, H),
              a + "self_attn.o_proj.weight": mat(H, 256), a + "mlp.gate_proj.weight": mat(512, H),
              a + "mlp.up_proj.weight": mat(512, H), a + "mlp.down_proj.weight": mat(H, 512)}
        for norm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            w[f"{a}{norm}.weight"] = torch.zeros(H, dtype=torch.bfloat16)
    save_file(w, str(path / "model.safetensors"))
    return str(path)


def _draft(path) -> str:
    from safetensors.torch import save_file

    path.mkdir()
    layers, kv, rank = 2, 128, 8
    (path / "config.json").write_text(json.dumps({
        "architectures": ["DFlash2DraftModel"], "model_type": "muse_glimmer_assistant", "is_causal": False, "hidden_size": H,
        "num_hidden_layers": layers, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "intermediate_size": 512,
        "hidden_act": "silu", "rms_norm_eps": 1e-5, "vocab_size": V, "num_target_layers": LAYERS,
        "layer_types": ["sliding_attention"] * layers, "sliding_window": WINDOW, "max_position_embeddings": 1024,
        "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
        "dflash_config": {"block_size": BLOCK, "conv_kernel_size": 2, "conv_group_size": 16, "mask_token_id": 510,
                          "selector_rank": rank, "selector_top_k": 4, "target_layer_ids": TAPS},
    }))
    shapes = {"fc.weight": (H, len(TAPS) * H), "hidden_norm.weight": (H,), "norm.weight": (H,),
              "candidate_selector.hidden_projection.weight": (rank, H),
              "candidate_selector.predecessor_codebook": (V, rank), "candidate_selector.successor_codebook": (V, rank)}
    for i in range(layers):
        p = f"layers.{i}"
        shapes |= {f"{p}.self_attn.q_proj.weight": (256, H), f"{p}.self_attn.k_proj.weight": (kv, H),
                   f"{p}.self_attn.v_proj.weight": (kv, H), f"{p}.self_attn.o_proj.weight": (H, 256),
                   f"{p}.self_attn.q_norm.weight": (64,), f"{p}.self_attn.k_norm.weight": (64,),
                   f"{p}.mlp.gate_proj.weight": (512, H), f"{p}.mlp.up_proj.weight": (512, H), f"{p}.mlp.down_proj.weight": (H, 512),
                   f"{p}.input_layernorm.weight": (H,), f"{p}.post_attention_layernorm.weight": (H,)}
        for conv in ("attention_conv", "mlp_conv"):
            shapes |= {f"{p}.{conv}.base_kernel": (2, 2, H), f"{p}.{conv}.kernel_projection.weight": (4 * H // 16, H)}
    g = torch.Generator().manual_seed(3)
    w = {}
    for name, shape in shapes.items():
        t = torch.randn(*shape, generator=g)
        w[name] = (t * shape[-1] ** -0.5 if len(shape) > 1 else 1 + 0.1 * t).to(torch.bfloat16)
    save_file(w, str(path / "model.safetensors"))
    return str(path)


def _start(size: int, model: str, out: str, reference: str, **kwargs) -> list[subprocess.Popen]:
    return [
        subprocess.Popen([sys.executable, "-c", _SCRIPT, str(rank), str(size), model, out, reference, json.dumps(kwargs)],
                         stdout=subprocess.DEVNULL, stderr=open(f"{out}.{rank}.err", "w"), env=dict(os.environ))
        for rank in range(size)
    ]


def _finish(procs: list[subprocess.Popen], out: str) -> list[dict]:
    deadline = time.monotonic() + 400
    try:
        # a rank that failed leaves its peer waiting for it
        while any(p.poll() is None for p in procs) and not any(p.poll() for p in procs) and time.monotonic() < deadline:
            time.sleep(0.2)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        codes = [p.wait() for p in procs]
    errs = "\n".join(f"--- rank {r}\n" + open(f"{out}.{r}.err").read()[-3500:] for r in range(len(procs)))
    assert codes == [0] * len(procs), errs
    return [json.load(open(f"{out}.{r}.json")) for r in range(len(procs))]


@pytest.fixture(scope="module", params=[True, False], ids=["graphs", "eager"])
def runs(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("muse")
    model, draft = _checkpoint(root / "model"), _draft(root / "draft")
    common = {"cuda_graph_max_bs": 2 if request.param else 0}
    spec = {"speculative_algorithm": "dflash", "speculative_draft_model_path": draft}
    # the split runs also cover --embed-weights host, on ranks with and without an embedding table
    split = common | {"embed_weights": "host" if request.param else "gpu"}
    out = {name: str(root / name) for name in ("plain", "plain-pp", "spec", "spec-pp")}
    first = {"plain": _start(1, model, out["plain"], "-", **common), "plain-pp": _start(2, model, out["plain-pp"], "-", **split)}
    got = {name: _finish(procs, out[name]) for name, procs in first.items()}
    reference = out["plain"] + ".0.json"
    second = {"spec": _start(1, model, out["spec"], reference, **common, **spec),
              "spec-pp": _start(2, model, out["spec-pp"], reference, **split, **spec)}
    got |= {name: _finish(procs, out[name]) for name, procs in second.items()}
    got["tensors"] = {"spec": torch.load(out["spec"] + ".0.pt"), "spec-pp": torch.load(out["spec-pp"] + ".1.pt")}
    return got


def _assert_same_output(reference: dict, got: dict) -> None:
    gap = {(r, u, i): a - b for r, u, i, a, b in reference["top2"]}
    agreed = total = 0
    for r, (wants, gots) in enumerate(zip(reference["outputs"], got["outputs"], strict=True)):
        for u, (want, have) in enumerate(zip(wants, gots, strict=True)):
            assert len(have) == len(want)
            split = next((i for i, (a, b) in enumerate(zip(want, have)) if a != b), len(want))
            agreed, total = agreed + split, total + len(want)
            # bf16 steps are 1/16 at logits in [8, 16)
            assert split == len(want) or gap[(r, u, split)] <= 0.25, f"round {r} request {u} parts at {split}, top-2 gap {gap[(r, u, split)]}"
    assert agreed >= 0.5 * total


@pytest.mark.parametrize("name", ["plain-pp", "spec", "spec-pp"])
def test_output_is_the_plain_greedy_output(runs, name):
    _assert_same_output(runs["plain"][0], runs[name][0])


def test_the_ranks_commit_the_same_tokens(runs):
    for name in ("plain-pp", "spec-pp"):
        assert runs[name][0]["outputs"] == runs[name][1]["outputs"]


def test_the_split_gives_the_draft_the_same_features(runs):
    whole, split = runs["tensors"]["spec"], runs["tensors"]["spec-pp"]
    assert len(whole["feats"]) == len(split["feats"]) > 20
    for i, (a, b) in enumerate(zip(whole["feats"], split["feats"])):
        assert torch.equal(a, b), i
        if a.numel():
            assert all(col.abs().sum() > 0 for col in a.view(a.shape[0], len(TAPS), H).unbind(1)), i
    assert whole["proposals"] == split["proposals"]


def test_drafts_are_accepted_and_a_follow_up_finds_its_context(runs):
    tokens = sum(len(o) for r in runs["plain"][0]["outputs"] for o in r)
    for name, rank in (("spec", 0), ("spec-pp", 1)):
        run = runs[name][rank]
        assert run["cache"] == "swa_radix"
        assert run["steps"] < 0.6 * tokens
        # the target resumes where it does without a draft, and the draft finds every row its window reaches there
        assert run["resumed"] == runs["plain"][0]["resumed"] and run["resumed"]["1-0"] > 130, run["resumed"]
        starts = [s for s in run["resumed"].values() if s]
        assert run["covered"] == [[min(s, WINDOW - 1), s] for s in starts]


def test_saved_contexts_serve_the_common_prefix():
    from freetoken.spec.dflash.saved import SavedContexts

    R, width = 12, 3
    saved = SavedContexts(window=8, capacity=2)

    def rows(n, tag):  # position p at p % R, as the window writes them
        t = torch.full((R, width), -1.0)
        for p in range(n):
            t[p % R] = tag + p
        return t

    a = torch.arange(20)
    saved.save(a, rows(20, 100))
    b = torch.cat([a[:15], torch.tensor([99, 98])])
    out = torch.full((R, width), 7.0)
    # shares 15 tokens with ``a``, whose window starts at 13; the rest of the 7 rows before 17 is empty
    assert saved.load(b, out) == 2
    assert out[13 % R, 0] == 113 and out[14 % R, 0] == 114 and out.count_nonzero() == 2 * width
    saved.save(b, rows(17, 200))
    saved.save(b, rows(17, 300))
    assert saved.load(b, out) == 7 and out[16 % R, 0] == 316
    saved.save(torch.arange(5), rows(5, 400))  # evicts the least recently used one, ``a``
    assert saved.load(a, out) == 2
    assert saved.load(torch.tensor([1, 2, 3]), out) == 0 and not out.any()
