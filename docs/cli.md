# CLI reference

```
ft <command> [args]
```

| Command | Purpose |
|---|---|
| `ft serve` | Start the API server (OpenAI `/v1/*`, Anthropic `/v1/messages`, Responses) |
| `ft shell` | Chat with a server in the terminal |
| `ft ctl` | Query and manage a running server over HTTP |
| `ft launch` | Configure and launch a coding agent against a server |
| `ft checkpoint` | Convert an HF checkpoint to the FTW fast-load format |
| `ft bank` | Inspect, pack, verify, unpack or reorder the `--moe-bank-ram` bank file |
| `ft bench bw` | Benchmark CPU vs PCIe bandwidth to calibrate hybrid MoE decode |
| `ft doctor disk` | Check whether `--moe-bank-ram` suits this host's disk and RAM, and what to set (no GPU, no root) |
| `ft doctor pin` | Measure and record how much host RAM this machine will page-lock, and which MoE flags that figure calls for (needs a GPU) |
| `ft bench serve` | Benchmark prefill / decode speed of a running server through its API |

`ft --version` prints the installed version (torch-free; nightly wheels carry a
`+g<sha>` build stamp, tagged releases a bare version). Every command supports
`--help`.

## ft serve

```bash
ft serve --model <path-or-hf-id> [options]
```

`--model` is the only required flag — dtype, attention backend, MoE backend,
MoE cache size, KV capacity, CUDA-graph sizes and the tool-call/reasoning
parsers all resolve automatically from the checkpoint and the GPU.

### Model

| Flag | Default | Meaning |
|---|---|---|
| `--model-path`, `--model` | required | Local dir, HF repo id, a `.gguf` file, or an FTW dir (auto-detected) |
| `--served-model-name` | basename of `--model` | Model id reported by `/v1/models` |
| `--dense-quant` | none | `fp8` serves the checkpoint's bf16 dense (non-expert) weights as per-row fp8-e4m3, quantized at load and read W8A16: attention, GDN, shared expert, lm_head, embedding. Already-quantized projections keep their format; router, hyper-connection, QSA indexer, PLE and GDN b/a gates stay bf16. See [pipeline.md](pipeline.md) |
| `--hf-overrides` | — | JSON object applied to the checkpoint's config as vLLM's `--hf-overrides`: a nested config section updates key by key, any other value is replaced whole. A YaRN `rope_parameters` override serves `original_max_position_embeddings * factor` positions |

### Server & runtime

| Flag | Default | Meaning |
|---|---|---|
| `--host` | 127.0.0.1 | Bind address |
| `--port` | 1919 | Bind port |
| `--api-key` | `$FREETOKEN_API_KEY`, else off | Require the key on every route except `/health`, as `Authorization: Bearer <key>` or `x-api-key: <key>`; other requests get a 401 |
| `--gpu` | GPU 0 | GPU to run on: a UUID from `nvidia-smi -L` or an `nvidia-smi` index; see [below](#choosing-a-gpu) |
| `--max-running-requests` | 4 | Max concurrently running requests |
| `--max-output-tokens` | 32768 | Default output budget for requests that omit one |
| `--max-seq-len-override` | from checkpoint | Max sequence length, and what `/v1/models` advertises. The KV pool can hold less; the startup log's `context limit` line gives the real figure |
| `--max-prefill-length` | 8192 | Chunked-prefill chunk size in tokens; with offloaded experts see [performance/prefill.md](performance/prefill.md) and, on this fork, `--prefill-chunk-budget` below |
| `--cuda-graph-max-bs`, `--graph` | = max running requests | Max batch size captured as CUDA graphs |
| `--decode-log-interval` | 40 | Scheduler status line every N decode steps |
| `--pp-size` | 1 | Layer-split (pipeline) parallelism across N GPUs, one process per card, the residual stream handed over gloo -- no NCCL and no peer access. List the cards in rank order with `--gpu`. Mutually exclusive with `--tp-size` > 1. See [pipeline.md](pipeline.md) |
| `--pp-layers` | even split | Layer boundaries of the `--pp-size` split, N-1 comma-separated values: `24` gives rank 0 layers [0,24) and rank 1 [24,48). For cards of different sizes |
| `--spec-mtp` | 0 | Verify K drafts per step from the checkpoint's own MTP head. Single-request decode (`--max-running-req 1`); Qwen3.5-MoE family and Qwen3.8-Flash-Next NVFP4 checkpoints, and Qwen3.8-Flash-Next GGUFs with `--spec-mtp-gguf`. See [pipeline.md](pipeline.md) |
| `--spec-mtp-gguf` | none | With `--spec-mtp`: read the draft head from a separate MTP GGUF instead of the checkpoint. The Qwen3.8-Flash-Next GGUFs carry no MTP layer; Unsloth ships the head on its own (`unsloth/Qwen3.8-Flash-Next-GGUF`, `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`). Qwen3.8-Flash-Next only. See [kai.md](kai.md#the-head-from-a-separate-mtp-gguf---spec-mtp-gguf) |
| `--speculative-algorithm`, `--spec-algo` | off | Upstream's speculative decoder (`mtp`, see [Speculative decoding](#speculative-decoding)), a separate code path from `--spec-mtp`. Refused together with `--spec-mtp` or `--pp-size`. See [kai.md](kai.md#speculative-decoding-with-the-checkpoints-mtp-head---spec-mtp-k) |

### Choosing a GPU

For example, a machine with an RTX 5090 and an RTX 3060 Ti:

```console
$ nvidia-smi -L
GPU 0: NVIDIA GeForce RTX 3060 Ti (UUID: GPU-2f3a9b1c-8d7e-4a05-b6c1-0e5f9a3d7b42)
GPU 1: NVIDIA GeForce RTX 5090 (UUID: GPU-9e8d7c6b-5a49-4f13-8207-c1b0a4e6d3f5)
```

```bash
ft serve --model ... --gpu 1             # by nvidia-smi index -- the 5090
ft serve --model ... --gpu GPU-9e8d7c6b  # the same card by UUID (a unique prefix is enough)
```

### KV cache & memory

| Flag | Default | Meaning |
|---|---|---|
| `--memory-ratio` | 0.9 | Fraction of free VRAM the engine may use (weights + MoE cache + KV) |
| `--host-embedding` | off | Keep the input embedding table in pinned host memory and gather its rows over PCIe in place, inside CUDA graphs too. Frees about 1 GB on a 250k-token vocabulary, which becomes KV pages on a small card. Qwen3.5-MoE and Qwen3.8-Flash-Next families (on Flash-Next the host copy stays in the model dtype: about 0.6 GiB of VRAM for 1.3 GB of pinned RAM under `--dense-quant fp8`) |
| `--num-pages` / `--num-tokens` | auto | KV capacity override in pages / tokens (mutually exclusive; auto sizes from VRAM left after weights and MoE cache) |
| `--embed-weights` | gpu | Where the input token embedding tables live. `host` keeps them in pinned host RAM and each lookup reads its rows over PCIe, so their VRAM goes to the expert cache and KV. A table tied to the LM head stays on the GPU, and `host` is refused when there is no other table; Gemma-4 E2B / E4B's per-layer table is the one that moves, the way those models fit an 8 GB GPU |
| `--online-quant` | — | Convert the Linear layers and input embedding tables that the checkpoint stores in bf16 at load. `df11` compresses them losslessly to about 11 bits per weight and decodes them bit-for-bit on use: about 30% less VRAM for those weights, at the cost of a decode per use. Layers the checkpoint quantizes, the LM head, a table tied to it, vision encoders and layers whose weight the model reads directly are left as they are, and so are tables under TP > 1; refused when no layer qualifies |
| `--online-quant-modules` | all | Limit `--online-quant` to these modules: comma-separated checkpoint module names or glob patterns, e.g. `model.layers.*.self_attn,model.embed_tokens` (`model.language_model.layers.*` where the checkpoint nests the text model); a name also covers the modules under it, and one that selects no convertible layer is refused. A fused layer (`qkv_proj`) must be covered in all of its checkpoint parts |
| `--page-size` | 1 | KV page size; DSV4 forces 128, the TRTLLM backend needs 16/32/64, SWA models require 1 |
| `--cache-type` | radix | `radix` (prefix reuse; SWA/GDN-aware variants picked automatically) or `naive` |
| `--attention-backend`, `--attn` | auto | `trtllm`/`fi`/`fa`/`triton`/`dsv4_sparse`/`dsa`; `prefill,decode` pair allowed; auto picks per model + GPU |
| `--kv-cache-dtype` | auto | How K and V are stored. `auto` keeps the compute dtype. `fp8_per_token_head` (e4m3) and `int8_per_token_head` store 8 bits per element plus one fp32 scale per token and head (two per MLA latent row, for ckv and kpe), about half the KV memory. The `triton`, `qsa_sparse`, `m3_sparse` and `dsa` backends read them; `auto` picks one of these. They need `--dtype bfloat16` and no tensor parallelism. An `mtp` draft stores its KV in the same format. DeepSeek-V4 stores only `fp8_ds_mla` (window and compressed KV as e4m3 with one ue8m0 scale per 64 channels and bf16 rope, 584 B per row; indexer keys as MXFP4, 68 B) and DeepSeek-V4.1 only `nvfp4_ds_mla` (window KV as MXFP8, compressed KV as NVFP4, indexer keys as MXFP4); the names follow vLLM, and `auto` picks them on those models. `nvfp4` stores e2m1 values plus one e4m3 scale per 16 channels |
| `--indexer-kv-dtype` | auto | Storage dtype of the sparse-attention indexer key cache: `auto` (compute dtype), `bfloat16` (or `bf16`) or `fp8` |
| `--mamba-ssm-cache-dtype` | `$FREETOKEN_MAMBA_SSM_DTYPE`, else float32 | Storage dtype of the linear-attention (GDN / KDA) recurrent (SSM) state: `float32`, `bfloat16` or `float16`; the conv state stays in `--dtype`. The checkpoint's `mamba_ssm_dtype` is not read. The 16-bit dtypes halve the state memory and its decode traffic, at some precision cost on long outputs. `fp32`, `bf16` and `fp16` are accepted too |

### MoE offload

See [models.md](models.md#moe-strategies) for what each strategy does, [performance/prefill.md](performance/prefill.md) for prefill speed, and [performance/decode.md](performance/decode.md) for decode speed.

| Flag | Default | Meaning |
|---|---|---|
| `--moe-strategy` | auto | `fused`/`offload`/`cpu`/`hybrid`; auto → offload; fused on unified-memory GPUs (GB10), see [models.md](models.md#unified-memory-gpus-gb10--dgx-spark). `--moe-backend` is the deprecated old spelling |
| `--quant-backend` | auto | Kernel per quantized layer type, `layer[.kind]=name` entries: `linear=marlin,moe=b12x` or `moe.nvfp4=triton`. A layer-level entry applies to every kind whose table lists the name |
| `--nvfp4-backend` | — | Deprecated: stands in for `--quant-backend moe.nvfp4=<marlin\|b12x\|triton>` (`flashinfer` means b12x); cannot be combined with `--quant-backend` |
| `--moe-cache-size` / `--moe-cache-rate` / `--moe-cache-mem` / `--moe-cache-auto` | auto | GPU expert-cache size as slots / fraction of all experts / memory such as `12GiB` / sized from free VRAM (mutually exclusive; auto is enabled by default for offload-family strategies) |
| `--moe-cache-scope` | unified | `unified`: one LRU pool of slots per expert quant (quant type and bank layout), so all MoE layers share one pool when they share a quant format; `per-layer`: each layer has its own pool. `per-layer` does not combine with `--moe-strategy cpu` or `--moe-cpu-layers` |
| `--moe-cache-split` | equal | How the pools share the slots: `equal` (in proportion to their layer counts), or `profile:<path>`: every pool keeps `top_k` slots and the rest go to the most used experts in the profile's per-layer expert counts (`expert_counts`, or the `decode_freq` of a `--moe-stats-out` file, which can be passed as it is). With `offload`, a pool smaller than the expert count lowers `--max-running-requests` to its slots / top_k |
| `--kv-reserve-tokens` | 8192 | KV token floor reserved before `--moe-cache-auto` fills experts. With the default a server holds about 8k tokens of context whatever the model allows; the startup log warns when the pool is below the model's limit and names this flag |
| `--linear-state-cache-ratio` | 2.0 | Hybrid GDN models: GDN-state snapshots kept for prefix reuse, per running request (floor 4). This, not KV, bounds how many conversations stay reusable (measured: 2 → 4 conversations at ratio 8 on Ornith, 5 → 7 on Flash-Next — the rule differs per model); each slot is one GDN state of VRAM taken from the expert cache. See [prefix-reuse.md](prefix-reuse.md) |
| `--prefix-disk-cache DIR` / `--prefix-disk-cache-size` | off / 32G | Hybrid GDN models (Qwen3.5-MoE, Qwen3.8-Flash-Next): write prefix-cache entries (a prompt's KV pages and the GDN snapshot at its end, prefixes of 1024+ tokens) to `DIR` while the server is idle, and read one back instead of prefilling again when a prompt starts with it and the in-memory cache no longer does -- including after a restart. Entries are keyed by the exact tokens and by the model, weights, code version and cache layout; nothing else is ever read. The size caps the directory, least recently used out first. Under `--pp-size` each rank keeps its own layers in its own sub-directory with an equal share of the size, and every rank restores together or none does. Refused with `--tp-size` > 1. Experimental: on an RTX 2060 an 8k-token prompt came back from disk in 1.2-1.3 s against 13-14 s to prefill it. See [prefix-reuse.md](prefix-reuse.md#keeping-prefixes-on-disk---prefix-disk-cache) |
| `--kv-cache-dtype` | auto | Store the paged KV as block-quantized codes: `q8_0` (1.88x smaller) or `q4_0` (3.56x). Plain paged-attention models on `--attention-backend triton`, Flash-Next on its own `qsa_sparse` backend, or gpt-oss (both its full and its sliding-window layers; resolves to Triton by itself; use `q8_0`, `q4_0` breaks its answers); refused at startup otherwise. See [kv-cache-quant.md](kv-cache-quant.md); whether the freed VRAM buys you anything depends on your machine, see [vram-and-speed.md](vram-and-speed.md) |
| `--prefill-chunk-budget` | 0.55 | Share of free VRAM one prefill chunk's transient may take. The engine measures that cost per token at startup, sizes `--max-prefill-length` to fit, and re-solves before every prefill against the VRAM free right then. 0 disables and the flag is used as given. Under `--pp-size` the chunk is agreed across the ranks at startup, checked once more after the `--spec-mtp` graphs are captured (it can only shrink), and then frozen, because it sizes a cross-rank message. On a card that only serves, raising it is the cheapest prefill win there is: on two RTX 3060s (Qwen3.8-Flash-Next, `--pp-size 2 --prefill-mixer-pieces 2`), 0.75 took the chunk from 3,584 to 5,120 tokens and a 25k-token prompt from 510 to 702 tok/s. See [prefill-chunk.md](prefill-chunk.md) |
| `--prefill-mixer-pieces` | 1 | Run each prefill chunk's GDN / attention over this many consecutive pieces and its MoE over the whole chunk. The mixers set the transient that `--prefill-chunk-budget` sizes the chunk from, so the chunk comes out wider and an offloaded MoE streams its banks fewer times per prompt; raise `--max-prefill-length` with it. Qwen3.8-Flash-Next (one GPU or `--pp-size`; use 2, 4 measured no better) and single-GPU Qwen3.5-MoE (4 with a 16384 ceiling); other models ignore it. See [prefill-chunk.md](prefill-chunk.md#wider-chunks---prefill-mixer-pieces) |
| `--pp-send-ahead` | 1 | With `--pp-size`: how many residual streams the first rank may have in flight to the next rank at once. At 1 the hand-off waits for the peer's receive, so the rank stays one chunk ahead; above 1 it keeps prefilling while the next rank works through what it has, at one chunk's residual stream of pinned host memory per slot. On the two RTX 3060s of [pipeline.md](pipeline.md) it changed nothing (the two ranks were already balanced at a 5,120-token chunk); it is here for a machine whose ranks are not. See [pipeline.md](pipeline.md#two-knobs-for-a-slow-second-rank) |
| `--pp-prefill-group` | 1 | Qwen3.8-Flash-Next with `--pp-size 2`, offloaded experts and `--max-running-req 1`: the second rank holds up to this many consecutive prefill chunks of a prompt and runs them layer by layer, so each layer's expert bank is copied to that GPU once per group instead of once per chunk. It cuts that rank's wait on its banks (0.27 to 0.08 s per 1k tokens measured), but on the two RTX 3060s of [pipeline.md](pipeline.md) the prefill came out no faster, so it stays off by default; it is here for a rank whose link is slower still. Costs one residual stream of VRAM per held chunk on that rank (98 MiB for a 5,120-token Flash-Next chunk). See [pipeline.md](pipeline.md#two-knobs-for-a-slow-second-rank) |
| `--prefill-profile` | off | Log one line per prefill forward on every rank: its wall time split into waiting for the other pipeline rank, host copies of expert rows the GPU cannot read directly (the `--moe-bank-ram` remainder; page faults on the bank file land here), per-layer-embedding disk reads, and the GPU plus the rest; then the GiB those copies moved and their rate, major faults and storage reads, the page cache's share of the non-resident rows when the forward began, and the achieved PCIe rate of the registered rows. Go by the storage reads, not the share: a chunk can re-read nearly all of the rows while a third are cached, because reading one layer evicts the one before. On an RTX 2060 host with Ornith at `--moe-bank-ram 6G`: 0.7 s of a 4.5 s chunk with RAM to spare; with the server held to 13 GiB, 9.2 s of 13 s, 10.6 GiB re-read from the disk each chunk at 1.2 GiB/s. One device sync per prefill forward |
| `--moe-cpu-threads` | physical cores, fewer under a cgroup CPU quota | CPU worker threads for the cpu/hybrid executor |
| `--moe-cpu-layers` | all on GPU | With `offload`: which MoE layers decode on CPU (`3,7,11`, a count, a fraction, or `auto`). `auto` is for Windows/WSL only, where CUDA pinned memory is capped; it splits against a cap `ft doctor pin` recorded for this host, which exists only where the driver has refused one; otherwise a 40%-of-guest-RAM estimate stands (see [kai.md](kai.md#known-limitations)). Every value needs an expert format the CPU executor serves (bf16, fp8_block, mxfp8, nvfp4, mxfp4, GGUF on x86 CPUs except gpt-oss GGUF files, whose per-expert biases decode on the GPU only, and this fork's Q2_0 / Q4_0 expert banks). Upstream's load-time probe (pin the banks from the middle layers out until CUDA refuses one, OS-lock the rest; `FREETOKEN_PIN_BUDGET_GB` fixes the cap instead) is opt-in here with `FREETOKEN_PIN_PROBE=1`: a refused `cudaHostRegister` has taken down WSL hosts of this fork's size, so the recorded cap stays the default |
| `--moe-hybrid-max-fetch` | auto | With `hybrid`: max experts fetched over PCIe per layer per step; rest computed on CPU |
| `--moe-locked-fetch` | auto | With `hybrid` and locked layers: share of a locked layer's misses fetched per step into its GPU slots through pinned staging. Auto takes p / (2p + c) from the `ft bench bw` row of the layer's kind (at most 1 per step without a row); 0 = locked layers decode on CPU only |
| `--moe-locked-max-fetch` | 8 | Most experts a locked layer fetches per step; sizes the staging (that many rows of the widest expert, per bank) |
| `--moe-collect-stats` | off | Log decode MoE stats with each decode log line: hit rate, and per layer-step the misses, experts fetched and experts computed on CPU, for pinned, locked and CPU-only layers |
| `--moe-prefill-hit-d2d` | off | Prefill: copy cache-hit experts device-side, stream only misses (CUDA >= 13) |
| `--disable-moe-prefill-overlap` | overlap on | Disable the two-buffer prefill copy overlap. `--moe-cache-auto` turns it off by itself when its 2 x num_experts slot floor does not fit next to the KV reserve |
| `--moe-bank-ram` | off | Half the RAM: keep only the frequently routed experts resident, map the rest from disk. Whole-host cap (`48G`), split across ranks. `auto` = MemAvailable at startup − 4.5 GiB per rank − a page cache margin (5% of MemTotal, at least 2 GiB), and under WSL2 no more than the CUDA pin budget (a cap `ft doctor pin` recorded for this host, else 40% of MemTotal; `FREETOKEN_PIN_BUDGET_GB` overrides) − 2 GiB, with the arithmetic logged. Needs `RLIMIT_MEMLOCK` (`ulimit -l`) at least as large as one rank's share, or the resident half is quietly smaller than asked. See [bank-ram.md](bank-ram.md) |
| `--moe-bank-stats` | — | Routing histograms (from `--moe-stats-out`, every rank's file) that decide which experts stay resident. A change reorders the bank file in place; without the flag the order already in the file is kept |
| `--moe-bank-dir` | `~/.cache/freetoken/bankmap/<model>` | Where the bank file (`bank.ftmb`, one for every rank) lives. A checkpoint packed by `ft bank pack` keeps its own inside it. The startup log warns when that is a 9p/drvfs, network or tmpfs mount, a USB, SATA or rotating disk |
| `--moe-bank-readahead` | off | With `--moe-bank-ram`: `auto` writes the recommended device `read_ahead_kb` for the model's block geometry, a number writes that many kB; `off` only logs the current window and the command to change it. Each rank sets it before opening its mapping, since an open mapping keeps the window it was opened with. Device-wide and left set after exit. See [bank-ram.md](bank-ram.md#3-set-the-device-readahead) |
| `--moe-bank-rewarm` | 0 | With `--moe-bank-ram`: after this many seconds idle, each rank reads back the non-resident rows the page cache has lost (below 95%), in file order, and pages its own swapped memory back in, stopping when a request arrives; backs off while memory stays under pressure. `FREETOKEN_REWARM_SWAP=0` leaves the swap alone. 0 = off, because it reads the disk while idle. See [bank-ram.md](bank-ram.md#4-optional-read-the-cold-rows-back-while-idle---moe-bank-rewarm) |
| `--moe-bank-prefetch` | off | Experimental. With `--moe-bank-ram` and cpu/hybrid decode, Linux: before the CPU executor computes a layer, it asks the kernel for exactly the non-resident expert rows that layer routes to (`mincore`, then `MADV_WILLNEED` per row), instead of leaving them to 4 KiB faults and readahead windows. For hosts whose RAM is short of the bank: on two RTX 3060s at 64 GB-equivalent, time to first token 9.1 → 5.2 s and decode +7%; on a host with RAM to spare decode was slower. See [bank-ram.md](bank-ram.md#6-experimental-ask-for-the-rows-each-step-routes-to---moe-bank-prefetch) |
| `--moe-stats-out` | off | Write the per-expert decode routing histogram and the miss rates, rewritten each time the server goes idle; turns the counters on even with `--no-moe-collect-stats` |
| `--moe-collect-stats` / `--no-moe-collect-stats` | on | Count decode routing device-side, inside the decode graph: miss/fetch counters, how often each expert is picked, and the last 1,024 steps' routing (the web console's heatmap, time breakdown and cache estimate). On an RTX 2060 the cost stayed within the run-to-run noise (about 0.06 ms of GPU work per step) |
| `--disable-cuda-graph` | graphs on | Decode eagerly (debugging) |

### Speculative decoding

| Flag | Default | Meaning |
|---|---|---|
| `--speculative-algorithm`, `--spec-algo` | off | Draft method. `mtp` drafts with the checkpoint's multi-token-prediction layer: Qwen3.5 / Qwen3.6 HF or GGUF checkpoints, Qwen3.8-Flash-Next HF or GGUF, and Qwen4-35B-A3B HF; Gemma-4 (dense, E2B / E4B and MoE) keeps no draft in the target file and drafts from an `mtp-*.gguf` assistant sidecar (architecture `gemma4-assistant`) given with `--speculative-draft-model-path` / `--spec-draft-model`. `dflash` drafts a block of tokens per step with a DFlash 2 draft checkpoint over the target's layer outputs, for the Qwen3.5 / Qwen3.6 / Qwen3.8 family, Qwen3.8-Flash-Next and Qwen4-35B-A3B: `incoai/Qwen3.8-27B-DFlash2` for Qwen3.8-27B, `incoai/Qwen3.6-35B-A3B-DFlash2` for Qwen3.6-35B-A3B, `incoai/Qwen3.8-Flash-Next-DFlash2` for Qwen3.8-Flash-Next (or its GGUF release, `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF`, as BF16, Q4_K_M, Q5_K_M, Q6_K or Q8_0), `RadixArk/Qwen4-35B-A3B-Dflash2` for Qwen4-35B-A3B. `dspark` drafts a block of tokens per step with the DSpark draft Inkling 2 Mini ships in its checkpoint (`mtp.safetensors`) |
| `--speculative-num-steps`, `--spec-num-steps` | the method's default (3 for `mtp`, the draft's `block_size` - 1 for `dflash` and `dspark`) | Draft tokens per decode step, 1 to 8 for `mtp`; 1 to the draft's `block_size` - 1 for `dflash` and `dspark` |
| `--speculative-draft-model-path`, `--spec-draft-model` | the target checkpoint | Where the draft weights load from. A Qwen3.8-Flash-Next target also takes a Strata MTP pack (a GGUF that keeps the checkpoint's `mtp.*` tensors under their HF names); a `qwen4exp` GGUF target (Qwen3.8-Flash-Next, Qwen4-35B-A3B) drafts from its own `nextn` block (unsloth's Qwen4-35B-A3B files keep one), or from a Strata pack or an `mtp-*.gguf` sidecar of the same model (ggml-org's Qwen4-35B-A3B release) given here; a Qwen3.5 / Qwen3.6 GGUF target drafts from its own `nextn` MTP block (the block llama.cpp keeps after the last decoder layer), or from an `mtp-*.gguf` sidecar of the same model (unsloth's `MTP/` releases) given here; for `mtp`, a separate checkpoint folder is an HF-target option, read with the target's quantization config, and a GGUF target refuses a folder draft. `dflash` requires it: the DFlash 2 draft checkpoint (bf16 safetensors with its `config.json`, or a local `.gguf` from `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF`, served natively at its BF16, Q4_K_M, Q5_K_M, Q6_K or Q8_0 types), whose `target_layer_ids`, hidden size and vocabulary must match the target (`num_target_layers` too, when the checkpoint records it). `dspark` reads `mtp.safetensors` from the target checkpoint, or from the directory or Hub repo given here |
| `--speculative-token-map`, `--spec-token-map` | off | `mtp` only. A file of distinct little-endian int32 token ids (`python scripts/make_token_map.py MODEL` writes one): the draft computes its logits over those LM head rows alone, from a copy made at startup whose size is logged. That VRAM comes out of the expert cache when `--moe-cache-auto` sizes it (the default for hybrid and offload without a cache size), and out of the KV cache otherwise. The target still verifies over the whole vocabulary, so the output distribution does not depend on the file, only the acceptance rate does. A tied or block-FP8 LM head is refused |

Speculative decoding needs `--tp 1` and runs without overlap scheduling (in this fork it is also refused together with `--spec-mtp`, and with `--pp-size` except for `dflash` on Muse-Glimmer); a target with sliding-window KV is served only by the Gemma-4 assistant, which reads the target's cache through a read-only view, by `dspark`, and by `dflash` on Muse-Glimmer; every other target with sliding-window KV is refused at startup, and so is every target with DSV4 window-tier KV. The Gemma-4 assistant keeps no KV of its own: it reads the target's cache, so it adds nothing to the KV budget and its weights cost about 149 MiB for the E4B draft, about 425-428 MiB for the 12b and 26B-A4B Q8_0 ones. `mtp` refuses an FTW checkpoint as the draft source, since FTW drops the `mtp.*` tensors, and a Qwen3.5 / Qwen3.6 GGUF converted without its MTP layer (llama.cpp `--no-mtp`) when no `mtp-*.gguf` sidecar is given: such a trunk has no draft of its own to read, while a `--no-mtp` trunk plus a sidecar works (the trunk config's shapes, the sidecar's weights).

On a Qwen3.8-Flash-Next or Qwen4 target, `dflash` hands the draft each tapped layer's residual streams the way the released drafts were trained: averaged for Qwen3.8-Flash-Next, merged by the next layer's attention mix for Qwen4. The draft checkpoint does not record this, so the target's model decides; a `qwen4exp` GGUF target counts as Qwen4 when its `tokenizer.ggml.pre` is `qwen4` (llama.cpp's name for the Qwen4 vocabulary; Qwen3.8-Flash-Next files carry `qwen35`). Set `FREETOKEN_DFLASH_TAP_VIA_ATTN_MIX` to `1` (attention mix) or `0` (average) for a draft trained the other way; the wrong choice lowers the acceptance rate, not the output.

`dspark` keeps the draft's context K/V as extra layers of the target's KV pool, its local layers in the sliding-window group and its global layer in the full group, so they share the target's slots, frees and prefix-cache resume points; they take the target's `--kv-cache-dtype` (with `fp8_per_token_head`, GSM8K acceptance stays at 3.5 tokens per step). On Inkling 2 Mini that adds 3 layers to the target's 48 (8 KiB per window token, 4 KiB per full token in bf16).

`dflash` keeps the draft's context in a per-request ring of the draft's sliding window (2048 positions for the released drafts) and, on a hybrid GDN target, in a window on the GDN state slots, so a prefix-cache hit restores it with the GDN snapshot; the window adds `(window + 64) x hidden` activation-dtype bytes to every GDN slot (`/v1/cache/status` counts them). On a target without GDN layers (Muse-Glimmer) the prefix cache holds no draft context, so the last 6 finished requests' context windows are kept in host RAM (about `window x hidden` activation-dtype values each, 27 MiB for the released Muse-Glimmer drafts) and a prefix-cache hit takes the rows of the longest common prefix from there; what is missing only lowers the acceptance rate, not the output. DFlash v1 drafts are refused, and so is a quantized safetensors draft: the GGUF release is the quantized path. A quantized GGUF draft loads its linear weights at the file's own ggml types (Q4_K_M, Q5_K_M, Q6_K or Q8_0) and dequantizes only the selector codebooks and the K/V context copy; a BF16/F16/F32 GGUF loads floats throughout. With sampling, the drafts are drawn from the draft's own distribution over its top-16 candidates and verified by rejection sampling against the target's distribution, so the output distribution is the target's.

### API behaviour

| Flag | Default | Meaning |
|---|---|---|
| `--sampling-defaults` | model | Fill unspecified sampling params from the checkpoint's `generation_config.json` (`none` = framework defaults) |
| `--tokenizer-mode` | auto | How chat prompts become token ids: `hf` (chat template), `dsv4`, `dsv41`, `qwen4` (that family's chat encoder); auto picks the encoder for DeepSeek-V4, DeepSeek-V4.1 and Qwen4 checkpoints; an encoder of another family is rejected |
| `--tool-call-parser` | auto | Tool-call format; auto-inferred from the model family |
| `--reasoning-parser` | auto | Splits chain-of-thought into `reasoning_content`; auto-inferred; `off` disables |
| `--enable-cache-report` | off | Report prefix-cache hits in each response's usage block |
| `--enable-timings-report` | off | Attach a llama.cpp-shaped per-request `timings` object to responses |
| `--anthropic-inline-system` | auto | Placement of late Anthropic system instructions: `auto`, `preserve`, or `fold` |

With `--enable-timings-report` every chat completion, completion and Responses response
also carries a llama.cpp-shaped `timings` object next to `usage` (`cache_n`, `prompt_n`,
`prompt_ms`, `prompt_per_token_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`,
`predicted_per_token_ms`, `predicted_per_second`, plus `queue_ms` as a FreeToken
extension and `draft_n` / `draft_n_accepted` under speculative decoding), so frontends
like llama-swap and Open Web UI show per-request prefill/decode rates. All spans are
measured in the scheduler: `queue_ms` covers admission to the first prefill chunk,
`prompt_ms` the first chunk to the first sampled token (chunk gaps included),
`predicted_ms` the first to the last committed token; `prompt_n` counts only the
evaluated tokens and the decode rates divide by `predicted_n - 1`, as in llama.cpp. On
streams the object rides the final chunk; a multi-prompt `/v1/completions` request
reports the first prompt's spans, as llama.cpp does. `/v1/messages` never carries it
(llama.cpp emits no timings there either). A streaming chat completion, completion or
Responses request may set the llama.cpp top-level body field `"timings_per_token": true`
to carry the block with growing values on every chunk that follows an ack: text and
reasoning deltas, tool-argument fragments, and the finish chunk (or the usage chunk
with `include_usage`). Without the server flag the field is ignored.

### Image input

Experimental. Needs a checkpoint whose family registers a vision encoder ([models.md](models.md#image-input) lists them and how each one
maps the flags below); a request carrying images is rejected otherwise. Images are accepted on all three protocols (OpenAI `image_url`,
Anthropic `image` blocks, Responses `input_image`) as an http(s) URL or base64. Images inside a tool
result (an Anthropic `tool_result` block from Claude Code's Read, a Responses `function_call_output`
from Codex's view_image) are moved to the user turn that follows the tool message, as vLLM does,
because chat templates render tool messages as plain text.
`GET /v1/stats` reports what the server accepts as `model.input_modalities` (`["text"]` or `["text", "image"]`),
so a client can gate its attachment controls without reading the checkpoint config.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--text-model-only` | off | Serve a multimodal checkpoint text-only: no encoder tower is built (its VRAM goes to the KV/expert pools) and every multimodal input is rejected. Same as `--mm-disable` with every encoder kind |
| `--mm-disable` | none | Encoder towers to leave unbuilt (`vision`, `audio`); every input they would serve is rejected |
| `--mmproj` | found next to the model | GGUF models only: the llama.cpp vision tower file (`mmproj-*.gguf`), see [Image input](models.md#image-input). Without it, FreeToken takes a `*mmproj*.gguf` that fits the model (output width, tower type, image tokens) from the model file's own folder, BF16 before F32, F16 and quantized files. With none, or with files of several models it cannot tell apart, the model serves text only; a repo that keeps each quant in a subfolder and the mmproj at the top needs `--mmproj`. The log names the file it loads |
| `--mm-encoder-weights` | host | Where the encoder tower's block weights live. `host` streams them from pinned host banks two blocks at a time behind the compute, so the GPU holds two blocks instead of the whole tower; small images pay the copy time, large ones hide it behind the compute. `gpu` keeps them resident. An encoder without a block stack stays resident either way. `cpu` (Kai): the vision tower runs on the CPU in the tokenizer worker, with no VRAM and no pinned memory, a few seconds per image; Qwen3.5/3.6 and Qwen3.8-Flash-Next, see [image-input.md](image-input.md) |
| `--mm-encoder-dtype` | auto | (Kai) Compute dtype of the Qwen VL vision tower on the GPU (Qwen3.5/3.6, Qwen3.8-Flash-Next, Qwen3-VL); other families' towers follow the model dtype. `auto` builds it in float32 when the model runs bfloat16 and in the model dtype otherwise: the Qwen VL vision tower loses about 9% of its output in bfloat16 (see [image-input.md](image-input.md)). `float32`, `float16`, `bfloat16` force one |
| `--image-min-tokens`, `--image-max-tokens` | processor defaults | Per-image token budget: the image processor resizes every image to take between these many tokens, converted to the family's own units by its processor. A family with fixed budgets honors the maximum only and refuses one below its smallest budget at start-up |
| `--mm-processor-kwargs` | none | JSON object of extra keyword arguments for the checkpoint's image processor call, for knobs the token budget does not cover; applied after the budget, so an explicit key wins |
| `--mm-embed-cache-device` | cpu | Where encoded image embeddings live between prefill chunks. `cpu` keeps them out of the VRAM budget; `cuda` skips the copy back |
| `--allowed-media-domains` | any | Comma-separated hostname allowlist for image URLs; requests for other domains are rejected with a 400. Empty allows any domain |
| `--allowed-local-media-path` | off | Directory `file://` image refs may be read from; unset rejects local files |

## ft shell

```bash
ft shell                                    # attach to a running server
ft shell --model ~/models/Qwen3.6-35B-A3B   # serve + chat in one process
```

- Attach mode talks to `--server URL` (default `http://127.0.0.1:1919`)
- `--api-key KEY` (default `$FREETOKEN_API_KEY`) attaches to a server started with `--api-key`; with `--model` the shell uses that server's own key
- `/help` inside the shell lists the commands (`/think`, `/cache`, `/reset`).

## ft ctl

```bash
ft ctl [--base-url http://127.0.0.1:1919] [--api-key KEY] [--timeout 10] [--json] <subcommand>
```

`--api-key` defaults to `$FREETOKEN_API_KEY`.

| Subcommand | Endpoint | Purpose |
|---|---|---|
| `health` | `GET /health` | Server status, model, load progress |
| `stats` | `GET /v1/stats` | Throughput, latency, VRAM, pool occupancy, accepted input modalities |
| `generate [prompt] [--max-tokens N] [--ignore-eos]` | `POST /generate` | Raw completion smoke test (no chat template) |
| `cache` | `GET /v1/cache/status` | Cache pool table |
| `cache --moe N \| --kv N \| --mamba N \| --swa N [--wait 300]` | `POST /v1/cache/rebuild` | Live pool resizing without a restart (`k`/`m` suffixes; `--kv`/`--swa` in tokens) |
| `requests [--since N] [--limit N]` | `GET /v1/requests` | Recent request ring |

## ft launch

```bash
ft launch {claude,codex,dsh,hermes,openclaw,opencode,pi} [options] [-- <agent args>]
```

Discovers the served model via `/v1/models`, writes the agent's provider
config, installs the agent CLI if missing, then launches it. Cloud API keys
(`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, …) are cleared from the child
environment so the agent cannot silently fall back to a paid endpoint.
When `/v1/stats` reports `image` among `model.input_modalities`, the written
config declares the model image-capable, which Codex, OpenCode, OpenClaw, dsh
and Pi require before their image tools and attachments send anything; Claude
Code and Hermes need no declaration.

For Pi it adds a `freetoken` provider to `~/.pi/agent/models.json` and makes it
the default in `settings.json`. A later plain `pi` uses it too, unless your
`enabledModels` leaves it out; with a server key, export `FREETOKEN_API_KEY`
first. Pi's `/thinking` offers the levels the model supports. To use another
config directory, set `PI_CODING_AGENT_DIR`.

| Flag | Meaning |
|---|---|
| `--server URL` | Server to point the agent at (default `http://127.0.0.1:1919`) |
| `--api-key KEY` | Key of a server started with `--api-key` (default `$FREETOKEN_API_KEY`). The agent gets it in its environment; Hermes and OpenClaw keep it in their config files |
| `--dry-run` | Print the planned config changes and command, touch nothing |
| `-y`, `--yes` | Approve install/config prompts |
| `--config` | Configure without launching |
| `--install-only` | Just install the agent CLI (needs no server) |
| `--force-reinstall` | Re-run the agent installer |
| `-- <args>` | Forwarded verbatim to the agent |

## ft checkpoint

```bash
ft checkpoint --model <hf_dir> --out <ftw_dir> [--dtype bfloat16] [--moe-backend offload] [--quant-backend moe.nvfp4=b12x] [--shard-gib 8] [--gpu <uuid-or-index>]
```

Converts an HF safetensors checkpoint to FTW, FreeToken's self-contained
fast-load format; point `ft serve --model` at the output dir. MoE experts are
always packed into expert banks, which serve the fused and the offload
strategies alike (DeepSeek-V4 experts serve offload only);
`--moe-backend` is kept for compatibility. See the FTW caveats in
[models.md](models.md#notes); FTW files from older builds can be repaired with
[scripts/ftw_hotfix.py](ftw-hotfix.md) instead of reconverting.

## ft bank

```bash
ft bank info    --model-path <model> [--moe-bank-dir D]
ft bank pack    --model-path <model> --out <slim_dir> [--dry-run] [--copy] [--keep-bank] [--moe-bank-dir D]
ft bank verify  --model-path <slim_dir> [--moe-bank-dir D]
ft bank unpack  --model-path <slim_dir> --out <model> [--copy] [--moe-bank-dir D]
ft bank reorder --model-path <model> --moe-bank-stats a.rank0.json a.rank1.json ... [--moe-bank-dir D]
ft bank rewrite --model-path <slim_dir> [--moe-bank-dir D]
```

The bank file `--moe-bank-ram` serves the experts from, as the canonical copy of them. `pack`
writes a checkpoint without the expert tensors the bank reproduces -- after checking each one
byte for byte and the bank against what the original packs to -- hard-links the shards that hold
no experts, moves the bank file into it, and deletes nothing. `verify` repeats the check without
the original; `unpack` writes the original files back and checks them against the SHA-256 recorded
at pack time; `reorder` applies a new placement in place; `rewrite` writes a packed checkpoint's
bank again in this build's bank layout after a build that changed it (the fp32 NVFP4 globals of
upstream #739), from the file and the kept tensors, and replaces the old file. No GPU. See
[bank-ram.md](bank-ram.md#5-optional-drop-the-second-copy-ft-bank-pack).

## ft doctor disk

```bash
ft doctor disk --model /models/Qwen3.8-Flash-Next-NVFP4 --pp-size 2
ft doctor disk --model /models/gpt-oss-120b --moe-bank-stats ~/moe-stats.rank0.json --eval-stats ~/other-session.rank0.json
ft doctor disk --moe-bank-dir /nvme/bankmap/gpt-oss-120b --disk-gbs 3.2 --base-step-ms 55 --ram 32G,48G
```

Whether `--moe-bank-ram` is usable here, before a 60 GiB bank file is written. Needs no GPU
and no root; reads `/proc` and `/sys` and nothing else unless it benchmarks.

- **The bank file**, found the way `ft serve` finds it (`--moe-bank-dir`, the one a packed
  checkpoint names, else the cache directory): which of the model's layers it holds, whether it
  is the only copy of a packed checkpoint's experts, and per-rank files an older build left.
- **Storage** of the bank file (and of the checkpoint when it is elsewhere): filesystem,
  the block device under it through dm/partitions, transport (NVMe/SATA/USB/virtual), the NVMe
  PCIe link, and an estimate of whether the drive sits behind the chipset -- and shares that
  uplink with a GPU. Inside WSL2 the drive is behind a virtual disk: the report names the
  `ext4.vhdx`, the Windows drive it grows on and that drive's free space (which `df` inside the
  distribution does not show), and whether the virtual disk is sparse.
- **Readahead**: the current window against the one recommended for this model's widest
  expert-row block, and the exact command to set it (before starting the server).
- **Memory**: MemTotal/MemAvailable, swap, `ulimit -l`, and what `--moe-bank-ram auto` would choose.
- **GPUs**: each GPU's PCIe link as `nvidia-smi` reports it, and again during pinned host -> GPU
  copies timed for `--h2d-seconds` (default 2; 0 skips) -- an idle GPU may report a lower
  generation. A width or generation below what the GPU and slot allow, under load, is a finding:
  every prefill chunk streams the rank's whole bank through that link. The copies need a GPU a
  running server does not already fill.
- **Read benchmark**: whole expert rows at random from the bank file once it holds every layer
  (otherwise the checkpoint's largest file -- unwritten layers read back as zeros),
  O_DIRECT, one thread and then one per physical core per rank; then, from a complete bank
  file, the reads a prefill chunk makes of the non-resident rows (the server's threads, piece
  size and `FREETOKEN_BANK_PREAD`, from a range dropped from the page cache), and the same range
  copied out of a mapping, which is how it read them before and follows `read_ahead_kb`. Skipped when another process
  maps the file (a running server), unless `--bench-anyway`. `--bench-seconds 0` skips it.
- **Prediction per RAM cap**: resident share, routes covered (from `--moe-bank-stats`, counted
  on `--eval-stats` when given -- the same histogram overstates it), page cache left, disk read
  per token, and with a read rate and `--base-step-ms` a step time. The assumptions are printed
  under the table; the model was within about 2x of the measurements it was checked against.
- **Prefill data movement per chunk, per rank**: for each cap, the rank's non-resident rows, the
  page cache beside them, what comes from the disk (all of them each chunk when the page cache is
  smaller -- reading one layer evicts the one before), the copy time at the prefill read rate
  (`--prefill-read-gbs` to supply it) and the factor the page-cache rate would cost, and the
  transfer time at the slowest host -> GPU rate. Data
  movement only; compare with the server's `--prefill-profile` lines.

## ft doctor pin

```bash
ft doctor pin                 # measure, record, and say what the figure calls for
ft doctor pin --no-measure    # print what is already on record and lock nothing
ft doctor pin --ceiling 4     # lock at most 4 GiB (default: the budget a start would use)
```

How much host RAM this machine will page-lock. The expert banks must be page-locked before the
GPU may read them, WSL caps how much of that a host allows, and the cap cannot be computed from
anything the guest can read (see [kai.md](kai.md#known-limitations) for the measurements). This
locks memory 256 MiB at a time until the driver refuses, records what it learned, and prints
which MoE flags that calls for.

It records one thing: a cap the driver refused at. That figure is this host's, and `ft serve`
plans `--moe-cpu-layers auto` against it, as do `--moe-bank-ram auto` and the web console's
recommendation. A ladder that merely ran out of guest or host RAM -- what happens on every
Windows 11 host measured so far -- records nothing, and the 40%-of-guest-RAM estimate stands.

Do not read the figure such a run prints as a budget. It is what one process held for a moment
with nothing else running; raising `FREETOKEN_PIN_BUDGET_GB` to match it pinned a model's whole
bank set on one host, reached "Scheduler is idle", served no token in 180 s and took the guest
down with it. Pinned pages are never reclaimed.

It stops at the budget a start would plan against and searches no higher, because that is the
only range where the answer changes anything. A cap above the budget is irrelevant -- nothing
plans for more than the budget either way. A cap below it is the case that breaks a start, and
that is the case this finds: on the Windows 10 host in [kai.md](kai.md#known-limitations) the
driver refused at 1 GiB against a 9.6 GiB budget, well inside the search. Climbing past the
budget would answer a question nobody asks, and the bytes are real and never reclaimed. So a run
holds, for a moment, what a server holds for hours -- and no more. `--ceiling` raises it, and
should not.

Unlike `ft doctor disk` it needs a GPU, because only CUDA can answer. Run it with no server up:
the cap is a quota shared by every process, so a server already holding part of it makes the
answer smaller than the host's.

The record lives in `~/.cache/freetoken/pin_cap.json` (`FREETOKEN_PIN_CAP_FILE`), keyed by kernel
build and guest RAM, so changing `.wslconfig` `memory=` asks for a new measurement rather than
reusing the old one.

The console's benchmark takes the same measurement as its first step and writes it to the same
place, so a machine that has been benchmarked needs nothing from this command. It is here for
getting the figure without a benchmark -- and for `--no-measure`, which says what is on record.

## ft bench bw

```bash
ft bench bw --model /path/to/model.gguf   # every MoE layer kind of a checkpoint (GGUF or HF)
ft bench bw                               # canonical geometry per expert format
ft bench bw --gpu 1                       # a specific GPU (UUID or nvidia-smi index, as for ft serve)
```

Measures host-RAM vs PCIe bandwidth with the real cpu/offload MoE kernels and writes one
row per MoE layer kind, which `ft serve --moe-strategy hybrid --moe-hybrid-max-fetch -1` reads
to split each layer's misses.

- One profile per GPU, at `~/.cache/freetoken/benchbw/<gpu-uuid>.json`; a profile from other
  hardware or another profile version is ignored.
- A row's key is the layer's CPU format and options, expert shape, top_k and CPU worker
  threads; a layer without an exact row keeps a fetch cap of 1. Bench with the same
  `--cpu-threads` as the server's `--moe-cpu-threads`.
- Each run replaces the rows it benched and keeps the others.
- What to measure: `--model` (checkpoint paths or presets), `--dtype`, `--formats`, `--isa`.
- `--threshold` (default 2.0) sets each row's `recommended`: hybrid when CPU bandwidth beats
  PCIe by that factor.

On NVLink-C2C hosts, see [models.md](models.md#nvlink-c2c-hosts-gh200--gb200)
for `FREETOKEN_H2D_BLOCKS_PER_BANK` if `PCIe-gather` sits well below the linear H2D ceiling.

## ft bench serve

```bash
ft serve --model <path> --enable-cache-report --enable-timings-report [options]   # in one terminal
ft bench serve --workload aime --save main.json                                     # in another
```

The standard end-to-end speed number for PRs and issues. It only sends requests to a running
server (`--base-url`, default `http://127.0.0.1:1919`); how the server is launched is part of
the report. `--backend` picks the endpoint, with the names `vllm bench serve` uses: `openai`
(default) sends the raw prompt to `/v1/completions`, `openai-chat` sends it as a user message to
`/v1/chat/completions`, so the chat template applies. Without the template a reasoning model
may not stop on its own, so `aime` / `gsm8k` outputs tend to run to `--output-len`.

Launch requirements:

- `--enable-cache-report --enable-timings-report`.
- The default `--cache-type radix`. The bench flushes the prefix cache before each batch, so no
  batch reuses an earlier one; requests in the same batch can still share the chat-template
  prefix, which the hit warning reports.
- A single-GPU server: the prefix-cache flush is not supported under `--tp` > 1.
- `--moe-strategy hybrid`: run `ft bench bw --model <same checkpoint>` first. Without its row a
  layer fetches at most 1 expert per step and hybrid looks slow.
- MoE offload / hybrid: state the expert-cache size (`--moe-cache-size` or `--moe-cache-rate`).
- One server on an otherwise idle GPU. For an A/B, launch both sides with the same flags.

Workloads (`--workload`):

| Workload | Prompts | Output |
|---|---|---|
| `aime` (default) | AIME 2025 problems | natural stop, `--output-len` cap (default 2048) |
| `gsm8k` | GSM8K test questions | natural stop, `--output-len` cap (default 2048) |
| `random` | random token ids decoded to text, `--input-len` tokens (default 8192) | exactly `--output-len` tokens (default 128) |

Use `aime` / `gsm8k` for decode on MoE offload / hybrid and with speculative decoding: expert
routing and draft acceptance depend on real text. `random` suits prefill and fused MoE, and warns
on a MoE model.

- `--bs` requests are sent at once (default 1; 4 covers multi-request use). `--num-prompts`
  (default 10 x bs) prompts in dataset order, the same set on every run (AIME has 30 problems,
  so larger runs repeat them in later batches). One warmup batch runs first.
- `--ignore-eos` makes `aime` / `gsm8k` generate exactly `--output-len` tokens.
- Sampling is the checkpoint's recommendation (the server's default); `--save` records it.
- `--dataset-path` reads a local jsonl instead of the download (`problem` field for aime,
  `question` for gsm8k).
- `random` decodes token ids with the model's tokenizer, read from the server's model path
  (`/v1/models`); pass `--tokenizer` when the bench runs on another machine.

Metrics:

- Prefill and decode tok/s are the server's per-request `timings` (`prompt_per_second`,
  `predicted_per_second`, the llama.cpp definitions), averaged over requests as llama.cpp's
  speed-bench does. Prefill counts only tokens not served from the prefix cache.
- Prefill tok/s depends on the prompt length: `aime` / `gsm8k` prompts are a few hundred tokens,
  so their prefill is mostly fixed cost. Measure prefill with `random --input-len 8192` (or
  16k / 32k), and always report the input length with the number. A prompt longer than the
  server's `--max-extend-tokens` (default 8192) prefills in more than one step, so 8192 tokens
  plus the chat template (`openai-chat`) is slower per token than 8192 raw tokens.
- With speculative decoding: acceptance rate and acceptance length (tokens per verify step).

Latencies are measured at the client and follow `vllm bench serve`: TTFT, TPOT, ITL in ms,
`output_throughput`. TPOT is the decode time per token (1000 / TPOT is a decode tok/s too);
ITL is the gap between streamed chunks, whose tail shows stalls.
`--save` writes the summary, the run settings and every request's numbers as JSON.
For an A/B, run the same command against both servers and compare the two results.

