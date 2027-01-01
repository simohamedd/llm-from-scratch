# 🧠 LLM From Scratch

**Build a modern Large Language Model from zero — tokenizer, Transformer, pre-training, sampling,
LoRA fine-tuning, DPO alignment, quantization and an OpenAI-compatible API — in ~1,000 lines of
readable PyTorch. Then use it like any other LLM.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simohamedd/llm-from-scratch/blob/main/notebooks/colab_course.ipynb) — run the whole course on a free GPU, no install.

The repo keeps itself current: a weekly **LLM Radar** bot tracks new releases across the LLM
ecosystem and new arXiv papers, and opens a Pull Request with what changed.
→ see [`docs/LLM_RADAR.md`](docs/LLM_RADAR.md)

---

## 🗺️ The course

| # | Chapter | You build | Code | Branch |
|---|---|---|---|---|
| 1 | [Tokenization](docs/01-tokenizer.md) | byte-level BPE (GPT-4 style) | `llm/tokenizer.py` | `chapter/01-tokenizer` |
| 2 | [The Transformer](docs/02-transformer.md) | Llama-style decoder: RMSNorm, RoPE, GQA, SwiGLU, KV cache | `llm/model.py` | `chapter/02-transformer` |
| 3 | [Pre-training](docs/03-pretraining.md) | data pipeline, AdamW, warm-up + cosine, bf16, checkpoints | `llm/trainer.py` | `chapter/03-pretraining` |
| 4 | [Inference](docs/04-inference.md) | greedy / temperature / top-k / top-p, streaming | `llm/generate.py` | `chapter/04-inference` |
| 5 | [Fine-tuning](docs/05-finetuning.md) | chat template, SFT, **LoRA**, **DPO** | `llm/lora.py`, `llm/finetune.py` | `chapter/05-finetuning` |
| 6 | [Serving](docs/06-serving.md) | int8 quantization, **OpenAI-compatible API** with SSE streaming | `llm/serve.py`, `llm/quantize.py` | `chapter/06-serving` |
| 7 | [Apps](docs/07-apps.md) | RAG, tool use, agents, MCP on top of your model | `llm/rag.py`, `llm/tools.py` (MCP 🚧) | `chapter/07-apps` |
| + | [Mixture of Experts](docs/advanced/mixture-of-experts.md) | router, top-k experts, load-balancing loss | `llm/moe.py` | `develop` |
| + | [Shared experts & aux-loss-free balancing](docs/advanced/deepseek-moe.md) | always-on shared experts, bias-only routing balance (DeepSeek-V3) | `llm/moe.py` | `develop` |
| + | [QK-norm & soft-capping](docs/advanced/qk-norm-softcap.md) | RMSNorm on Q/K heads, tanh logit caps (training stability) | `llm/stability.py` | `develop` |
| + | [Sliding-window attention](docs/advanced/sliding-window-attention.md) | banded local attention, local/global layers, rolling KV cache | `llm/sliding_window.py` | `develop` |
| + | [Multi-head Latent Attention](docs/advanced/multi-head-latent-attention.md) | compressed latent KV cache, decoupled RoPE, weight absorption (DeepSeek) | `llm/mla.py` | `develop` |
| + | [MLA query compression & merged weights](docs/advanced/mla-decoding.md) | low-rank queries, precomputed absorbed matrices for faster decoding (DeepSeek) | `llm/mla.py` | `develop` |
| + | [RoPE scaling (PI / NTK / YaRN)](docs/advanced/rope-scaling.md) | run past the training length: interpolated frequencies, YaRN ramp + temperature | `llm/rope_scaling.py` | `develop` |
| + | [Gated attention](docs/advanced/gated-attention.md) | query-dependent sigmoid gate on each head's attention output before W_o (Qwen3-Next, NeurIPS 2025 best paper), headwise or elementwise, plus tools to measure attention sinks and massive activations; measured on nano: val loss −0.031 (headwise, +0.3 % params) / −0.049 (elementwise) on 2 seeds, at a 3.3× learning rate max residual activation 166 → 84–108 — no attention sink exists at this scale to remove | `llm/gated_attention.py` | `develop` |
| + | [Learned attention sinks](docs/advanced/attention-sinks.md) | one learned softmax logit per head that attends to nothing (gpt-oss), shown to be a head-wise gate sigmoid(logsumexp − s); measured on nano against the Qwen gate: no measurable effect at this scale (val loss +0.002 / −0.001 at normal / 3.3× LR, 2 seeds) while the head-wise gate gives −0.031 / −0.055 | `llm/attention_sinks.py` | `develop` |
| + | [Gated DeltaNet hybrid](docs/advanced/gated-deltanet.md) | linear attention with a delta-rule fast-weight memory and a decay gate (Qwen3-Next, Kimi Linear): chunkwise-parallel training (triangular solve) = token-by-token recurrence, short causal conv, 3:1 DeltaNet:attention stack, fixed-size recurrent state instead of a KV cache; measured on nano: val loss −0.092 (hybrid) / −0.098 (all DeltaNet) on 2 seeds vs −0.037 for a parameter-matched wider-FFN control, cache at 32k tokens 64 MiB → 16 MiB / 82 KiB, 2.4–2.9× slower steps on CPU | `llm/gated_deltanet.py` | `develop` |
| + | [Recall & long-context evaluation](docs/advanced/recall-eval.md) | multi-query associative recall (Zoology MQAR) with queries drawn with replacement (no elimination shortcut), exact-recall accuracy past the training length and as pairs approach the state size, next-token loss on 1×/2×/4× windows; measured on 2 seeds: all three variants ≈100 % at the training length, at 8× attention drops to 54 % while the 3:1 hybrid and all-DeltaNet stay ≥ 99.9 %, at 32 pairs (= d_k) the hybrid keeps 65 % vs 62 % all-DeltaNet; on Tiny Shakespeare at 4× context attention loses +0.61 nats, the DeltaNet models none | `llm/recall.py`, `scripts/recall_experiment.py` | `develop` |
| + | [Kimi Delta Attention](docs/advanced/kda.md) | Gated DeltaNet with one decay gate per key channel instead of per head (Kimi Linear): `S ← (I − βkkᵀ) Diag(α) S + βkvᵀ`, low-rank channel gate, chunked form with a per-channel pairwise decay tensor (stable, 16-token chunks) = token loop, reduces exactly to Gated DeltaNet when channels agree; measured on nano (2 seeds): all-KDA −0.019 vs all-DeltaNet on both seeds (best model, +3.3 % params), 3:1 hybrid mixed (−0.007 mean), 1.4× slower steps on CPU, same state size | `llm/kda.py` | `develop` |
| + | [Two-level KDA chunks](docs/advanced/kda-two-level.md) | 64-token chunks for Kimi Delta Attention without overflow: explicit per-channel decay inside 16-token sub-chunks, `exp(Γ_t − Γ_j) = exp(Γ_t − Γ_s)·exp(Γ_s − Γ_j)` (both ≤ 1) turns the blocks between sub-chunks into plain matmuls; same numbers as the token loop; measured on CPU: 0.95× at 128 tokens, 1.10× at 512, 1.50× at 2,048 (fwd+bwd); 4 exact-equivalent kernels spread 0.026 in final nano loss — a noise floor larger than the KDA gain | `llm/kda.py` | `develop` |
| + | [KDA output gate](docs/advanced/kda-output-gate.md) | Kimi Linear's low-rank sigmoid gate `sigmoid(W_up W_down x + b)` on the KDA output instead of full-rank `SiLU(W_z x)`, opt-in `kda_out_gate` + `kda_out_gate_bias`; measured on nano (3 seeds): sigmoid gates +0.13 / +0.17 worse when the gate starts half open (bias 0), a tie with SiLU (−0.009, within noise) and 3.3 % fewer params once the bias starts at −3 — initialisation, not the gate, decided it | `llm/kda.py` | `develop` |
| + | [DeepSeek Sparse Attention](docs/advanced/sparse-attention.md) | a lightning indexer (few ReLU heads, one shared key) scores every earlier token and each query attends only to its top-k keys (DeepSeek-V3.2), indexer trained by KL distillation from the dense attention with detached input, optional dense warm-up, decoding gathers just the k keys; measured on nano (2 seeds): the indexer keeps 73–89 % of the dense attention mass vs 68–83 % for the k most recent keys, val loss a tie with dense (−0.026 at k=32 and k=16) — but a plain sliding window of the same size is better at 128 tokens (−0.042 / −0.049) | `llm/sparse_attention.py` | `develop` |
| + | [DSA vs sliding window on long-range recall](docs/advanced/dsa-recall.md) | same budget of 16 keys per query on MQAR at length 128, where the needed pair is up to 110 tokens back; recall split by query→key distance (`recall_by_distance`); measured: when the lookup is learned, DSA + 300 dense warm-up steps matches dense attention (99.9 % vs 100 %, 99.8 % beyond 64 tokens) while the window stays at guessing level (18 %), DSA without warm-up never finds the pairs, and dense attention itself only formed the induction head on 1 of 3 seeds in 2,000 steps | `llm/recall.py`, `scripts/recall_experiment.py` | `develop` |
| + | [DSA without a dense warm-up: exploration](docs/advanced/dsa-explore.md) | the indexer's KL only covers keys it already picked, so DSA sparse from step 0 never finds far keys; two opt-in fixes: `dsa_explore=n` (n random extra causal keys per query in training) and `dsa_kl_target="all"` (distil the indexer on all keys); measured on MQAR length 128, k=16: 16 explored keys learn the lookup with no dense step (99.8 %, and better past the training length than the warm-up: .764 vs .679 at 4×), 4 or 8 explored keys and the all-keys KL stay at guessing level (~.21); seeds where dense attention fails still fail | `llm/sparse_attention.py`, `scripts/recall_experiment.py` | `develop` |
| + | [DSA exploration schedule + stored-pair probe](docs/advanced/dsa-explore-schedule.md) | `TrainConfig(dsa_explore_anneal=N)` decays the random exploration keys linearly to 0 (`explore_at`), and `stored_pair_probe` checks per layer whether the indexer picks each recall query's answer and whether the dense attention looks there; measured on MQAR length 128, k=16 (seed 0): the threshold is between 8 (.215) and 12 random keys (1.000); 32 → 0 over 500 steps or 16 → 0 over 1,000 steps (4 extra keys on average, like the failing explore 4) reach 99.8 % and extrapolate at least as well as constant explore 16 (.775 / .816 vs .764 at 4×); the all-keys-KL model's indexer does pick the answers, but its trunk never forms the induction head (dense mass on the answer .12 vs .84–.87) | `llm/sparse_attention.py`, `llm/recall.py`, `llm/trainer.py` | `develop` |
| + | [DSA on top of MLA](docs/advanced/dsa-mla.md) | DeepSeek-V3.2's actual pairing: `mla_kv_rank` + `dsa_topk` puts a lightning indexer in front of every MLA layer (partial RoPE on the index heads, KL target from the latent-space logits q_lat·c + q_rope·k_rope); decoding gathers only the k selected latents out of the cache for the absorbed attention (merged or not); measured on nano-MLA (d_c 64, seed 0): k=16/32 within ±0.005 of dense MLA (2.8753–2.8818 vs 2.8802), indexer keeps .74–.84 of the dense mass vs .64–.77 for the k most recent; decoding reads 1.9–2.4× fewer cached numbers but is ~2× slower on CPU at this size; on MQAR the MLA trunk itself never learned the lookup (.21–.22), so DSA had nothing to find | `llm/mla.py`, `llm/sparse_attention.py` | `develop` |
| + | [DSA training dynamics](docs/advanced/dsa-training-dynamics.md) | `train(..., on_step=fn)` + `ProbeLogger` record the MQAR probes every N steps (accuracy, dense attention mass on the answer per layer, and what the indexer picks: `stored_hit`, `pairs_share`, `local_share`) without changing the run (bit-identical weights); measured on MQAR length 128, k=16 (seed 0): with explore 16 → 0 the induction head forms at step 700, the same step as dense attention; in the failing DSA runs layer 1's indexer already holds the stored value for 99–100 % of queries from step 100, but indexer and attention agree too early (`kept_mass` .90 by step 300) on a plateau with ≈ 1/8 of the mass on the answer, while the successful run's agreement jumps .41 → .95 only as the head forms | `llm/recall.py`, `llm/trainer.py` | `develop` |
| + | [Why plain MLA does not learn MQAR](docs/advanced/mla-recall.md) | A previous-token probe (`previous_token_mass`, `--prev-token`: a value token's attention on the token before it, best head per layer) + `scripts/mla_recall_ablation.py` (patches `MLAttention` one piece at a time); measured on MQAR length 128 (seed 0, 2,000 steps): GQA 1.000 with a layer-0 previous-token head (.58) from step 750; MLA stays at .20–.22 with 32 RoPE dims, lr 3e-3, 4,000 steps or d_c 128 and never builds one (≤ .20); it learns (.998) only with the latent out of both K and V *and* a 32-dim rotary key — each alone fails | `llm/recall.py`, `scripts/mla_recall_ablation.py` | `develop` |
| + | [MLA on MQAR, part 2a: split K / V latents + seed control](docs/advanced/mla-split-kv.md) | Opt-in `mla_split_kv` (one RMSNorm'd latent each for keys and values, 2× cache; built as one latent with a block-masked up-projection so absorption, merged weights and DSA decoding still work) and `mla_up_std` (init std of `W_uk` / `W_uv`); measured on MQAR length 128, 2,000 steps: neither nor both gets MLA off the plateau (.20–.21, seed 0), and the seed control shows GQA itself learns on only 2 of 5 seeds (MLA 0 of 5) — but MLA never builds even a partial previous-token head (≤ .23) while every GQA seed does (≥ .32) | `llm/mla.py` | `develop` |
| + | [MLA on MQAR, part 2b-i: a reliable MQAR yardstick](docs/advanced/mqar-reliability.md) | `seed_reliability` (learn count per variant over seeds + Wilson 95 % interval, printed by `recall_experiment.py` for >1 seed), `--data-seed` / `--init-seed` (pin batch order or initialisation) and `--warmup`; measured for GQA: length 128 / 8 pairs is a coin flip (4 of 11 runs, set jointly by init and batch order; 4,000 steps + longer warm-up does not rescue a failing seed), 4 pairs is worse (0 / 5, stuck at .31), length 64 / 8 pairs learns on 9 / 10 seeds in 2,000 steps and the late tenth reaches .969 in 3,000 — the yardstick for the MLA comparison | `llm/recall.py` | `develop` |
| + | [MLA on MQAR, part 2b-ii: MLA vs GQA over ten seeds](docs/advanced/mla-vs-gqa-seeds.md) | `fisher_exact` (two-sided Fisher exact test on two seed counts, printed against the first variant by `recall_experiment.py`), per-parameter lr multipliers (`configure_optimizer(lr_mults=…)`, `TrainConfig.lr_mults`, MLA modifier `-latentlr<M>`); measured at length 64 / 8 pairs / 3,000 steps: GQA learns on 10 / 10 seeds, `mla32r32`, `-split`, `-upinit` and a 3× latent lr on 0 / 10 each (p ≈ 1.1e-5), no MLA run builds a previous-token head (≤ .21 vs GQA .64–.83) | `llm/recall.py`, `llm/model.py` | `develop` |
| + | [MLA on MQAR, part 2b-iii-a: gated content logits, and the values are the blocker](docs/advanced/mla-nope-gate.md) | `mla_nope_gate` (learned per-head scale on MLA's content logits, initialised at 0 — exact on the naive, absorbed and merged paths; modifier `-nopegate`, `--mla-nope-gate`); measured on the yardstick: the gate learns on 0 / 5 seeds, removing the content logits too (`nonope` 0 / 5), while taking the latent out of the values learns on 4 / 5 (p = .048) — the values, not the content logits, block the previous-token head | `llm/mla.py` | `develop` |
| + | [MLA on MQAR, part 2b-iii-b-1: an annealed value skip](docs/advanced/mla-value-skip.md) | `mla_v_skip` (training scaffold: values + alpha · W_vx x, alpha held at 1 then annealed to 0 so the trained model is plain MLA — cache, absorption and merged weights unchanged; `TrainConfig(mla_v_skip_hold, mla_v_skip_decay)`, modifier `-vskip<H>d<D>`, `--mla-v-skip`); measured on the yardstick with the content gate: MLA with the latent in K and V learns MQAR for the first time, on 4 / 10 seeds (plain MLA 0 / 10, p = .087; GQA 10 / 10), and every head that formed survived the anneal; no help on Tiny Shakespeare (3.209 vs 3.066) | `llm/mla.py` | `develop` |
| + | [MLA on MQAR, part 2b-iii-b-2a: where the values come from](docs/advanced/mla-value-paths.md) | `llm/value_probe.py` (per-layer energy share of the value skip vs the latent values, value-weight gradients at init; `ProbeLogger(value_norms=True)`, `--value-norms`, `scripts/value_path_probe.py`); measured: a never-annealed skip still fails seeds 2 and 3 (0 / 2, where the latent-free ablation learns both), so the anneal is not what loses them; on the learning seed the latent values grow in layer 2 as the head forms, on the failing one the skip only grows (share → .89); the value-weight gradient at init does not separate learners from failures | `llm/value_probe.py` | `develop` |
| + | [MLA on MQAR, part 2b-iii-b-2b: values that start as pure skip](docs/advanced/mla-uv-zero.md) | `mla_uv_init="zero"` (W_uv starts at 0, no RNG used, every other weight unchanged) and `mla_uv_ramp` (latent values scaled by 1 − alpha, handed in as the skip anneals; exactly plain MLA at alpha = 0); modifiers `-uvzero` / `-uvramp`, `--mla-uv-zero` / `--mla-uv-ramp`; measured: seeds 2 / 3 still fail with all three (0 / 2 each, also with values that are pure `W_vx x` for 3,000 steps), so `W_uv c` in the values is not the blocker — the keys or the value-matrix draw are; seed 0 forms the head with no latent values at all (step 500); Tiny Shakespeare 3.080 (ramp) / 3.117 (zero) vs scaffold 3.209 and plain MLA 3.066 | `llm/mla.py` | `develop` |
| + | [MLA on MQAR, part 2b-iii-b-2c: keys vs the init draw](docs/advanced/mla-key-side.md) | `mla_nope_gate_frozen` (content gate fixed at 0: no content logits) and `ablation_init` / `load_ablation_init` (start the scaffold from the `nonope+vx` ablation's exact init, or only its value matrices / only the rest); modifiers `-gatefreeze` / `-abinit` / `-abinitvx` / `-abinittrunk`, `--mla-nope-gate-frozen`; measured: on seeds 2 / 3 the frozen gate still fails (0 / 2), the ablation's init learns both with either gate (head at step 500), and so does either half of it alone — the keys are not the blocker, the failing seeds are one unlucky joint draw | `llm/mla.py` | `develop` |
| + | [Muon optimizer](docs/advanced/muon.md) | momentum + Newton-Schulz orthogonalisation for matrix weights, AdamW for the rest (Kimi K2, Moonlight) | `llm/muon.py` | `develop` |
| + | [Warmup-Stable-Decay schedule](docs/advanced/wsd-schedule.md) | constant LR plateau + short final decay (linear / cosine / 1-sqrt), budget-free training (MiniCPM, SmolLM2) | `llm/schedules.py` | `develop` |
| + | [Gradient checkpointing](docs/advanced/gradient-checkpointing.md) | drop block activations in forward, recompute them in backward via saved-tensor hooks (2–2.6× less peak memory, identical gradients) | `llm/checkpointing.py` | `develop` |
| + | [Multi-GPU data-parallel training](docs/advanced/distributed-training.md) | `torchrun`, broadcast weights, bucketed gradient all-reduce (= one big batch), rank-0 logging / checkpoints | `llm/distributed.py` | `develop` |
| + | [Multi-token prediction](docs/advanced/multi-token-prediction.md) | DeepSeek-V3 sequential MTP modules: predict tokens 2..D+1 ahead with shared embedding/head, train-only extra loss | `llm/mtp.py` | `develop` |
| + | [MTP self-speculative decoding](docs/advanced/mtp-speculative-decoding.md) | MTP heads draft the next tokens, one main pass verifies them (rejection sampling, cache rollback); greedy output identical to plain | `llm/speculative.py` | `develop` |
| + | [Draft-model speculative decoding](docs/advanced/draft-model-speculative-decoding.md) | a small model with the same tokenizer drafts K tokens, the big one verifies them in one pass (exact target distribution, both caches rolled back) | `llm/speculative.py` | `develop` |
| + | [Batched generation](docs/advanced/batched-generation.md) | many prompts at once: left padding, key-padding attention mask (RoPE needs no fix), per-row stop; greedy output identical, ~10× tokens/s at batch 32 on CPU | `llm/batching.py` | `develop` |
| + | [int4 group-wise quantization](docs/advanced/int4-quantization.md) | GGUF Q4_0 / Q4_1: one fp16 scale per 32 weights, two codes per byte; 4.5 bits / weight, Linears 7× smaller than fp32 with no measurable loss change at this scale | `llm/quantize.py` | `develop` |
| + | [Prefix caching](docs/advanced/prefix-caching.md) | reuse the KV cache of the longest prompt prefix seen before (repeated system prompts, multi-turn history): 78–90 % fewer prefilled tokens, up to 3.3× faster time-to-first-token, identical output; `--prefix-cache N` in the server | `llm/prefix_cache.py` | `develop` |
| + | [GRPO reasoning RL](docs/advanced/grpo.md) | sample a group per prompt, group-relative advantages, clipped ratio + k3 KL, verifiable reward (2-digit addition); DAPO / Dr. GRPO loss variants | `llm/grpo.py` | `develop` |
| + | [QLoRA](docs/advanced/qlora.md) | LoRA on a frozen 4-bit base: NF4 quantile levels, double-quantized scales (4.2 bits / weight), adapters on all linears, exact merge; frozen weights 4.7× smaller, loss within noise of fp32 LoRA | `llm/qlora.py` | `develop` |
| + | [Evaluation](docs/advanced/evaluation.md) | deterministic strided perplexity + bits per byte, LAMBADA-style last-word exact match, 4-way cloze multiple choice by log-likelihood (acc / acc_norm); `scripts/evaluate.py` compares checkpoints in one table | `llm/evaluate.py` | `develop` |
| + | [RAG over local documents](docs/advanced/rag.md) | line-aware chunking, mean-pooled hidden-state embeddings (centred cosine), BM25, hybrid RRF, prompt stuffing within the context budget; measured: BM25 beats the nano LM's own embeddings ~3× on an inverse-cloze retrieval task | `llm/rag.py` | `develop` |
| + | [Tool calling & agent loop](docs/advanced/tool-calling.md) | OpenAI `tools` / `tool_calls` in the server, Hermes-style `<tool_call>` JSON, SFT that trains only the assistant's calls and answers, a `run_agent` loop over HTTP; measured: a 0.77M model answers 100 % of held-out 2-digit add/sub/mul via a calculator tool vs 4 % from its weights | `llm/tools.py` | `develop` |
| + | [MCP: tools from another process](docs/advanced/mcp.md) | the Model Context Protocol from scratch: JSON-RPC 2.0 over stdio, `initialize` / `tools/list` / `tools/call`, protocol errors vs `isError` tool errors, schema-checked arguments, a client with timeouts that turns any MCP server's tools into `run_agent` tools; measured: 300/300 identical agent transcripts, ~90 µs per call vs ~65 ms per model turn | `llm/mcp.py` | `develop` |
| + | [Multi-step agent & error recovery](docs/advanced/multistep-agent.md) | chained tool calls (step 2 uses step 1's result), SFT with injected tool failures (timeouts, wrong tool name, wrong arguments) where the mistaken call is loss-masked and only the recovery is trained, a seeded flaky-tool / corrupted-call harness; measured: recovery from one error 0 % → 88–90 %, 2-step accuracy under flaky tools 54 % → 78 % | `llm/multistep.py` | `develop` |
| + | [safetensors + Hugging Face export](docs/advanced/safetensors-export.md) | the safetensors file format written and read from scratch, Llama / Qwen3 parameter names, the interleaved → rotate-half RoPE row permutation, `config.json` (incl. YaRN), fp16 / bf16 export; measured: `transformers` reproduces our logits to 1e-5 with identical greedy text, bf16 halves the file at +0.001 ppl, skipping the permutation silently gives ppl 17 → 50 | `llm/export.py` | `develop` |
| + | [Hugging Face `tokenizer.json`](docs/advanced/hf-tokenizer.md) | our byte-level BPE as a `tokenizers` pipeline: GPT-2 byte→printable map, rank-ordered merges, special tokens as `added_tokens`, the split regex translated from Python `re` to Oniguruma class by class, a Jinja chat template; measured: `AutoTokenizer` gives identical ids on all 61,975 validation tokens and `transformers` alone reproduces our greedy text; a naively pasted regex splits 3,508 assigned code points differently (wrong ids on Arabic with harakat) | `llm/hf_tokenizer.py` | `develop` |
| + | [Whole course on Colab](docs/advanced/colab.md) | one notebook that runs every chapter end to end on a free T4 (falls back to a CPU-sized run): tokenizer → pre-training → sampling → LoRA-SFT + DPO → quantization → OpenAI-compatible server → RAG + tool calling → evaluation → HF export → an advanced-flag experiment; `scripts/run_notebook.py` executes any notebook headlessly (`!` / `%cd` / `%pip`), so a test runs it end to end on every commit | `notebooks/colab_course.ipynb`, `scripts/run_notebook.py` | `develop` |
| + | [Multilingual tokenization](docs/advanced/multilingual-tokenizer.md) | the same content in English / French / Arabic on a verse-aligned parallel corpus: tokens per verse, parity vs English, fertility, vocab share per script, temperature-sampled language mixes (p ∝ n^α), a BPE trainer with identical merges 100× faster; measured: an English-only tokenizer leaves Arabic at raw bytes (parity 3.6 at vocab 2,048), a shared one brings it to 0.74 and lowers bits per byte in all three languages | `llm/multilingual.py`, `scripts/multilingual_tokenizer.py` | `develop` |
| + | [Keeping harakat inside words](docs/advanced/harakat-split.md) | opt-in `split_pattern="marks"`: the split regex lets Unicode combining marks (Arabic harakat, NFD accents, Indic vowel signs) continue a word instead of cutting it at every mark; identical splits on text without marks, exported to `tokenizer.json` with identical `tokenizers` splits; measured on the fully vocalised Quran: 94 % of words cut → 0 %, tokens per word 6.74 → 1.79 at vocab 4,096 (the default stops learning merges at 359), nano LM bits per byte 0.86 → 0.73 at equal steps (the default matches it given 2.35× the steps) | `llm/tokenizer.py`, `scripts/harakat_tokenizer.py` | `develop` |

Each `chapter/*` branch contains the project **only up to that chapter**, so you can check one
out and build the next piece yourself, then compare with the next branch.

## ⚡ Quick start (≈5 minutes on a laptop CPU)

No local setup? Open [`notebooks/colab_course.ipynb`](notebooks/colab_course.ipynb) in Colab
(badge above) and *Run all* — it runs every step below and the later chapters too.

```bash
git clone https://github.com/<you>/llm-from-scratch && cd llm-from-scratch
pip install torch && pip install -r requirements.txt

python scripts/prepare_data.py                       # 1. download Tiny Shakespeare + train tokenizer
python scripts/train.py --preset nano --steps 600    # 2. pre-train (~2.5 min CPU)
python scripts/chat.py                               # 3. generate text
python scripts/finetune.py --dpo data/dpo_example.jsonl   # 4. LoRA-SFT + DPO -> assistant
python -m llm.serve --ckpt checkpoints/sft.pt        # 5. serve at http://localhost:8000/v1
```

Reference run (nano, 0.9M params, CPU): validation perplexity **512 → 15** in 600 steps, then:

```
ROMEO:
O, I say, there is advoces marry of earth.
Come, poor tremble friend! My rust and wrinks ...
```

After SFT, `"Say hello."` → `"Hello! How can I help you today?"`

## 🔌 Use it like any LLM

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
print(client.chat.completions.create(
    model="tiny-llm", messages=[{"role": "user", "content": "What is LoRA?"}]
).choices[0].message.content)
```

Or straight from Python:
```python
from llm.trainer import load_checkpoint
from llm.tokenizer import BPETokenizer
from llm.generate import generate
model = load_checkpoint("checkpoints/best.pt")
tok = BPETokenizer.load("checkpoints/tokenizer.json")
print(generate(model, tok, "JULIET:", max_new_tokens=100, temperature=0.8, top_p=0.95))
```

## 🏗️ Architecture

```mermaid
flowchart LR
    T[Text] --> TK[BPE tokenizer] --> E[Embedding]
    E --> B1[Block 1] --> BN[Block N] --> N[RMSNorm] --> H[LM head] --> L[Next-token logits]
    subgraph Block
      direction TB
      a[RMSNorm] --> at[GQA attention + RoPE + KV cache] --> r1((+))
      r1 --> b[RMSNorm] --> f[SwiGLU FFN] --> r2((+))
    end
```

## 🌿 Branches

| Branch | Purpose |
|---|---|
| `main` | stable, complete, all tests green |
| `develop` | integration branch — features and Radar PRs land here first |
| `chapter/01-tokenizer` … `chapter/07-apps` | step-by-step snapshots of the course |
| `feature/grpo-reasoning` | 🚧 GRPO reinforcement learning for reasoning |
| `feature/speculative-decoding` | proposal for draft-model speculative decoding (implemented on `develop`) |
| `feature/rag-agent` | proposal for RAG + tool-calling agent (RAG, tool calling and MCP all implemented on `develop`) |
| `radar/weekly-update` | created automatically by the LLM Radar bot |

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow.

## 🗓️ Daily improvements

A scheduled job adds one new technique every day from [`ROADMAP.md`](ROADMAP.md) — built from
scratch, tested, documented, and pushed to `develop`. See [`CHANGELOG.md`](CHANGELOG.md) for what landed.

## 📡 Staying up to date

`.github/workflows/llm-radar.yml` runs every Monday (or on demand):
1. checks the latest release of ~25 key tools (vLLM, llama.cpp, PEFT, TRL, Unsloth, FlashAttention, MCP, ...)
2. pulls the newest LLM papers from arXiv
3. regenerates [`docs/LLM_RADAR.md`](docs/LLM_RADAR.md) and opens a PR into `develop` listing every new release, linked to the chapter it relates to

Add a tool to follow in [`radar/watchlist.json`](radar/watchlist.json).

## 🧪 Tests
```bash
pytest -q tests     # tokenizer round-trip, KV-cache == full forward, loss decreases,
                    # LoRA merge is exact, int8 ≈ fp32, API returns OpenAI format
```

## 📚 Further reading
- Vaswani et al., *Attention Is All You Need* (2017)
- Su et al., *RoFormer: Rotary Position Embedding* (2021)
- Hu et al., *LoRA* (2021) · Rafailov et al., *Direct Preference Optimization* (2023)
- Ainslie et al., *GQA* (2023) · Shazeer, *GLU Variants Improve Transformer* (2020)
- Karpathy, *nanoGPT* / *minbpe* — big inspiration for the teaching style

## License
MIT
