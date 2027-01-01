# Roadmap — daily improvement backlog

A scheduled job works through this list **one item per day**: it takes the first unchecked item,
builds it from scratch with tests and a doc, runs the full test suite, ticks the box, logs it in
[`CHANGELOG.md`](CHANGELOG.md) and pushes to `develop`. `main` is only updated by a human merge.

Rules for every item:
- from scratch in plain PyTorch, readable (~100-300 lines), no new heavy dependencies
- a test in `tests/`, a doc in `docs/advanced/` (or the matching chapter doc), README updated
- the whole suite must pass; if an item can't be finished in one day, split it and do the first part
- if `radar/state.json` / `docs/LLM_RADAR.md` shows a notable new technique, it may be inserted near the top

## Model architecture
- [x] Mixture of Experts FFN with load-balancing loss — `llm/moe.py`
- [x] QK-norm + logit soft-capping (OLMo 2 / Gemma 2 training stability) — `llm/stability.py`
- [x] Sliding-window attention + rolling KV cache (Mistral / Gemma) — `llm/sliding_window.py`
- [x] Multi-head Latent Attention — compressed KV cache (DeepSeek-V2/V3) — `llm/mla.py`
- [x] Shared expert + aux-loss-free load balancing for MoE (DeepSeek-V3) — `llm/moe.py`
- [x] YaRN / NTK RoPE scaling for longer context at inference — `llm/rope_scaling.py`
- [x] MLA query compression + precomputed absorbed weights for faster decoding (follow-up to `llm/mla.py`)
- [x] Gated attention: sigmoid output gate per head (Qwen3-Next, NeurIPS 2025 best paper) + attention-sink / massive-activation probes — `llm/gated_attention.py` (`attn_gate="headwise" | "elementwise"`)
- [x] Learned attention-sink logits per head (gpt-oss) — compare against gated attention with the probes from `llm/gated_attention.py` — `llm/attention_sinks.py` (`attn_sinks=True`)
- [x] Gated DeltaNet linear-attention layers in a hybrid 3:1 stack (Qwen3-Next, Kimi Linear) — constant-size recurrent state instead of a KV cache — `llm/gated_deltanet.py` (`deltanet_ratio=3`; chunkwise + recurrent delta rule, short conv, recurrent-state cache, padded batches)
- [x] Long-context and recall evaluation of the DeltaNet hybrid (follow-up to `llm/gated_deltanet.py`): a synthetic multi-query associative-recall task + eval past the training length — attention vs hybrid 3:1 vs all-DeltaNet — `llm/recall.py` (`mqar_batch`, `MQARDataset`, `recall_accuracy`, `lm_loss_by_length`), `scripts/recall_experiment.py`
- [x] Kimi Delta Attention: channel-wise decay gate in the chunkwise delta rule (Kimi Linear) — follow-up to `llm/gated_deltanet.py` — `llm/kda.py` (`deltanet_gate="channel"`, `chunk_kda`, `KimiDeltaAttention`, `channel_decay_stats`)
- [x] Faster Kimi Delta Attention, part 1: two-level chunking (16-token sub-chunks inside 64-token chunks, decay factored around sub-chunk boundaries) — follow-up to `llm/kda.py` — `llm/kda.py` (`chunk_kda_two_level`, `kda_chunk="two_level"`), `scripts/kda_kernel_benchmark.py`
- [x] Kimi Linear's low-rank sigmoid output gate for KDA layers (part 2 of the item above), judged against a measured noise floor (several chunk sizes / seeds, see `docs/advanced/kda-two-level.md`) — `llm/kda.py` (`kda_out_gate="sigmoid" | "lowrank_sigmoid"`, `kda_out_gate_bias`, `GatedDeltaNet.output_gate`)
- [x] DeepSeek Sparse Attention: lightning indexer + top-k key selection, indexer trained by KL distillation from the dense attention, dense warm-up, gathered top-k decoding (DeepSeek-V3.2; added as a notable 2025 technique because the backlog was empty and the radar page has not run yet) — `llm/sparse_attention.py` (`dsa_topk`, `dsa_index_heads`, `TrainConfig.dsa_dense_steps`, `selection_recall`), `scripts/sparse_attention_experiment.py`
- [x] DeepSeek Sparse Attention on long-range recall: `dsa_topk` vs `sliding_window` of the same size on the MQAR task of `llm/recall.py`, where the needed keys are far back (follow-up to `llm/sparse_attention.py`) — `llm/recall.py` (`query_distances`, `recall_by_distance`), `scripts/recall_experiment.py` (`window<W>` / `dsa<K>` / `dsa<K>-warm<N>` variants, `--distance-edges`)
- [x] DSA without a dense warm-up on recall: let the indexer explore (a few random far keys per query, or KL against the dense attention on all keys) so it finds the stored pairs on its own (follow-up to `docs/advanced/dsa-recall.md`) — `llm/sparse_attention.py` (`dsa_explore`, `dsa_kl_target="all"`, `explore_mask`), variants `dsa<K>-explore<n>` / `dsa<K>-klall`
- [x] DSA exploration schedule: anneal `dsa_explore` from many keys to 0 and find the explored-keys threshold (8 fails, 16 works at k=16), plus `selection_recall` on the all-keys-KL model to check why it fails (follow-up to `docs/advanced/dsa-explore.md`) — `llm/sparse_attention.py` (`explore_at`, `set_explore`, `indexer_masks`), `TrainConfig(dsa_explore_anneal)`, `llm/recall.py` (`answer_positions`, `stored_pair_probe`), variants `dsa<K>-explore<n>-anneal<N>`, `--probe`
- [x] DeepSeek Sparse Attention on top of MLA (DeepSeek-V3.2's actual pairing): the indexer picks which cached latents the absorbed attention reads (follow-up to `llm/sparse_attention.py` + `llm/mla.py`) — `llm/mla.py` (`MLAttention._select`, `latent_logits`), `llm/sparse_attention.py` (`partial_rope`, `indexer_kl_from_logits`, `softmax_attention_blocks`), `scripts/dsa_mla_decode_benchmark.py`, `--mla` / `mla<D>-` variants
- [x] DSA training dynamics: log `stored_pair_probe` during training to find when the induction head forms with exploration and what the indexer picks before that in the failing runs (follow-up to `docs/advanced/dsa-explore-schedule.md`) — `llm/trainer.py` (`train(..., on_step=fn)`), `llm/recall.py` (`ProbeLogger`, `answer_mass`, `selection_layout`, `first_step`), `scripts/recall_experiment.py --probe-every N`
- [x] Why plain MLA does not learn MQAR, part 1: sweep `mla_rope_dim`, lr, steps, `mla_kv_rank` (none helps) + a previous-token probe (MLA never forms the first half of the induction head) + ablations of `MLAttention` (it learns only with the latent out of both K and V *and* a 32-dim rotary key) (follow-up to `docs/advanced/dsa-mla.md`) — `llm/recall.py` (`previous_token_mass`, `ProbeLogger(prev_token=True)`), `scripts/recall_experiment.py` (`mla<D>r<R>`, `--prev-token`), `scripts/mla_recall_ablation.py`
- [x] Why plain MLA does not learn MQAR, part 2a: separate K / V latents and a `1/sqrt(d_c)` init for `W_uk` / `W_uv` as opt-in options, plus a seed control for GQA (it learns on only 2 of 5 seeds, so part 1's GQA-vs-MLA gap is not established at the recall level; MLA never builds a previous-token head on any seed) (follow-up to `docs/advanced/mla-recall.md`) — `llm/mla.py` (`mla_split_kv`, `mla_up_std`, `MLAttention.latent`, `_ukv_weight`), variants `mla<D>[r<R>]-split` / `-upinit`, `scripts/train.py --mla-split-kv --mla-up-std`
- [x] Why plain MLA does not learn MQAR, part 2b-i: find an MQAR setting where GQA learns on every seed — length 128 with 8 pairs is a coin flip (4 / 11 runs, set jointly by init and batch order; 4,000 steps + warm-up 500 does not rescue failing seeds), 4 pairs is worse (0 / 5), length 64 / 8 pairs learns on 9 / 10 seeds at 2,000 steps and the late seed at 3,000 (follow-up to `docs/advanced/mla-split-kv.md`) — `llm/recall.py` (`wilson_interval`, `seed_reliability`), `scripts/recall_experiment.py` (`--data-seed`, `--init-seed`, `--warmup`, reliability summary)
- [x] Why plain MLA does not learn MQAR, part 2b-ii: at length 64, 8 pairs, 3,000 steps (`docs/advanced/mqar-reliability.md`), run GQA and `mla32r32` / `-split` / `-upinit` on seeds 0–9 (+ a higher lr for `w_dkv` / `w_ukv`) and test the gap with a Fisher exact test — GQA 10 / 10, every MLA variant 0 / 10 (p ≈ 1.1e-5) — `llm/recall.py` (`fisher_exact`), `llm/model.py` (`configure_optimizer(lr_mults=…)`), `TrainConfig(lr_mults)`, variant modifier `-latentlr<M>`
- [x] Why plain MLA does not learn MQAR, part 2b-iii-a: a zero-initialised per-head gate on the content logits (0 / 5 — no help) and part 1's ablations rerun on the yardstick: the content logits are not the blocker, the values are (`nonope` 0 / 5 vs `nonope+vx` 4 / 5, p = .048; not the latent's norm, `W_uv`'s init or width) (follow-up to `docs/advanced/mla-vs-gqa-seeds.md`) — `llm/mla.py` (`mla_nope_gate`, `MLAttention.gate_nope`), variant modifier `-nopegate`, `scripts/train.py --mla-nope-gate`
- [x] Why plain MLA does not learn MQAR, part 2b-iii-b-1: a direct value skip from x that is annealed away (alpha 1 → 0, after which the layer is plain MLA again) — with the zero-initialised content gate, MLA with the latent in K and V learns MQAR on the yardstick for the first time (follow-up to `docs/advanced/mla-nope-gate.md`) — `llm/mla.py` (`mla_v_skip`, `MLAttention.w_vx` / `v_skip`, `v_skip_at`, `set_v_skip`), `TrainConfig(mla_v_skip_hold, mla_v_skip_decay)`, variant modifier `-vskip<H>d<D>`, `scripts/train.py --mla-v-skip`
- [x] Why plain MLA does not learn MQAR, part 2b-iii-b-2a: value-path diagnostics — the value skip's energy share per layer during training and the value-weight gradients at init (GQA vs MLA vs `nonope` / `nonope+vx` vs the scaffold, ten seeds), plus a never-annealed skip (`vskip10000d0`) on the failing seeds 2 and 3: still 0 / 2, so the anneal is not what loses them (follow-up to `docs/advanced/mla-value-skip.md`) — `llm/value_probe.py` (`value_parts`, `value_path_norms`, `value_grad_norms`, `mean_value_grad_norms`), `ProbeLogger(value_norms=True)`, `--value-norms`, `scripts/value_path_probe.py`
- [x] Why plain MLA does not learn MQAR, part 2b-iii-b-2b: take `W_uv c` out of the scaffold's values at the start — zero-initialise `W_uv` (or scale it in with the anneal) on the failing seeds 2 / 3, where `nonope+vx` learns and a never-annealed skip does not: still 0 / 2 for all three variants, even with values that are pure `W_vx x` for the whole run (`-vskip10000d0-uvramp`), so `W_uv c` is not the blocker (follow-up to `docs/advanced/mla-value-paths.md`) — `llm/mla.py` (`mla_uv_init="zero"`, `mla_uv_ramp`, `latent_v_scale`), modifiers `-uvzero` / `-uvramp`, `scripts/train.py --mla-uv-zero --mla-uv-ramp`
- [x] Why plain MLA does not learn MQAR, part 2b-iii-b-2c: keys vs the init draw — on seeds 2 / 3 with pure-skip values (`mla32r32-nopegate-vskip10000d0-uvramp`), a content gate frozen at 0 still fails (0 / 2), while the `nonope+vx` ablation's exact initial weights learn both with a trainable or a frozen gate — and so does copying only its value matrices, or only the rest of its init: the keys are not the blocker, seeds 2 / 3 fail only with the scaffold's own joint draw (follow-up to `docs/advanced/mla-uv-zero.md`) — `llm/mla.py` (`mla_nope_gate_frozen`), `scripts/mla_recall_ablation.py` (`ablation_init`, `load_ablation_init`), modifiers `-gatefreeze` / `-abinit` / `-abinitvx` / `-abinittrunk`, `scripts/train.py --mla-nope-gate-frozen`
- [ ] Why plain MLA does not learn MQAR, part 2b-iii-b-2d: learn rates instead of two seeds — `mla32r32-nopegate-gatefreeze-vskip10000d0-uvramp` (the ablation's architecture, its own init) vs `nonope+vx` vs the trainable-gate scaffold on seeds 0–9, Fisher exact test; do they differ beyond the draw? (follow-up to `docs/advanced/mla-key-side.md`)
- [ ] Why plain MLA does not learn MQAR, part 2b-iii-b-2e: `k_rope` and the latent share `w_dkv` — give the rotary key its own down-projection, and try shorter holds (`vskip500d500`, `vskip250d250`) on the scaffold
- [ ] Rerun DSA on MLA on MQAR now that the scaffolded trunk learns it (`mla32r32-nopegate-vskip1000d1000-dsa16-explore16-anneal1000`, follow-up to `docs/advanced/dsa-mla.md` + `docs/advanced/mla-value-skip.md`)
- [ ] Escape the DSA recall plateau without exploration: measure the dense mass on the whole pairs block (is layer 1 spread over the 8 pairs?), then delay the indexer's KL / use random top-k for the first few hundred steps and check whether plain `dsa16` forms the induction head (follow-up to `docs/advanced/dsa-training-dynamics.md`)

## Training
- [x] Muon optimizer option for matrix weights — `llm/muon.py`
- [x] Warmup-Stable-Decay (WSD) learning-rate schedule — `llm/schedules.py`
- [x] Gradient checkpointing flag to save memory — `llm/checkpointing.py`
- [x] Multi-GPU training with DistributedDataParallel (`torchrun`) — `llm/distributed.py`
- [x] Multi-token prediction auxiliary head (DeepSeek-V3) — `llm/mtp.py`
- [x] Speculative decoding using the MTP head as the draft (follow-up to `llm/mtp.py`) — `llm/speculative.py`

## Inference
- [x] Speculative decoding with a draft model — `llm/speculative.py` (`draft_speculative_stream`)
- [x] Batched generation with padding + left-padded attention masks — `llm/batching.py`
- [x] int4 group-wise quantization (GGUF Q4-style) — `llm/quantize.py` (`quantize_int4`)
- [x] Prefix caching in the server for repeated system prompts — `llm/prefix_cache.py` (`--prefix-cache N`)

## Fine-tuning & alignment
- [x] GRPO reasoning on a 2-digit addition task — `llm/grpo.py`
- [x] QLoRA: LoRA on top of the int8/int4/NF4 base model — `llm/qlora.py`
- [x] Evaluation script: perplexity + small exact-match benchmark, results table in docs — `llm/evaluate.py`, `scripts/evaluate.py`

## Apps & tooling
- [x] RAG over local documents using the model's embeddings — `llm/rag.py` (dense + BM25 + hybrid RRF)
- [x] Tool-calling agent loop over the OpenAI-compatible API — `llm/tools.py` (`tools` / `tool_calls` in `llm/serve.py`, `run_agent`, SFT on tool trajectories)
- [x] Expose a tool as an MCP server (JSON-RPC over stdio) and call it from the agent loop (follow-up to `llm/tools.py`) — `llm/mcp.py` (`MCPServer`, `MCPClient`, `scripts/agent.py --mcp`)
- [x] Multi-step agent: chained tool calls + learning to recover from tool errors (follow-up to `llm/tools.py`) — `llm/multistep.py` (`agent_dataset`, `inject_error`, `flaky_tools`, `corrupting_chat_fn`)
- [x] Export weights to `safetensors` + a Hugging Face–style `config.json` — `llm/export.py` (`save_pretrained`, `load_pretrained`, `scripts/export_hf.py`)
- [x] Hugging Face `tokenizer.json` for our byte-level BPE so `AutoTokenizer` loads the export too (follow-up to `llm/export.py`) — `llm/hf_tokenizer.py` (`save_hf_tokenizer`, `save_pretrained(..., hf_tokenizer=True)`, `scripts/export_hf.py --hf-tokenizer`)
- [x] Google Colab notebook that runs the whole course on a free GPU — `notebooks/colab_course.ipynb` (+ `scripts/run_notebook.py`, a headless runner the tests use to execute it end to end)
- [x] Multilingual tokenizer experiment (Arabic / French / English compression comparison) — `llm/multilingual.py` (`train_bpe`, `temperature_mix`, `parity`), `scripts/multilingual_tokenizer.py`
- [x] Keep Arabic harakat / combining marks inside words in the split regex, opt-in, measured on vocalised text (follow-up to `llm/multilingual.py`) — `llm/tokenizer.py` (`split_pattern="marks"`, `marks_split_pattern`), `scripts/harakat_tokenizer.py`
