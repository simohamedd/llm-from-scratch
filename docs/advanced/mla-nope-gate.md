# Advanced — Why plain MLA does not learn MQAR, part 2b-iii-a: a zero-initialised gate on the content logits, and the values are the blocker

**Code:** [`llm/mla.py`](../../llm/mla.py) (`ModelConfig(mla_nope_gate=True)`, `MLAttention.nope_gate`, `MLAttention.gate_nope`), [`scripts/recall_experiment.py`](../../scripts/recall_experiment.py) (MLA modifier `-nopegate`), [`scripts/train.py`](../../scripts/train.py) (`--mla-nope-gate`) · **Test:** `tests/test_53_mla_nope_gate.py` · **Builds on:** [part 2b-ii: MLA vs GQA over ten seeds](mla-vs-gqa-seeds.md), [part 1: the ablations](mla-recall.md)
**Used by:** the gate is a diagnostic, not a published technique. Zero-initialised scalar gates on a new branch are a common trick for blending a path in gradually — ReZero (Bachlechner et al., 2020) and the tanh gates of Flamingo's cross-attention layers (Alayrac et al., 2022) start new residual branches at exactly 0. DeepSeek-V2 / V3 / R1 / V3.2 and Kimi K2 use MLA without any such gate.

## The idea
[Part 2b-ii](mla-vs-gqa-seeds.md) established the gap: on MQAR at length 64 with 8 pairs, GQA learns on 10 / 10
seeds and every MLA variant on 0 / 10, and no MLA run ever builds the previous-token head that starts the induction
circuit. It left two suspects, both from part 1's one-seed ablations:

1. **the content logits** — MLA's score is `q_nope·k_nope + q_rope·k_rope`, and the position-free first term (from the
   RMSNorm'd latent) could swamp the rotary term that a previous-token head needs;
2. **the values** — they come from the same latent, `v = W_uv · RMSNorm(W_dkv x)`.

This part adds the fix for suspect 1 as a real model option and, before believing it, reruns part 1's ablations on
the reliable yardstick to see which suspect actually matters.

## How it works
`ModelConfig(mla_nope_gate=True)` gives every MLA layer a learned scalar per head, `nope_gate` (shape `(H,)`),
**initialised at 0**:

    score_h = g_h · (q_nope_h · k_nope_h) + q_rope_h · k_rope_h

At step 0 each head is a pure rotary-key attention (the latent feeds only the values); the content logits come in
only as fast as the gradient on `g_h` finds them useful. The gate multiplies `q_nope` (`gate_nope`), so it is exact
on every path: the naive training path, the absorbed path, the merged decoding weights (`merge_weights` folds `g_h`
into `W_qlat`), and the main logits that the DSA indexer is distilled from. It caches nothing and adds `H` parameters
per layer; it creates no random numbers, so the trunk starts from exactly the same weights as plain MLA (tested).
While `g_h = 0`, `W_uk` gets no gradient — the content keys only start to learn once the gate has moved.

The ablations are part 1's `scripts/mla_recall_ablation.py` (patches `MLAttention` in-process):
`nonope` (content logits removed — what the gate starts as, kept forever), `vx` (values from their own projection of
`x`, like GQA's `wv`), `nonorm` (no RMSNorm on the latent — with `nonope` this touches only the values), combined
with `+`.

## How to run
```bash
# the gate on the yardstick (≈ 4.5 min per run on one CPU thread)
python scripts/recall_experiment.py mqar --seq-len 64 --steps 3000 --seeds 0 1 2 3 4 --lengths 1 --more-pairs \
    --probe-every 250 --prev-token --variants mla32r32-nopegate

# which suspect: latent in the values only, then the latent nowhere
python scripts/mla_recall_ablation.py nonope    mqar --seq-len 64 --steps 3000 --seeds 0 1 2 3 4 --lengths 1 --more-pairs --variants mla32r32
python scripts/mla_recall_ablation.py nonope+vx mqar --seq-len 64 --steps 3000 --seeds 0 1 2 3 4 --lengths 1 --more-pairs --variants mla32r32

# Tiny Shakespeare check
python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
python scripts/recall_experiment.py lm --steps 300 --lengths 128 --seeds 0 --variants mla32r32 mla32r32-nopegate

# in a real training run
python scripts/train.py --mla-kv-rank 32 --mla-rope-dim 32 --mla-nope-gate ...
```

## Measured result
Same yardstick as part 2b-ii: MQAR length 64, 8 pairs, 4 layers, d_model 64, 2 heads of 32, batch 32, lr 1e-3, no
weight decay, warm-up 100, 3,000 steps; "learns" = recall ≥ .9 at the training length; "some stored value" ≈ .2.
Fisher p against GQA's 10 / 10 from part 2b-ii, and between rows where noted.

| variant | where the latent is used | recall per seed (0 …) | learns | Fisher p vs GQA 10 / 10 |
|---|---|---|---|---|
| `mla32r32` (part 2b-ii) | content keys + values | .188 .189 .219 .189 .192 · … | 0 / 10 | 1.1e-5 |
| **`mla32r32-nopegate`** | values, content keys gated from 0 | .190 .199 .197 .185 .176 | **0 / 5** | 3.3e-4 |
| `nonope` | values only | .197 .195 .195 .182 .176 | 0 / 5 | 3.3e-4 |
| `nonope+nonorm` | values only, no RMSNorm | .196 .180 (stopped after 2 seeds) | 0 / 2 | — |
| `nonope` on `mla32r32-upinit` | values only, `W_uv` std 1/sqrt(d_c) | .205 .201 .213 (stopped after 3 seeds) | 0 / 3 | — |
| `nonope` on `mla64r32` | values only, 64-dim latent | .184 .198 .177 | 0 / 3 | — |
| **`nonope+vx`** | nowhere (rotary key, values from x) | 1.000 .214 1.000 1.000 1.000 | **4 / 5** | .33 |

`nonope+vx` (4 / 5) vs `nonope` (0 / 5): Fisher p = .048. Max previous-token mass of `mla32r32-nopegate` (best
layer-head, logged every 250 steps): .18 .19 .16 .18 .17 — no previous-token head on any seed, like plain MLA
(part 2b-ii: ≤ .21; GQA .64 – .83).

Tiny Shakespeare, nano preset, context 128, 300 steps, seed 0, validation loss at 128:

| variant | val loss |
|---|---|
| `mla32r32` | 3.066 (part 2b-ii measured the same 3.066) |
| `mla32r32-nopegate` | 3.103 |

## What this changes
**The content logits were not the problem; the values are.** Gating the content logits to 0 at init changes
nothing — 0 / 5, previous-token mass ≤ .19 — and neither does removing them for good (`nonope`, 0 / 5). With the
very same rotary-only keys, taking the values off the latent (`nonope+vx`) learns on 4 of 5 seeds (p = .048 against
`nonope`). So with the latent in the values, even a key path identical to GQA's never forms a previous-token head:
the attention pattern only gets trained if the values it moves carry something useful, and values read through the
latent apparently do not, early enough.

It is not the latent's RMSNorm (`nonope+nonorm` 0 / 2), nor the initial scale of `W_uv` (`-upinit`, 0 / 3), nor
the latent's width (a 64-dim latent, as wide as `vx`'s value projection: 0 / 3) — and part 2b-ii already ruled out a
3× faster latent. Without the norm the value path `W_uv · W_dkv x` is a rank-`d_c`
linear map that contains GQA's value projection (one 32-dim KV head shared by both heads) as a special case, so this
looks like optimisation, not capacity. The gated model is also a bit worse on Tiny Shakespeare at 300 steps
(+.037, one seed — within the ±.07 seed spread part 2b-ii measured for MLA, so "no help" rather than "hurts").

`nonope+vx` is not quite GQA's 10 / 10 either (seed 1 stays at .214), so MLA's remaining differences — the
1/sqrt(head_dim + d_r) softmax scale over a key whose content half is zero, and `k_rope` sharing `w_dkv`'s matrix
— cost something too, but the large effect is the values. Part 2b-iii-b is now narrower: make **values read
through the latent** learn on the yardstick.

## Exercises
1. Log `nope_gate` during training (an `on_step` hook in `llm/trainer.py`). How far does `g_h` move in 3,000 steps
   on MQAR, and on Tiny Shakespeare? Does it ever go negative?
2. Add an `-nopegate1` variant that initialises the gate at 1 (plain MLA with a learnable content scale). Is it
   any different from `mla32r32` on three seeds?
3. In `nonope`, the value path is `W_uv · RMSNorm(W_dkv x)`. Write the gradient of the loss with respect to
   `W_dkv`'s latent rows at initialisation and compare its norm with the gradient GQA's `wv` gets on the same batch.
   Which one is larger, and by how much?
4. Run `nonope+vx+scale` (softmax scale 1/sqrt(d_r)) on seeds 0–4. Does the scale account for `nonope+vx`'s one
   failing seed?
5. DeepSeek trains MLA at d_c = 512 with d_model 7168 on trillions of tokens. Which features of MQAR (a single
   exact copy through layer 0, 3,000 steps, d_model 64) make it unusually hard for a factorised value path?
