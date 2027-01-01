# Advanced — Why plain MLA does not learn MQAR: the induction head never gets its first half

**Code:** [`llm/recall.py`](../../llm/recall.py) (`previous_token_mass`, `ProbeLogger(prev_token=True)`), [`scripts/mla_recall_ablation.py`](../../scripts/mla_recall_ablation.py) (patches `MLAttention` one piece at a time), [`scripts/recall_experiment.py`](../../scripts/recall_experiment.py) (variants `mla<D>r<R>`, `--prev-token`) · **Test:** `tests/test_49_mla_recall.py` · **Builds on:** [DSA on top of MLA](dsa-mla.md), [DSA training dynamics](dsa-training-dynamics.md), [Multi-head Latent Attention](multi-head-latent-attention.md)
**Used by:** this is a debugging chapter, not a new technique. The model being debugged, Multi-head Latent Attention, is the attention of DeepSeek-V2 / V3 / R1 and (with a sparse indexer) V3.2, and of Kimi K2. The probe is the "previous-token head" half of the induction-head circuit of Olsson et al. (2022).

## The idea
[DSA on top of MLA](dsa-mla.md) ended on a surprise: on the multi-query associative recall task (MQAR, length 128, 8
pairs) the GQA attention model reaches 100 % in 2,000 steps, but the *same trunk with MLA* stays at guessing level
(.21–.22), so there was nothing for DeepSeek Sparse Attention to find. The backlog item asked to sweep the obvious
knobs — RoPE width, learning rate, steps, latent size — and find out why.

The short answer, measured below:

1. **None of the knobs helps.** RoPE on 32 instead of 16 dims, lr 3e-3, 4,000 steps, a 128-dim latent: all end at .20–.22.
2. **The circuit fails at step one.** An induction head needs an earlier layer to copy "the key before me" into each
   value position (a *previous-token head*). GQA's layer 0 builds one (.58–.60 of a value token's attention on the token
   before it, from step 750 — the same step the matching head forms). No MLA layer ever goes above .20.
3. **It is the latent and the narrow rotary key together.** MLA learns MQAR (.998) once the latent `c_kv` is taken
   out of *both* the keys and the values *and* the shared rotary key is as wide as a GQA head (32 dims). Each change
   alone fails: taking the latent out of only one of K / V, out of both with 16 rotary dims, 32 rotary dims with the
   latent in place, dropping the latent's RMSNorm, rotating the content part too, or changing the softmax scale.

## How it works
**The probe.** `previous_token_mass(model, seq_len, n_pairs, **task)` runs fixed MQAR sequences through the model,
takes every softmax-attention layer's probabilities (`gated_attention.attention_probs`, which computes MLA's from its
latent-space logits), and for every value token t (stored pairs and queried pairs) reads the weight each head puts on
position t − 1. It averages over tokens and returns the best head per layer:

    prev_mass[layer] = max over heads of  mean over value tokens t of  p[head, t, t − 1]

A uniform head gives ≈ 1/(t+1) (≈ .09 at length 128, the step-0 value below); a previous-token head gives ≈ 1. Averaging
over *all* positions instead would hide it: GQA's head is 0.14 that way, because it only fires where it matters.
`ProbeLogger(..., prev_token=True)` logs it as `"prev_mass"`; `scripts/recall_experiment.py --probe-every N --prev-token`
prints the trajectory and adds `prev_token_step` (first logged step ≥ .5) to `--json`.

**The variants.** `mla<D>` is MLA with a D-dim latent and 16 RoPE dims, as before; `mla<D>r<R>` sets the RoPE width
(`mla32r32`: the shared rotary key has as many dims as a GQA head, so q_rope·k_rope can represent anything GQA's q·k
can). Any attention variant still goes after a dash (`mla64r32-dsa16-explore16-anneal1000`).

**The ablations.** `scripts/mla_recall_ablation.py <ablation> <recall_experiment args>` patches `MLAttention` in
the running process only and calls `scripts/recall_experiment.py`. Recall MLA's training path:

    c   = RMSNorm(W_dkv x)                    the cached latent (d_c)
    k_h = [ W_uk[h] c ; RoPE(W_kr x) ]        content part from the latent + a rotary key shared by all heads
    v_h =   W_uv[h] c                         values from the same latent
    softmax((q_nope·k_nope + q_rope·k_rope) / sqrt(head_dim + d_r)) · v

| ablation | what changes |
|---|---|
| `nonorm` | no RMSNorm on `c` |
| `ropeall` | RoPE also on `q_nope` / `k_nope` (needs d_r = head_dim) |
| `nonope` | content logits off: scores = q_rope·k_rope only — the latent feeds the values alone |
| `vx` | values from their own projection of x (like `Attention.wv`) — the latent feeds the content keys alone |
| `scale` | softmax scale 1/sqrt(d_r) instead of 1/sqrt(head_dim + d_r) |

Combine with `+`. `nonope+vx` uses the latent nowhere: what is left is GQA-like attention whose only key is the
shared rotary one. The probes of `--probe-every` read MLA's own latent logits, so for `nonope`, `ropeall` and `scale`
they describe unpatched scores; only the accuracy column is meaningful for those runs.

## How to run
```bash
# the sweep (≈ 4–5 min per 2,000-step run on 2 CPU cores)
python scripts/recall_experiment.py mqar --seq-len 128 --steps 2000 --seeds 0 --lengths 1 --more-pairs \
    --probe-every 250 --prev-token --variants attention mla32 mla32r32 mla128
python scripts/recall_experiment.py mqar --seq-len 128 --steps 2000 --lr 3e-3 --seeds 0 --lengths 1 --more-pairs \
    --probe-every 250 --prev-token --variants mla32
python scripts/recall_experiment.py mqar --seq-len 128 --steps 4000 --seeds 0 --lengths 1 --more-pairs \
    --probe-every 250 --prev-token --variants mla32

# the ablations
python scripts/mla_recall_ablation.py nonope+vx mqar --seq-len 128 --steps 2000 --seeds 0 \
    --variants mla32r32 --lengths 1 --more-pairs
```

## Measured result
MQAR length 128, 8 pairs, 32 keys / 32 values / 8 noise tokens, 4 layers, d_model 64, 2 heads of 32 dims (GQA: 1 KV
head), batch 32, lr 1e-3, no weight decay, seed 0, 2,000 steps unless noted; guessing ≈ .13–.2. `prev_mass` = best
head's mass on the previous token at value positions, per layer, at the last step (highest value seen in any layer
at any logged step in brackets); step-0 value .09 everywhere.

**The sweep** (`scripts/recall_experiment.py`):

| variant | recall | prev_mass per layer at the end (max seen) | induction head (answer mass ≥ .5) |
|---|---|---|---|
| GQA attention | **1.000** | .58 .05 .09 .09 (.60) — ≥ .5 from step 750 | step 750 (accuracy ≥ .9 at 1,000) |
| MLA d_c 32, d_r 16 (`mla32`) | .209 | .14 .10 .12 .08 (.17) | never |
| MLA d_c 32, d_r 32 (`mla32r32`) | .196 | .13 .15 .02 .02 (.17) | never |
| MLA d_c 128, d_r 16 (`mla128`) | .200 | .11 .09 .20 .19 (.20) | never |
| `mla32`, lr 3e-3 | .217 | .14 .09 .09 .10 (.18) | never |
| `mla32`, 4,000 steps | .215 | .13 .11 .11 .09 (.17) | never |

GQA's two halves form together: the previous-token head in layer 0 and the matching head in layer 1 both cross .5
at step 750. No MLA run ever gets a previous-token head; layer 0 stays at the same .12 of answer mass that GQA's
layer 0 has at step 250 (≈ 1/8: spread over the 8 stored values) — the plateau GQA leaves and MLA never does.

**The ablations** (`scripts/mla_recall_ablation.py`, same setup):

| ablation | variant | recall |
|---|---|---|
| none | `mla32` / `mla32r32` | .209 / .196 |
| `nonorm` | `mla32` | .112 |
| `ropeall` | `mla32r32` | .196 |
| `scale` | `mla32` | .217 |
| `nonope` (latent → values only) | `mla32r32` | .188 |
| `vx` (latent → content keys only) | `mla32` | .229 |
| `nonope+scale` | `mla32r32` | .176 at step 1,000 (stopped) |
| `vx+scale` | `mla32r32` | .199 at step 1,000 (stopped) |
| **`nonope+vx`** (latent unused) | `mla32r32` | **.998** (accuracy ≥ .9 and answer mass ≥ .5 at step 1,000) |
| `nonope+vx` | `mla32` (d_r 16) | .208 |
| `nonope+vx+scale` | `mla32r32` | .999 (.980 at step 1,000) |

So a 32-dim rotary key shared by both heads, with MLA's own softmax scale, is enough to learn the lookup, with the
trajectory of GQA attention (answer mass in layer 1: .13–.15 at step 500, .75–.87 from step 1,000) — it *is* GQA's
key, with values from x. Feeding the latent into either the content keys or the values is enough to stay on the
plateau, and so is cutting the rotary key to MLA's default 16 dims (.208). The softmax scale is not the cause
(`nonope+vx` works without `scale`; `scale` alone fails).

The rows `nonorm`, `ropeall`, `scale`, `nonope`, `vx`, the two stopped pairs and `nonope+vx+scale` were run with an
earlier scratch copy of the same patches pinned to one thread; that copy also gave `nonope+vx` on `mla32r32` 1.000
(vs .998 here; different thread counts sum in a different order, so the runs are not bit-identical).

**What this does not show yet.** All of it is one seed (both the GQA success and the MLA failures), and the latent
"breaking" learning is a description, not a mechanism: `mla32r32` can represent everything GQA can (set q_nope = 0
and its scores *are* GQA's; d_c = 32 is the rank of GQA's single KV head, d_c = 128 is full rank and still fails), so
this is an optimisation problem, not a capacity one. Candidates for the next item: the RMSNorm gain on `c` (removing the norm made it worse, .112),
why the 16-dim rotary key is too narrow once the latent is gone (positions, or room for the key's identity too?),
the depth of the factorisation (`W_uk · W_dkv` is a product of two 0.02-initialised matrices where GQA has one), and
K and V competing for one latent. DSA on MLA can only be judged on MQAR once that is solved — see the backlog.

## Exercises
1. Run the sweep on seeds 1 and 2. Is GQA's 1.000 robust, and does any MLA run escape the plateau on another seed?
2. Give K and V separate latents (`c_k = RMSNorm(W_dk x)`, `c_v = RMSNorm(W_dv x)`, still cached, 2× the cache).
   Does MLA then learn MQAR? If yes, the problem is the sharing; if no, it is the factorisation.
3. Initialise `W_uk` / `W_uv` with std `1/sqrt(d_c)` instead of 0.02 (so `W_uk · W_dkv` starts at GQA's scale), or
   give `w_dkv` / `w_ukv` a higher learning rate. Watch `prev_mass` with `--prev-token`.
4. `previous_token_mass` keeps the best head. Change it to report every head and check that GQA's .58 is one head,
   not both at .3.
5. Measure the same probe on Tiny Shakespeare (`scripts/recall_experiment.py lm` with a hook): do the LM-trained GQA
   and MLA nano models (2.88 validation loss each in [dsa-mla.md](dsa-mla.md)) both have previous-token heads?

**Next:** [part 2a](mla-split-kv.md) tests separate K / V latents and the up-projection init, and adds the missing seed control (GQA learns this setting on only 2 of 5 seeds).
