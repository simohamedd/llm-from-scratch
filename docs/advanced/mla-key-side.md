# Advanced — Why plain MLA does not learn MQAR, part 2b-iii-b-2c: keys vs the init draw

**Code:** [`llm/mla.py`](../../llm/mla.py) (`mla_nope_gate_frozen`), [`scripts/mla_recall_ablation.py`](../../scripts/mla_recall_ablation.py) (`ablation_init`, `load_ablation_init`), [`scripts/recall_experiment.py`](../../scripts/recall_experiment.py) (modifiers `-gatefreeze`, `-abinit`, `-abinitvx`, `-abinittrunk`; `build_model`), [`scripts/train.py`](../../scripts/train.py) (`--mla-nope-gate-frozen`) · **Test:** `tests/test_57_mla_key_side.py` · **Builds on:** [part 2b-iii-b-2b: values that start as pure skip](mla-uv-zero.md), [part 2b-iii-a: the content gate and the ablations on the yardstick](mla-nope-gate.md)
**Used by:** a diagnostic of this course. Swapping *parts* of an initialisation between a run that works and one that does not is the standard way to separate "the architecture" from "the seed" — the lottery-ticket line of work (Frankle & Carbin, 2019; Frankle et al., 2020) does the same with masks and rewinding, and seed studies such as Picard (2021) or the BERT fine-tuning reruns of Dodge et al. (2020) show how far a single draw can move a small run.

## The idea
[Part 2b-iii-b-2b](mla-uv-zero.md) ended with the scaffold
`mla32r32-nopegate-vskip10000d0-uvramp` — values that are exactly `W_vx x` for the whole run — failing seeds 2 and 3,
while the `nonope+vx` ablation of [`scripts/mla_recall_ablation.py`](../../scripts/mla_recall_ablation.py) learns
both. Three things were left between the two runs:

1. **the content logits**: the scaffold's gate `g_h` (initialised at 0) can open `g_h · q_nope · W_uk c`, the ablation
   has no content logits at all;
2. **`k_rope` sharing `w_dkv` with the latent** — but with the gate at 0 and pure-skip values the latent gets no
   gradient in either run, so this is the same in both (see below);
3. **the random draw**: the ablation builds its value projection `wv_x` *inside* `MLAttention.__init__`, so every
   weight after it (the MLP of that layer, all later layers, the head) comes from a different stretch of the random
   stream than in the scaffold, whose `W_vx` is built after the whole trunk.

This part tests 1 against 3 with two opt-in switches:

* **`mla_nope_gate_frozen=True`** (`-gatefreeze`, needs `-nopegate`): `g_h` is a buffer fixed at 0, so the logits are
  `q_rope · k_rope` only — the ablation's `nonope`.
* **`-abinit`**: build the `nonope+vx` ablation at the same init seed (`ablation_init`), then copy its weights into the
  scaffold (`load_ablation_init`, `wv_x` → `W_vx`). `-abinitvx` copies only the value matrices, `-abinittrunk`
  everything else.

## How it works
* The frozen gate keeps the state-dict key `nope_gate`, so checkpoints load either way; it is simply not a parameter
  (the optimizer never sees it). It folds into the merged weights like the trainable gate (`W_qlat` gets a zero
  content block), so cached / merged decoding still works (tested).
* With `-gatefreeze` and `-uvramp` held at alpha = 1, the scaffold **is** the ablation, operation by operation:
  `q_nope · 0` vs `zeros_like(q_nope)` in the logits, `0 · W_uv c + W_vx x` vs `wv_x x` in the values; `w_ukv` gets a
  zero gradient in both (only weight decay moves it), `w_dkv` is trained only through `k_rope` in both. The test
  suite checks that with `-abinit` the logits at init are bit-identical (with a frozen or trainable gate — at init the
  gate is 0 either way) and that 12 training steps land on the same logits (to 1e-4).
* `ablation_init` leaves the global RNG and `MLAttention` exactly as it found them.

## How to run
```bash
# seeds 2 / 3 (fail with the scaffold's own init): frozen gate, the ablation's init, both (≈ 7 min per run)
python scripts/recall_experiment.py mqar --seq-len 64 --steps 3000 --seeds 2 3 --lengths 1 --more-pairs \
    --probe-every 250 --prev-token --value-norms --variants mla32r32-nopegate-gatefreeze-vskip10000d0-uvramp \
    mla32r32-nopegate-vskip10000d0-uvramp-abinit mla32r32-nopegate-gatefreeze-vskip10000d0-uvramp-abinit

# which half of the ablation's init rescues them: its value matrices only, or everything else only
python scripts/recall_experiment.py mqar --seq-len 64 --steps 3000 --seeds 2 3 --lengths 1 --more-pairs \
    --probe-every 250 --prev-token --variants mla32r32-nopegate-vskip10000d0-uvramp-abinitvx \
    mla32r32-nopegate-vskip10000d0-uvramp-abinittrunk

# training a real model without content logits
python scripts/train.py --preset nano --mla-kv-rank 32 --mla-rope-dim 32 --mla-nope-gate --mla-nope-gate-frozen
```

## Measured result
Same yardstick as parts 2b-ii – 2b-iii-b-2b: MQAR length 64, 8 pairs, 4 layers, d_model 64, 2 heads of 32, batch 32,
lr 1e-3, warm-up 100, 3,000 steps, one CPU thread per run (≈ 7 min each); learns = recall ≥ .9. All runs below have
values that are exactly `W_vx x` throughout (`-nopegate-vskip10000d0-uvramp`). "head" = first probe step with a
previous-token mass ≥ .5 in some layer.

| init | content gate | seed 2 | seed 3 |
|---|---|---|---|
| the scaffold's own (part 2b-iii-b-2b) | trainable | .231 | .198 |
| **the scaffold's own** | **frozen at 0** | **.222** (max prev .15) | **.196** (max prev .17) |
| **the ablation's (`-abinit`)** | **trainable** | **1.000** (head 500, acc ≥ .9 at 750) | **1.000** (head 500, acc ≥ .9 at 750) |
| **the ablation's (`-abinit`)** | **frozen at 0** (= the ablation) | **1.000** (head 500, 750) | **1.000** (head 500, 750) |
| only its value matrices (`-abinitvx`) | trainable | **1.000** (head 500, 750) | **1.000** (head 750, 1,000) |
| only the rest of it (`-abinittrunk`) | trainable | **1.000** (head 500, 750) | **1.000** (head 500, 750) |
| `nonope+vx` ablation (part 2b-iii-a) | none | 1.000 | 1.000 |

On the learning seed 0 the frozen gate with the scaffold's own init learns too (**1.000**, head at step 500, accuracy
≥ .9 at 750 — the same steps as the trainable gate in part 2b-iii-b-2b): freezing the gate costs nothing where the
draw is a good one.

**1. The keys are not the blocker.** Freezing the gate at 0 — which turns the scaffold into the ablation except for
the init — does not rescue seeds 2 / 3 (0 / 2), and with the ablation's init a *trainable* gate learns exactly as
fast as a frozen one (head at step 500, accuracy ≥ .9 at 750, on both seeds). Content logits that the gate can open
neither help nor hurt here.

**2. The init draw is the whole difference.** With the ablation's initial weights the scaffold learns both failing
seeds, and the frozen-gate version reproduces the ablation itself (1.000, same step). Worse for the earlier story,
**either half of the ablation's draw is enough**: its value matrices alone (a different `N(0, 0.02)` draw of `W_vx`,
nothing else changed) or everything but them. Seeds 2 and 3 fail only with the scaffold's own *joint* draw. That is a
lottery, not a mechanism — at two seeds a 0 / 2 vs 2 / 2 split does not reach p < .05 (Fisher p = .33), and each of
these four rescues is one more draw, not a new kind of model.

**3. What this says about the earlier parts.** [Part 2b-iii-a](mla-nope-gate.md) read `nonope` 0 / 5 vs `nonope+vx`
4 / 5 as "the values, not the content logits, block MQAR". But the `vx` patch also re-draws most of the trunk (point
3 above), so on any single seed those two runs differ in the draw as well as in the values. The comparison that still
stands is over seeds: plain MLA 0 / 10, GQA 10 / 10 ([part 2b-ii](mla-vs-gqa-seeds.md)), the scaffold 4 / 10
([part 2b-iii-b-1](mla-value-skip.md)). Per-seed stories ("seed 2 fails because …") built on the seeds-2 / 3 pair in
parts 2b-iii-b-2a / 2b should be read as stories about one draw.

No Tiny Shakespeare run this time: the change is a diagnostic on MQAR (a frozen content gate is plain MLA without
content logits, which the course has no reason to train for language modelling), and both CPU slots went to the
recall runs.

## What this changes
The search for "what on the key side stops seeds 2 / 3" is over: nothing on the key side does, and nothing in the
values either — a re-draw of either half of the init rescues them. The next step has to be a rate over many seeds,
not a story about two: run the scaffold with the gate frozen (the ablation's architecture) and with the trainable
gate, with their own init, on seeds 0–9 and compare the learn rates with `fisher_exact` — that is the new backlog item.

## Exercises
1. Re-draw `W_vx` from a third seed (neither the scaffold's nor the ablation's) on seeds 2 / 3: does *any* other draw
   rescue them, or only most?
2. `-abinitvx` copies all four layers' value matrices. Copy one layer at a time: is there a single layer whose draw
   decides the run (the induction head lives in layers 0 / 1)?
3. Log `nope_gate` in the `-abinit` run with a trainable gate (add it to `ProbeLogger`): does it open at all, given
   that it learns exactly like the frozen one?
4. Run `mla32r32-nopegate-gatefreeze-vskip10000d0-uvramp` on seeds 0–9 and compare its learn rate with `nonope+vx`
   on the same seeds (Fisher exact test): if the rates match, the two differ only in the draw.
5. Train `--mla-nope-gate --mla-nope-gate-frozen` on Tiny Shakespeare: how much does MLA lose without content logits
   (everything through the 32-dim rotary key)?
