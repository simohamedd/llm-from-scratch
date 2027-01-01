"""Recall + long-context evaluation: attention vs a 3:1 Gated DeltaNet hybrid vs all DeltaNet
(and, on MQAR, a sliding window vs DeepSeek Sparse Attention with the same number of keys).

    # 1) multi-query associative recall (synthetic, no data needed)
    python scripts/recall_experiment.py mqar --steps 2000 --seeds 0 1

    # 2) next-token loss past the training length on Tiny Shakespeare
    python scripts/prepare_data.py --vocab-size 512 --tokenizer-sample 100000
    python scripts/recall_experiment.py lm --steps 400 --lengths 128 256 512

mqar: trains each variant (same seed, same batches) on MQAR at --seq-len with --pairs key-value
pairs, then reports exact-recall accuracy at 1×, 2×, 4× the training length (more noise between
pairs and queries, RoPE positions never seen) and with 2× / 4× more pairs in 2× / 4× longer
sequences (same density of pairs: memory capacity). Model: 4 layers, d_model 64, 2 heads of 32 dims (one DeltaNet state = 32 × 32).
With --distance-edges it also splits the accuracy at every --lengths by how far back the needed pair is.

    # 3) long-range recall with a fixed key budget: sliding window vs DSA top-k (docs/advanced/dsa-recall.md)
    python scripts/recall_experiment.py mqar --seq-len 128 --variants attention window16 dsa16-warm300 \
        --distance-edges 16 32 64 --lengths 1 2 4

Variant names besides the fixed ones below: "window<W>" (sliding window of W keys, llm/sliding_window.py),
"dsa<K>" (DeepSeek Sparse Attention, top-K keys picked by a lightning indexer, llm/sparse_attention.py) and
"dsa<K>-warm<N>" (the same after N dense warm-up steps), with optional "-explore<n>" (n random extra keys per
query while training), "-anneal<N>" (those n keys decay linearly to 0 over the first N steps,
docs/advanced/dsa-explore-schedule.md) and "-klall" (indexer distilled on all keys) suffixes (docs/advanced/dsa-explore.md).
An "mla<D>-" prefix runs a variant on Multi-head Latent Attention with a D-dim latent ("mla32",
"mla32-dsa16-explore16-anneal1000"; docs/advanced/dsa-mla.md), with optional "-split" / "-upinit" MLA
modifiers right after the latent size ("mla32r32-split-upinit"; docs/advanced/mla-split-kv.md), and
"-vskip<H>d<D>" (an annealed value skip from x: alpha = 1 for H steps, then linear to 0 over D steps,
"mla32r32-vskip1000d1000"; docs/advanced/mla-value-skip.md), "-gatefreeze" (with "-nopegate": the content gate fixed
at 0) and "-abinit" (with a skip: start from the exact initial weights of the "nonope+vx" ablation of
scripts/mla_recall_ablation.py at the same init seed; "-abinitvx" copies only its value matrices into W_vx,
"-abinittrunk" everything else; docs/advanced/mla-key-side.md).
With --probe, DSA variants also report per layer whether the indexer picks the answer of each query
(llm/recall.py stored_pair_probe).
With --probe-every N, every variant logs the probes during training every N steps (llm/recall.py ProbeLogger:
accuracy, dense attention mass on the answer per layer, and for DSA what the indexer picks), and --json
also gets the trajectories ("history"; docs/advanced/dsa-training-dynamics.md). Add --prev-token to also log the
best head's mass on the previous token per layer (the first half of an induction head; docs/advanced/mla-recall.md),
and --value-norms to log how much of each layer's values comes from the value skip ("skip_share",
docs/advanced/mla-value-paths.md).
With more than one --seeds value, mqar also prints how many seeds each variant learns on (recall >= .9, with a
Wilson 95 % interval); --data-seed / --init-seed pin the batch order or the initialisation while the other one
varies, and --warmup sets the lr warm-up (docs/advanced/mqar-reliability.md). From the second variant on, the
summary adds a two-sided Fisher exact p-value against the first variant (docs/advanced/mla-vs-gqa-seeds.md).

    # 5) does GQA learn MQAR on every seed? (docs/advanced/mqar-reliability.md)
    python scripts/recall_experiment.py mqar --seq-len 64 --steps 2000 --seeds 0 1 2 3 4 --lengths 1 --more-pairs \
        --variants attention

    # 6) MLA vs GQA over 10 seeds, with the Fisher exact test (docs/advanced/mla-vs-gqa-seeds.md)
    python scripts/recall_experiment.py mqar --seq-len 64 --steps 3000 --seeds 0 1 2 3 4 5 6 7 8 9 --lengths 1 \
        --more-pairs --variants attention mla32r32 mla32r32-latentlr3

    # 4) when does the induction head form? (docs/advanced/dsa-training-dynamics.md)
    python scripts/recall_experiment.py mqar --seq-len 128 --probe-every 100 \
        --variants attention dsa16 dsa16-klall dsa16-explore16-anneal1000 --lengths 1 --more-pairs

lm: trains the nano preset on Tiny Shakespeare at context 128 and reports validation loss on
windows of every --lengths (plain RoPE, no scaling — see docs/advanced/rope-scaling.md for that).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.config import PRESETS, ModelConfig  # noqa: E402
from llm.data import TokenDataset  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.recall import (MQARDataset, ProbeLogger, first_step, fisher_exact, lm_loss_by_length,  # noqa: E402
                        recall_accuracy, recall_by_distance, seed_reliability, stored_pair_probe)
from llm.tokenizer import BPETokenizer  # noqa: E402
from llm.trainer import TrainConfig, train  # noqa: E402

RATIOS = {"attention": 0, "hybrid": 3, "deltanet": 99, "kda-hybrid": 3, "kda": 99}
# "kda-*": the same stacks with Kimi Delta Attention's per-channel decay gate (llm/kda.py)
GATES = {"kda-hybrid": "channel", "kda": "channel"}


def parse_variant(kind: str) -> dict:
    """Variant name -> ModelConfig overrides + dense warm-up steps ("_warm") + exploration decay steps ("_anneal").

    'attention' / 'hybrid' / ... -> DeltaNet ratio (+ gate); 'window16' -> sliding_window=16;
    'dsa16' -> dsa_topk=16; 'dsa16-warm300' -> dsa_topk=16 with 300 dense warm-up steps;
    'dsa16-explore4' -> + 4 random extra keys per query in training; 'dsa16-klall' -> indexer KL on all keys
    'dsa16-explore32-anneal500' -> the 32 exploration keys decay to 0 over the first 500 steps
    (suffixes combine in that order: 'dsa16-warm100-explore4-anneal500-klall').
    'mla32' -> Multi-head Latent Attention with a 32-dim cached latent (16 RoPE dims; 'mla32r32' -> 32 RoPE dims,
    docs/advanced/mla-recall.md); modifiers '-split' (separate K / V latents) and '-upinit' (W_uk / W_uv
    initialised with std 1/sqrt(d_c)) come right after, e.g. 'mla32r32-split-upinit' (docs/advanced/mla-split-kv.md);
    '-latentlr<M>' trains the latent projections w_dkv / w_ukv with M × the lr ("_lr_mults",
    docs/advanced/mla-vs-gqa-seeds.md); '-nopegate' scales the content logits by a learned per-head scalar
    initialised at 0 (docs/advanced/mla-nope-gate.md); '-vskip<H>d<D>' adds a value skip from x that is held at 1
    for H steps and annealed linearly to 0 over D more ("_vskip" = (H, D), docs/advanced/mla-value-skip.md);
    '-uvzero' initialises W_uv (the latent's value up-projection) at 0 and '-uvramp' scales the latent values by
    (1 - alpha) of the value skip (docs/advanced/mla-uv-zero.md);
    'mla32-<variant>' puts any
    attention variant on MLA, e.g. 'mla32-dsa16-explore16-anneal1000' (DSA on MLA, docs/advanced/dsa-mla.md).
    """
    m = re.fullmatch(r"mla(\d+)(?:r(\d+))?((?:-(?:split|upinit|nopegate|latentlr\d+(?:\.\d+)?|vskip\d+d\d+|uvzero|uvramp|gatefreeze|abinit(?:vx|trunk)?))*)(?:-(.+))?", kind)
    if m:
        d_c, mods = int(m.group(1)), m.group(3).split("-")[1:]
        if len({re.sub(r"[\d.d]+$", "", x) for x in mods}) < len(mods):
            raise argparse.ArgumentTypeError(f"repeated MLA modifier in {kind!r}")
        over = {**parse_variant(m.group(4) or "attention"), "mla_kv_rank": d_c, "mla_rope_dim": int(m.group(2) or 16)}
        if "split" in mods:
            over["mla_split_kv"] = True
        if "upinit" in mods:
            over["mla_up_std"] = d_c ** -0.5
        if "nopegate" in mods:
            over["mla_nope_gate"] = True
        if "gatefreeze" in mods:
            if "nopegate" not in mods:
                raise argparse.ArgumentTypeError(f"'-gatefreeze' needs the '-nopegate' modifier in {kind!r}")
            over["mla_nope_gate_frozen"] = True
        inits = [x for x in mods if x.startswith("abinit")]
        if len(inits) > 1:
            raise argparse.ArgumentTypeError(f"at most one '-abinit*' modifier in {kind!r}")
        if inits:
            if not any(x.startswith("vskip") for x in mods):
                raise argparse.ArgumentTypeError(f"'-{inits[0]}' needs a '-vskip<H>d<D>' modifier in {kind!r}")
            over["_abinit"] = inits[0][len("abinit"):] or "all"
        if "uvzero" in mods:
            over["mla_uv_init"] = "zero"
        if "uvramp" in mods:
            if not any(x.startswith("vskip") for x in mods):
                raise argparse.ArgumentTypeError(f"'-uvramp' needs a '-vskip<H>d<D>' modifier in {kind!r}")
            over["mla_uv_ramp"] = True
        for x in mods:
            if x.startswith("latentlr"):
                mult = float(x[len("latentlr"):])
                over["_lr_mults"] = {"w_dkv": mult, "w_ukv": mult}
            if x.startswith("vskip"):
                hold, decay = x[len("vskip"):].split("d")
                over["mla_v_skip"], over["_vskip"] = True, (int(hold), int(decay))
        return over
    if kind in RATIOS:
        return {"deltanet_ratio": RATIOS[kind], "deltanet_gate": GATES.get(kind, "head"), "_warm": 0}
    if kind.startswith("window") and kind[6:].isdigit():
        return {"sliding_window": int(kind[6:]), "_warm": 0}
    m = re.fullmatch(r"dsa(\d+)(?:-warm(\d+))?(?:-explore(\d+)(?:-anneal(\d+))?)?(-klall)?", kind)
    if m:
        over = {"dsa_topk": int(m.group(1)), "_warm": int(m.group(2) or 0)}
        if m.group(3):
            over["dsa_explore"] = int(m.group(3))
        if m.group(4):
            over["_anneal"] = int(m.group(4))
        if m.group(5):
            over["dsa_kl_target"] = "all"
        return over
    raise argparse.ArgumentTypeError(f"unknown variant {kind!r}")


def build_model(cfg, seed: int, abinit: str = ""):
    """GPT(cfg) built with torch.manual_seed(seed); with abinit ("all" / "vx" / "trunk") those of its weights are
    replaced by the initial weights of the "nonope+vx" ablation at the same seed (scripts/mla_recall_ablation.py,
    docs/advanced/mla-key-side.md)."""
    torch.manual_seed(seed)
    model = GPT(cfg)
    if abinit:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from mla_recall_ablation import ablation_init, load_ablation_init
        load_ablation_init(model, ablation_init(cfg, seed), abinit)
    return model


def fit(model, ds, a, seed, out, dense_steps=0, anneal=0, on_step=None, lr_mults=None, vskip=(0, 0)):
    tc = TrainConfig(max_steps=a.steps, batch_size=a.batch_size, lr=a.lr, seed=seed, eval_every=10**9, eval_iters=1,
                     warmup_steps=warmup_steps(a), weight_decay=a.weight_decay, out_dir=out,
                     dsa_dense_steps=dense_steps, dsa_explore_anneal=anneal, lr_mults=lr_mults,
                     mla_v_skip_hold=vskip[0], mla_v_skip_decay=vskip[1])
    t0 = time.time()
    train(model, ds, tc, device="cpu", log=lambda *_: None, on_step=on_step)
    return time.time() - t0


def warmup_steps(a) -> int:
    """--warmup if given, else the old default min(100, steps // 10) (so existing commands are unchanged)."""
    w = getattr(a, "warmup", None)
    return min(100, a.steps // 10) if w is None else w


def run_seeds(a, seed: int) -> tuple[int, int]:
    """(data seed, init seed) of one run: both = seed unless --data-seed / --init-seed pins one of them,
    which separates "bad initialisation" from "bad batch order" when a seed fails (docs/advanced/mqar-reliability.md)."""
    d, i = getattr(a, "data_seed", None), getattr(a, "init_seed", None)
    return (seed if d is None else d), (seed if i is None else i)


def print_reliability(rows, threshold: float = 0.9):
    """Per variant over all seeds: how many learned (len_x1 >= threshold), Wilson 95 % interval, failed seeds,
    and (from the second variant on) the two-sided Fisher exact p-value against the first variant."""
    print(f"\nreliability (recall at the training length >= {threshold}):")
    stats = seed_reliability(rows, threshold=threshold)
    base = next(iter(stats))
    for kind, s in stats.items():
        step = "" if s["median_solved_step"] is None else f" | median solved step {s['median_solved_step']}"
        b = stats[base]
        vs = "" if kind == base else \
            f" | Fisher p vs {base} {fisher_exact(s['learned'], s['runs'], b['learned'], b['runs']):.2g}"
        print(f"  {kind:12s} learns {s['learned']}/{s['runs']} | 95% CI {s['lo']:.2f}-{s['hi']:.2f} | "
              f"failed seeds {s['failed_seeds']}{step}{vs}", flush=True)


def run_mqar(a):
    task = dict(n_keys=a.n_keys, n_values=a.n_values, n_noise=a.n_noise)
    rows = []
    for seed in a.seeds:
        data_seed, init_seed = run_seeds(a, seed)
        for kind in a.variants:
            ds = MQARDataset(a.seq_len, a.pairs, seed=data_seed, **task)
            over = parse_variant(kind)
            warm, anneal, mults = over.pop("_warm"), over.pop("_anneal", 0), over.pop("_lr_mults", None)
            vskip, abinit = over.pop("_vskip", (0, 0)), over.pop("_abinit", "")
            cfg = ModelConfig(vocab_size=ds.vocab_size, d_model=a.d_model, n_layers=4, n_heads=a.d_model // 32,
                              n_kv_heads=1, context_length=a.seq_len, **over)
            model = build_model(cfg, init_seed, abinit)
            logger = None
            if a.probe_every:
                logger = ProbeLogger(a.seq_len, a.pairs, every=a.probe_every, prev_token=a.prev_token,
                                     value_norms=getattr(a, "value_norms", False), **task,
                                     log=lambda s, k=kind: print(f"    {k} {s}", flush=True))
            secs = fit(model, ds, a, seed, "checkpoints/recall_experiment", dense_steps=warm, anneal=anneal,
                       on_step=logger, lr_mults=mults, vskip=vskip)
            row = {"variant": kind, "seed": seed, "data_seed": data_seed, "init_seed": init_seed,
                   "params": model.num_params(), "secs": secs}
            if logger is not None:
                row["history"] = logger.history
                row["induction_step"] = first_step(logger.history, "dense_mass", 0.5)
                row["solved_step"] = first_step(logger.history, "accuracy", 0.9)
                if a.prev_token:
                    row["prev_token_step"] = first_step(logger.history, "prev_mass", 0.5)
                print(f"    {kind}: dense_mass >= .5 in some layer at step {row['induction_step']}, "
                      f"accuracy >= .9 at step {row['solved_step']}", flush=True)
            for m in a.lengths:
                row[f"len_x{m}"] = recall_accuracy(model, a.seq_len * m, a.pairs, **task)
            for m in a.more_pairs:
                row[f"pairs_x{m}"] = recall_accuracy(model, a.seq_len * m, a.pairs * m, **task)
            if a.distance_edges:
                for m in a.lengths:
                    by = recall_by_distance(model, a.seq_len * m, a.pairs, a.distance_edges, **task)
                    row.update({f"dist_x{m}_{b}": acc for b, (acc, _) in by.items()})
            if a.probe and cfg.dsa_topk > 0:
                probe = stored_pair_probe(model, a.seq_len, a.pairs, **task)
                row.update({f"probe_{name}": vals for name, vals in probe.items()})
            rows.append(row)
            cells = " | ".join(f"{k} {v:.3f}" for k, v in row.items() if k.startswith(("len_", "pairs_", "dist_")))
            print(f"seed {seed} | {kind:9s} | params {row['params']:,} | {cells} | {secs:.0f}s", flush=True)
            for k, v in row.items():
                if k.startswith("probe_"):
                    print(f"    {k[6:]:10s} per layer: " + " ".join(f"{x:.3f}" for x in v), flush=True)
    if len(a.seeds) > 1:
        print_reliability(rows)
    return rows


def run_lm(a):
    tok = BPETokenizer.load(a.tokenizer)
    cfg0 = PRESETS["nano"]
    ds = TokenDataset.from_text_file(a.data, tok, cfg0.context_length)
    rows = []
    for seed in a.seeds:
        for kind in a.variants:
            over = parse_variant(kind)
            warm, anneal, mults = over.pop("_warm"), over.pop("_anneal", 0), over.pop("_lr_mults", None)
            vskip, abinit = over.pop("_vskip", (0, 0)), over.pop("_abinit", "")
            cfg = ModelConfig(**{**cfg0.to_dict(), "vocab_size": tok.vocab_size, **over})
            model = build_model(cfg, seed, abinit)
            secs = fit(model, ds, a, seed, "checkpoints/recall_experiment", dense_steps=warm, anneal=anneal,
                       lr_mults=mults, vskip=vskip)
            losses = lm_loss_by_length(model, ds.splits["val"], a.lengths, n_windows=a.windows)
            rows.append({"variant": kind, "seed": seed, "secs": secs, **{f"loss_{n}": v for n, v in losses.items()}})
            cells = " | ".join(f"@{n} {v:.3f}" for n, v in losses.items())
            print(f"seed {seed} | {kind:9s} | {cells} | {secs:.0f}s", flush=True)
    return rows


def _variant(kind: str) -> str:
    parse_variant(kind)              # validate early, keep the name
    return kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["mqar", "lm"])
    ap.add_argument("--variants", nargs="+", default=["attention", "hybrid", "deltanet"], type=_variant,
                    help=f"{', '.join(RATIOS)}, window<W>, dsa<K>[-warm<N>][-explore<n>[-anneal<N>]][-klall]")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=None, help="default: 2000 (mqar) / 400 (lm)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-3 (mqar: 3e-3 stalls attention before it forms an induction head) / 3e-3 (lm)")
    ap.add_argument("--warmup", type=int, default=None, help="lr warm-up steps (default: min(100, steps // 10))")
    ap.add_argument("--weight-decay", type=float, default=None, help="default: 0 (mqar) / 0.1 (lm)")
    # mqar
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--n-keys", type=int, default=32)
    ap.add_argument("--n-values", type=int, default=32)
    ap.add_argument("--n-noise", type=int, default=8)
    ap.add_argument("--data-seed", type=int, default=None, help="pin the MQAR batch order (default: each --seeds value)")
    ap.add_argument("--init-seed", type=int, default=None, help="pin the model initialisation (default: each --seeds value)")
    ap.add_argument("--more-pairs", type=int, nargs="*", default=[2, 4], help="also test this many × more pairs (in a this many × longer sequence)")
    ap.add_argument("--distance-edges", type=int, nargs="*", default=[], help="also split recall by query→key distance at these edges")
    ap.add_argument("--probe", action="store_true", help="DSA variants: does the indexer pick each query's answer (per layer)")
    ap.add_argument("--probe-every", type=int, default=0, help="log the MQAR probes during training every N steps (0 = off)")
    ap.add_argument("--prev-token", action="store_true", help="with --probe-every: also log the previous-token mass per layer")
    ap.add_argument("--value-norms", action="store_true",
                    help="with --probe-every: also log the value skip's energy share per layer (llm/value_probe.py)")
    # both: mqar = multiples of --seq-len, lm = absolute lengths
    ap.add_argument("--lengths", type=int, nargs="+", default=None, help="default: 1 2 4 8 (mqar) / 128 256 512 (lm)")
    # lm
    ap.add_argument("--data", default="data/corpus.txt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--json", default=None, help="also write the results here")
    a = ap.parse_args()
    mqar = a.task == "mqar"
    a.steps = a.steps or (2000 if mqar else 400)
    a.lr = a.lr or (1e-3 if mqar else 3e-3)
    a.weight_decay = a.weight_decay if a.weight_decay is not None else (0.0 if mqar else 0.1)
    a.lengths = a.lengths or ([1, 2, 4, 8] if mqar else [128, 256, 512])
    rows = run_mqar(a) if mqar else run_lm(a)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
