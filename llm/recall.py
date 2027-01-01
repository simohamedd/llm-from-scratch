"""Recall and long-context evaluation — can a model look things up, and does it still work past its training length?

Validation loss on ordinary text says little about *recall*: most next tokens can be guessed from the
last few words. The gap between softmax attention and linear-attention / state-space layers shows
up on tasks where the answer was written once, far back, and must be retrieved exactly. The
standard probe is **multi-query associative recall (MQAR)** from Zoology (Arora et al., 2023):

    k₁ v₁ k₂ v₂ … k_N v_N   noise noise  k₇ v₇  noise  k₂ v₂  noise …
    └──── N key-value pairs ───┘          └─ queries: after each key, predict its value ─┘

Only the value after a *query* key is scored (targets −100 elsewhere), so a model can only get it
right by recalling the pair from the start of the sequence. Softmax attention can do this with one
induction-style head at any distance it has learned to handle; a linear-attention layer must keep
all N associations in its fixed d_k × d_v state S, so its accuracy drops once N gets close to its
capacity (and the delta rule's overwrite + decay decide how gracefully).

Two kinds of stress test, both evaluated on a model trained at one length L with N pairs:
  * **longer sequences** (more noise between the pairs and the queries) — the attention layers see
    RoPE positions they never trained on; DeltaNet layers have no positions but must hold S longer;
  * **more pairs** at the same length — memory capacity.

`lm_loss_by_length` is the matching check on real text: next-token loss on windows of 1×, 2×, 4×
the training context (the loss should not blow up if a model generalises past its training length).

Vocabulary layout of the MQAR task: [0, n_noise) noise, then n_keys keys, then n_values values.
"""
from __future__ import annotations

import torch


def mqar_vocab_size(n_keys: int = 64, n_values: int = 64, n_noise: int = 16) -> int:
    return n_noise + n_keys + n_values


def mqar_batch(batch_size: int, seq_len: int, n_pairs: int, n_keys: int = 64, n_values: int = 64,
               n_noise: int = 16, n_queries: int | None = None, generator: torch.Generator | None = None):
    """Sample an MQAR batch. Returns (x, y): (B, seq_len) inputs and next-token targets.

    The first 2·n_pairs tokens are the pairs (distinct keys, random values). The rest is random noise
    with n_queries (default: n_pairs) queried pairs "k v" dropped in at random, non-overlapping slots.
    Queried pairs are drawn *with replacement*: if every pair were asked exactly once, a model could
    answer the last queries by elimination ("the one value not asked yet") without any recall.
    y[t] is the value at the position of each query key, −100 everywhere else.
    """
    n_queries = n_pairs if n_queries is None else n_queries
    assert n_pairs <= n_keys, "need a distinct key per pair"
    slots = (seq_len - 2 * n_pairs) // 2                       # room for 2-token "k v" queries after the pairs
    assert slots >= n_queries, f"seq_len={seq_len} too short for {n_pairs} pairs + {n_queries} queries"
    g = generator
    key0, val0 = n_noise, n_noise + n_keys
    x = torch.randint(n_noise, (batch_size, seq_len), generator=g)            # noise everywhere to start
    y = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    for b in range(batch_size):
        keys = key0 + torch.randperm(n_keys, generator=g)[:n_pairs]
        vals = val0 + torch.randint(n_values, (n_pairs,), generator=g)
        x[b, 0:2 * n_pairs:2], x[b, 1:2 * n_pairs:2] = keys, vals
        which = torch.randint(n_pairs, (n_queries,), generator=g)              # which pairs get asked about
        where = 2 * n_pairs + 2 * torch.randperm(slots, generator=g)[:n_queries]
        x[b, where], x[b, where + 1] = keys[which], vals[which]
        y[b, where] = vals[which]                                              # predict v right after seeing k
    return x, y


class MQARDataset:
    """Endless MQAR batches with the `.batch(split, batch_size, device)` interface `llm.trainer.train` uses.

    "train" and "val" draw from separate generators, so a run is reproducible from `seed`.
    """

    def __init__(self, seq_len: int = 128, n_pairs: int = 8, n_keys: int = 64, n_values: int = 64,
                 n_noise: int = 16, seed: int = 0):
        self.T, self.kw = seq_len, dict(n_pairs=n_pairs, n_keys=n_keys, n_values=n_values, n_noise=n_noise)
        self.gens = {"train": torch.Generator().manual_seed(seed), "val": torch.Generator().manual_seed(seed + 10**6)}
        self.vocab_size = mqar_vocab_size(n_keys, n_values, n_noise)

    def batch(self, split: str, batch_size: int, device: str = "cpu"):
        x, y = mqar_batch(batch_size, self.T, generator=self.gens[split], **self.kw)
        return x.to(device), y.to(device)


def ensure_length(model, seq_len: int):
    """Make the RoPE table long enough for seq_len (keeps the model's scaling settings; plain RoPE by default)."""
    if seq_len > model.rope_cos.shape[0]:
        model.set_rope_scaling(model.cfg.rope_scaling, model.cfg.rope_factor, max_len=seq_len)
    return model


@torch.no_grad()
def recall_accuracy(model, seq_len: int, n_pairs: int, n_batches: int = 4, batch_size: int = 32, seed: int = 123,
                    **task) -> float:
    """Fraction of query values the model predicts exactly (argmax), on fresh MQAR sequences of seq_len."""
    was_training = model.training
    model.eval()
    ensure_length(model, seq_len)
    g = torch.Generator().manual_seed(seed)
    device = next(model.parameters()).device
    hit = total = 0
    for _ in range(n_batches):
        x, y = mqar_batch(batch_size, seq_len, n_pairs, generator=g, **task)
        logits, _ = model(x.to(device), all_logits=True)
        mask = y.to(device) != -100
        hit += (logits.argmax(-1)[mask] == y.to(device)[mask]).sum().item()
        total += mask.sum().item()
    model.train(was_training)
    return hit / total


@torch.no_grad()
def lm_loss_by_length(model, ids: torch.Tensor, lengths, n_windows: int = 32, batch_size: int = 8,
                      seed: int = 0) -> dict[int, float]:
    """Next-token loss on n_windows random windows of each length from a 1-D token tensor (same starts for all models)."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    out = {}
    for n in lengths:
        ensure_length(model, n)
        g = torch.Generator().manual_seed(seed)
        starts = torch.randint(len(ids) - n - 1, (n_windows,), generator=g)
        total = 0.0
        for i in range(0, n_windows, batch_size):
            s = starts[i:i + batch_size]
            x = torch.stack([ids[j:j + n] for j in s]).to(device)
            y = torch.stack([ids[j + 1:j + 1 + n] for j in s]).to(device)
            total += model(x, y)[1].item() * len(s)
        out[n] = total / n_windows
    model.train(was_training)
    return out


def query_distances(x: torch.Tensor, y: torch.Tensor, n_pairs: int) -> torch.Tensor:
    """How far back each scored query has to look: query position − position of its stored key.

    x, y: an MQAR batch from `mqar_batch`. Returns a (B, seq_len) long tensor, −1 where y is −100.
    The stored key is the copy among the first 2·n_pairs tokens (keys are distinct there).
    """
    B, T = x.shape
    dist = torch.full((B, T), -1, dtype=torch.long)
    keys = x[:, 0:2 * n_pairs:2]                                              # (B, n_pairs) at positions 0, 2, 4, ...
    b, t = (y != -100).nonzero(as_tuple=True)
    slot = (keys[b] == x[b, t][:, None]).float().argmax(-1)                   # which pair this query asks for
    dist[b, t] = t - 2 * slot
    return dist


@torch.no_grad()
def recall_by_distance(model, seq_len: int, n_pairs: int, edges, n_batches: int = 4, batch_size: int = 32,
                       seed: int = 123, **task) -> dict[str, tuple[float, int]]:
    """Exact recall split by how far back the needed pair is (see `query_distances`).

    edges: increasing bucket boundaries, e.g. (16, 32, 64) → buckets "<16", "16-31", "32-63", ">=64".
    Returns {bucket: (accuracy, n_queries)}; empty buckets get (nan, 0). Same sequences as
    `recall_accuracy` with the same seed, so the count-weighted mean of the buckets equals it.

    This is the probe that separates a sliding window (it simply cannot see a key more than W tokens
    back) from top-k attention chosen by content (it can, if it picks the right keys).
    """
    was_training = model.training
    model.eval()
    ensure_length(model, seq_len)
    g = torch.Generator().manual_seed(seed)
    device = next(model.parameters()).device
    edges = list(edges)
    names = ([f"<{edges[0]}"] + [f"{lo}-{hi - 1}" for lo, hi in zip(edges, edges[1:])] + [f">={edges[-1]}"])
    hit, total = torch.zeros(len(names)), torch.zeros(len(names))
    for _ in range(n_batches):
        x, y = mqar_batch(batch_size, seq_len, n_pairs, generator=g, **task)
        logits, _ = model(x.to(device), all_logits=True)
        mask = y != -100
        ok = (logits.argmax(-1).cpu() == y)[mask].float()
        bucket = torch.bucketize(query_distances(x, y, n_pairs)[mask], torch.tensor(edges), right=True)
        hit.index_add_(0, bucket, ok)
        total.index_add_(0, bucket, torch.ones_like(ok))
    model.train(was_training)
    return {n: ((h / c).item() if c > 0 else float("nan"), int(c)) for n, h, c in zip(names, hit, total)}


def answer_positions(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """(B, T, T) bool: for each scored query t, the earlier positions p < t that hold its answer.

    That is every value token right after an earlier copy of the same key (x[p−1] == x[t]): the
    stored pair, plus any earlier query of the same pair. An induction head attends exactly there.
    """
    B, T = x.shape
    prev = torch.cat([torch.full((B, 1), -1, dtype=x.dtype), x[:, :-1]], dim=1)    # token before each position
    same = prev[:, None, :] == x[:, :, None]                                         # (B, T, T): x[p-1] == x[t]
    earlier = torch.ones(T, T, dtype=torch.bool).tril(-1)
    return same & earlier & (y != -100)[:, :, None]


@torch.no_grad()
def stored_pair_probe(model, seq_len: int, n_pairs: int, n_batches: int = 2, batch_size: int = 32,
                      seed: int = 123, **task) -> dict[str, list[float]]:
    """Per DSA layer, on MQAR queries: does the indexer pick the answer, and does attention want it?

      * "hit"        — share of queries whose top-k contains an answer position (`answer_positions`)
      * "dense_mass" — dense softmax attention mass (mean over heads) on the answer positions:
                       does the trunk's q·k point at the answer at all, if it were allowed to read it?
      * "kept_mass"  — `selection_recall`'s indexer number: share of the dense mass the top-k keeps

    Separates "the indexer fails to find the key" (low hit, high dense_mass) from "the trunk never
    learned to look for it" (low dense_mass: nothing for the indexer to imitate).
    """
    from .gated_attention import attention_probs
    from .sparse_attention import indexer_masks, selection_recall, softmax_attention_blocks
    was_training = model.training
    model.eval()
    ensure_length(model, seq_len)
    g = torch.Generator().manual_seed(seed)
    device = next(model.parameters()).device
    sums: dict[str, list[float]] = {"hit": [], "dense_mass": [], "kept_mass": []}
    for _ in range(n_batches):
        x, y = mqar_batch(batch_size, seq_len, n_pairs, generator=g, **task)
        ans = answer_positions(x, y).to(device)
        q = (y != -100).to(device)
        x = x.to(device)
        sels = indexer_masks(model, x)
        attn = softmax_attention_blocks(model)
        probs = [p for b, p in zip(attn, attention_probs(model, x)) if b.attn.indexer is not None]
        kept = selection_recall(model, x)["indexer"]
        hit = [((s & ans).any(-1)[q].float().mean().item()) for s in sels]
        mass = [((p.float().mean(1) * ans).sum(-1)[q].mean().item()) for p in probs]
        for name, vals in (("hit", hit), ("dense_mass", mass), ("kept_mass", kept)):
            if not sums[name]:
                sums[name] = [0.0] * len(vals)
            sums[name] = [a + v / n_batches for a, v in zip(sums[name], vals)]
    model.train(was_training)
    return sums


# ---------------------------------------------------------------------------------------------------
# Training dynamics: watch the induction head form (docs/advanced/dsa-training-dynamics.md)
# ---------------------------------------------------------------------------------------------------

@torch.no_grad()
def answer_mass(model, seq_len: int, n_pairs: int, n_batches: int = 1, batch_size: int = 32, seed: int = 123,
                **task) -> list[float]:
    """Dense softmax attention mass on each MQAR query's answer positions, per softmax-attention layer.

    The same number as `stored_pair_probe`'s "dense_mass", but for every Attention / MLAttention layer
    of any model (dense, sliding window, DSA), so a dense baseline can be watched too. An induction
    head shows up as one layer whose mass jumps from ~1/(distance) to most of the row.
    """
    from .gated_attention import attention_probs
    was_training = model.training
    model.eval()
    ensure_length(model, seq_len)
    g = torch.Generator().manual_seed(seed)
    device = next(model.parameters()).device
    out: list[float] = []
    for _ in range(n_batches):
        x, y = mqar_batch(batch_size, seq_len, n_pairs, generator=g, **task)
        ans, q = answer_positions(x, y).to(device), (y != -100).to(device)
        vals = [((p.float().mean(1) * ans).sum(-1)[q].mean().item()) for p in attention_probs(model, x.to(device))]
        out = [a + v / n_batches for a, v in zip(out or [0.0] * len(vals), vals)]
    model.train(was_training)
    return out


@torch.no_grad()
def previous_token_mass(model, seq_len: int, n_pairs: int, n_batches: int = 1, batch_size: int = 32,
                        seed: int = 123, **task) -> list[float]:
    """Attention mass a value token puts on the token right before it, per softmax-attention layer, best head.

    An induction head needs two steps: an earlier layer copies "the key before me" into each value
    position (a previous-token head), then a later layer matches the query key against that copy and
    reads the value. This probe watches the first step: for every Attention / MLAttention layer it
    averages, over all value tokens t of fixed MQAR sequences (stored pairs and queried pairs), the
    weight each head puts on t-1, and keeps the largest head. A uniform head gives ~1/(t+1); a
    previous-token head gives ~1. Used in docs/advanced/mla-recall.md.
    """
    from .gated_attention import attention_probs
    was_training = model.training
    model.eval()
    ensure_length(model, seq_len)
    g = torch.Generator().manual_seed(seed)
    device = next(model.parameters()).device
    val0 = task.get("n_noise", 16) + task.get("n_keys", 64)        # values are the top of the vocabulary
    out: list[float] = []
    for _ in range(n_batches):
        x, _ = mqar_batch(batch_size, seq_len, n_pairs, generator=g, **task)
        is_val = (x[:, 1:] >= val0).to(device)                       # (B, T-1): position t = 1..T-1 is a value
        vals = []
        for p in attention_probs(model, x.to(device)):              # (B, H, T, T)
            prev = p.float().diagonal(offset=-1, dim1=-2, dim2=-1)    # (B, H, T-1): weight of row t on t-1
            per_head = (prev * is_val[:, None]).sum(dim=(0, 2)) / is_val.sum()
            vals.append(per_head.max().item())
        out = [a + v / n_batches for a, v in zip(out or [0.0] * len(vals), vals)]
    model.train(was_training)
    return out


@torch.no_grad()
def selection_layout(model, seq_len: int, n_pairs: int, n_batches: int = 1, batch_size: int = 32, seed: int = 123,
                     **task) -> dict[str, list[float]]:
    """Where each DSA layer's top-k goes for MQAR queries, per layer (mean over scored queries):

      * "pairs_share" — share of the selected keys inside the stored-pairs block (positions < 2·n_pairs)
      * "local_share" — share of the selected keys among the query's own k most recent positions
      * "stored_hit"  — share of queries whose selection holds the *stored* value (the copy in the pairs
                        block, not an earlier query of the same pair — `stored_pair_probe`'s "hit" counts both)

    A query at position t has t+1 causal keys; with k keys picked, a uniform pick puts 2·n_pairs/(t+1)
    of them in the pairs block. "local_share" near 1 = the indexer is a sliding window.
    """
    from .sparse_attention import indexer_masks
    was_training = model.training
    model.eval()
    ensure_length(model, seq_len)
    g = torch.Generator().manual_seed(seed)
    device = next(model.parameters()).device
    sums: dict[str, list[float]] = {"pairs_share": [], "local_share": [], "stored_hit": []}
    T = seq_len
    pos = torch.arange(T, device=device)
    in_pairs = (pos < 2 * n_pairs)[None, None, :]                                       # (1, 1, T)
    for _ in range(n_batches):
        x, y = mqar_batch(batch_size, seq_len, n_pairs, generator=g, **task)
        q = (y != -100).to(device)
        dist = query_distances(x, y, n_pairs).to(device)                                # t − stored key position
        stored = torch.zeros(x.shape[0], T, T, dtype=torch.bool, device=device)
        b, t = q.nonzero(as_tuple=True)
        stored[b, t, t - dist[b, t] + 1] = True                                         # the stored value position
        for li, sel in enumerate(indexer_masks(model, x.to(device))):
            k = sel.sum(-1, keepdim=True).clamp(min=1).float()                          # (B, T, 1) keys picked
            n_sel = int(sel[0, -1].sum())
            local = (pos[None, :] > pos[:, None] - n_sel) & (pos[None, :] <= pos[:, None])  # last k positions
            vals = {"pairs_share": ((sel & in_pairs).sum(-1) / k.squeeze(-1))[q].mean().item(),
                    "local_share": ((sel & local[None]).sum(-1) / k.squeeze(-1))[q].mean().item(),
                    "stored_hit": (sel & stored).any(-1)[q].float().mean().item()}
            for name, v in vals.items():
                if len(sums[name]) <= li:
                    sums[name].append(0.0)
                sums[name][li] += v / n_batches
    model.train(was_training)
    return sums


class ProbeLogger:
    """An `on_step` hook for `llm.trainer.train` that records the MQAR probes every `every` steps.

        logger = ProbeLogger(seq_len=128, n_pairs=8, every=100, n_keys=32, n_values=32, n_noise=8)
        train(model, MQARDataset(128, 8, ...), tc, on_step=logger)
        logger.history   # [{"step": 0, "explore": 16, "accuracy": .14, "dense_mass": [...], "hit": [...], ...}, ...]

    Each row has the step, the current number of DSA exploration keys, exact-recall accuracy, the dense
    attention mass on the answer per attention layer (`answer_mass`) and, for DSA models, the indexer
    numbers of `stored_pair_probe` ("hit", "kept_mass") and `selection_layout`; with prev_token=True also
    the best head's mass on the previous token per layer (`previous_token_mass`, "prev_mass"), and with
    value_norms=True the value skip's energy share per layer (`llm.value_probe.value_path_norms`, "skip_share"). The probes run on their
    own fixed sequences (seed) under `torch.random.fork_rng`, so logging does not change the training
    run: the same seed gives the same weights with or without the logger (tested).
    """

    def __init__(self, seq_len: int, n_pairs: int, every: int = 100, n_batches: int = 1, batch_size: int = 32,
                 seed: int = 123, log=None, prev_token: bool = False, value_norms: bool = False, **task):
        self.seq_len, self.n_pairs, self.every = seq_len, n_pairs, every
        self.prev_token = prev_token      # also log previous_token_mass as "prev_mass"
        self.value_norms = value_norms    # also log the value skip's energy share per layer as "skip_share"
        self.kw = dict(n_batches=n_batches, batch_size=batch_size, seed=seed, **task)
        self.log, self.history = log, []

    def __call__(self, step: int, model) -> None:
        if step % self.every:
            return
        from .sparse_attention import indexers
        ixs = indexers(model)
        with torch.random.fork_rng(devices=[]):
            row = {"step": step, "explore": ixs[0].explore if ixs else 0,
                   "accuracy": recall_accuracy(model, self.seq_len, self.n_pairs, **self.kw),
                   "dense_mass": answer_mass(model, self.seq_len, self.n_pairs, **self.kw)}
            if self.prev_token:
                row["prev_mass"] = previous_token_mass(model, self.seq_len, self.n_pairs, **self.kw)
            if self.value_norms:
                from .value_probe import value_path_norms
                vn = value_path_norms(model, self.seq_len, self.n_pairs, batch_size=self.kw["batch_size"],
                                      seed=self.kw["seed"], **{k: v for k, v in self.kw.items()
                                                               if k not in ("n_batches", "batch_size", "seed")})
                row["skip_share"] = vn["skip_share"]
            if ixs:
                probe = stored_pair_probe(model, self.seq_len, self.n_pairs, **self.kw)
                row.update(hit=probe["hit"], kept_mass=probe["kept_mass"],
                           **selection_layout(model, self.seq_len, self.n_pairs, **self.kw))
        self.history.append(row)
        if self.log is not None:
            lists = " | ".join(f"{k} " + " ".join(f"{v:.2f}" for v in vals)
                               for k, vals in row.items() if isinstance(vals, list))
            self.log(f"step {step:5d} | explore {row['explore']:2d} | acc {row['accuracy']:.3f} | {lists}")


def first_step(history: list[dict], key: str, threshold: float, layer: int | None = None) -> int | None:
    """First logged step whose `key` reaches `threshold` (for a per-layer list: in `layer`, or in any layer
    if layer is None). None if it never does. E.g. first_step(h, "dense_mass", 0.5) = when an induction
    head formed; first_step(h, "accuracy", 0.9) = when the task was solved."""
    for row in history:
        v = row[key]
        v = (max(v) if layer is None else v[layer]) if isinstance(v, list) else v
        if v >= threshold:
            return row["step"]
    return None


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval for a success rate of k out of n (e.g. seeds that learn a task).

    With a handful of seeds the plain k/n says little: 5 / 5 is still compatible with a true rate of
    ~.57, and 2 / 5 with anything from ~.12 to ~.77. Wilson's interval stays inside [0, 1] and is not
    degenerate at k = 0 or k = n, which is exactly where seed counts tend to land. (0, 1) for n = 0.
    """
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    return max(0.0, centre - half), min(1.0, centre + half)


def seed_reliability(rows: list[dict], key: str = "len_x1", threshold: float = 0.9,
                     group: str = "variant") -> dict[str, dict]:
    """How often does each variant learn the task across seeds?

    rows: one dict per run (as `scripts/recall_experiment.py` writes them), each with `group` (the
    variant name), "seed" and the final accuracy under `key`. A run *learns* if accuracy >= threshold.
    Returns, per variant in first-seen order: runs, learned, rate, the Wilson interval (lo, hi), the
    seeds that failed and, when the rows carry "solved_step" (logged with --probe-every), the (lower) median
    step at which the runs that learned crossed .9 (None if none did or nothing was logged).
    """
    out: dict[str, dict] = {}
    for r in rows:
        s = out.setdefault(r[group], {"runs": 0, "learned": 0, "failed_seeds": [], "_steps": []})
        s["runs"] += 1
        if r[key] >= threshold:
            s["learned"] += 1
            if r.get("solved_step") is not None:
                s["_steps"].append(r["solved_step"])
        else:
            s["failed_seeds"].append(r["seed"])
    for s in out.values():
        steps = sorted(s.pop("_steps"))
        s["rate"] = s["learned"] / s["runs"]
        s["lo"], s["hi"] = wilson_interval(s["learned"], s["runs"])
        s["median_solved_step"] = steps[(len(steps) - 1) // 2] if steps else None
    return out


def fisher_exact(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided Fisher exact test: is "k1 of n1 seeds learn" different from "k2 of n2 seeds learn"?

    The 2 × 2 table [[k1, n1 − k1], [k2, n2 − k2]] has fixed margins; under "both variants have the
    same success rate" the count in the top-left cell is hypergeometric:

        P(X = x) = C(K, x) · C(N − K, n1 − x) / C(N, n1),   K = k1 + k2, N = n1 + n2

    The p-value sums P(X = x) over every table at most as likely as the observed one (the usual
    two-sided rule, as in scipy.stats.fisher_exact). Exact, so it is valid for the small seed counts
    where a chi-square test is not: 10 / 10 vs 0 / 10 gives p ≈ 1.1e-5, 10 / 10 vs 6 / 10 is p ≈ .087,
    and 5 / 5 vs 2 / 5 only p ≈ .17.
    """
    from math import comb
    if not (0 <= k1 <= n1 and 0 <= k2 <= n2):
        raise ValueError(f"need 0 <= k <= n, got {k1}/{n1} and {k2}/{n2}")
    K, N = k1 + k2, n1 + n2
    total = comb(N, n1)
    probs = [comb(K, x) * comb(N - K, n1 - x) / total for x in range(max(0, n1 - (N - K)), min(K, n1) + 1)]
    observed = comb(K, k1) * comb(N - K, n1 - k1) / total
    return min(1.0, sum(p for p in probs if p <= observed * (1 + 1e-7)))
