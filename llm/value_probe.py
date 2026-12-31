"""Value-path diagnostics for attention layers: where do the values come from, and how hard are they pushed?

Part 2b-iii-a of the MLA-on-MQAR series (docs/advanced/mla-nope-gate.md) found that reading the values through
MLA's latent blocks the induction head, and part 2b-iii-b-1 (docs/advanced/mla-value-skip.md) that a direct value
skip from x, annealed away, lets MLA learn on 4 of 10 seeds. Two questions follow, and this module measures both:

1. **How much of the values comes from each path?** In a scaffolded MLA layer

       v_h = W_uv[h] · c_kv  +  alpha · W_vx[h] · x

   `value_path_norms` reports, per attention layer, the RMS of the latent part, the RMS of the skip part and the
   skip's share of the energy, ||skip||² / (||latent||² + ||skip||²), on fixed MQAR sequences. Share 1 = the
   values are all skip, 0 = plain MLA. For GQA layers (`model.Attention`) the "latent" column is just W_v · x.

2. **How strongly does the loss push the value weights at init?** `value_grad_norms` backpropagates the training
   loss of one batch and reports, per layer, the Frobenius norm of the gradient on the weights that produce the
   values — `wv` for GQA; the value rows of `w_ukv` (W_uv) and, if present, `w_vx` for MLA — both raw and
   relative to the weight's own norm (||grad|| / ||W||, comparable across shapes: a relative gradient of .01 with
   lr 1e-3 under Adam is a different story than under SGD, but the ratio between architectures is what matters).

Both read the input of each attention layer with a forward pre-hook, so they work on any `GPT` without changes to
the model, and run under `torch.random.fork_rng`, so calling them does not change a training run.
"""
from __future__ import annotations

import torch

from .mla import MLAttention
from .model import Attention
from .recall import ensure_length, mqar_batch


def attention_layers(model) -> list[torch.nn.Module]:
    """The softmax-attention modules of `model` (GQA `Attention` or `MLAttention`), in layer order."""
    return [m for m in model.modules() if isinstance(m, (Attention, MLAttention))]


def value_parts(attn, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The values of one attention layer for layer input x (B, T, d_model), split by path.

    Returns (main, skip), each (B, H_kv, T, head_dim): GQA -> (W_v x, None); MLA -> (W_uv c_kv, alpha · W_vx x),
    skip None when the layer has no value skip (or alpha = 0). main + skip are exactly the values `_naive` uses.
    """
    B, T, _ = x.shape
    if isinstance(attn, Attention):
        return attn.wv(x).view(B, T, attn.n_kv, attn.hd).transpose(1, 2), None
    c_kv, _ = attn.latent(x)
    w_uv = attn._ukv_weight().view(attn.H, 2 * attn.hd, attn.dc)[:, attn.hd:]   # (H, head_dim, d_c)
    main = torch.einsum("btc,hdc->bhtd", c_kv.squeeze(1), w_uv)
    scale = attn.latent_v_scale()            # mla_uv_ramp: (1 - alpha) while the skip is on
    if scale is not None:
        main = main * scale
    skip = None
    if attn.v_skip_on:
        skip = (attn.v_skip * attn.w_vx(x)).view(B, T, attn.H, attn.hd).transpose(1, 2)
    return main, skip


def _layer_inputs(model, x: torch.Tensor) -> list[torch.Tensor]:
    """Run model(x) once and return the input of every attention layer (captured by forward pre-hooks)."""
    seen, hooks = [], []
    for attn in attention_layers(model):
        hooks.append(attn.register_forward_pre_hook(lambda mod, args: seen.append(args[0].detach())))
    try:
        model(x)
    finally:
        for h in hooks:
            h.remove()
    return seen


def _rms(t: torch.Tensor | None) -> float:
    return 0.0 if t is None else float(t.float().pow(2).mean().sqrt())


@torch.no_grad()
def value_path_norms(model, seq_len: int, n_pairs: int, batch_size: int = 32, seed: int = 123,
                     **task) -> dict[str, list[float]]:
    """Per attention layer: {"main_rms": [...], "skip_rms": [...], "skip_share": [...]} on one MQAR batch.

    skip_share = ||skip||² / (||main||² + ||skip||²) — 0 for plain MLA / GQA, near 1 when the skip dominates.
    """
    was_training = model.training
    model.eval()
    ensure_length(model, seq_len)
    try:
        with torch.random.fork_rng(devices=[]):
            g = torch.Generator().manual_seed(seed)
            x, _ = mqar_batch(batch_size, seq_len, n_pairs, generator=g, **task)
            inputs = _layer_inputs(model, x)
        out = {"main_rms": [], "skip_rms": [], "skip_share": []}
        for attn, h in zip(attention_layers(model), inputs):
            main, skip = value_parts(attn, h)
            m2 = float(main.float().pow(2).sum())
            s2 = 0.0 if skip is None else float(skip.float().pow(2).sum())
            out["main_rms"].append(_rms(main))
            out["skip_rms"].append(_rms(skip))
            out["skip_share"].append(s2 / (m2 + s2) if m2 + s2 > 0 else 0.0)
        return out
    finally:
        model.train(was_training)


def _value_weights(attn) -> dict[str, tuple[torch.Tensor, slice | None]]:
    """name -> (parameter, rows that make the values or None for all rows)."""
    if isinstance(attn, Attention):
        return {"v": (attn.wv.weight, None)}
    if getattr(attn, "wv_x", None) is not None:   # scripts/mla_recall_ablation.py "vx": values from x
        out = {"v": (attn.wv_x.weight, None)}
    else:
        out = {"v": (attn.w_ukv.weight, "uv")}
    if attn.w_vx is not None:
        out["v_skip"] = (attn.w_vx.weight, None)
    return out


def _value_rows(attn, t: torch.Tensor) -> torch.Tensor:
    """The W_uv rows of a (H·2·head_dim, d_c) w_ukv-shaped tensor (masked like _ukv_weight for split latents)."""
    if attn.split:
        t = t * attn.ukv_mask
    return t.view(attn.H, 2 * attn.hd, attn.dc)[:, attn.hd:]


def value_grad_norms(model, x: torch.Tensor, y: torch.Tensor) -> dict[str, list[float]]:
    """Gradient of the training loss on the value-producing weights, per attention layer.

    Returns {"v_grad": [...], "v_rel": [...]} and, if any layer has a value skip, {"skip_grad", "skip_rel"}
    (0 for layers without one). *_rel = ||grad|| / ||W||. Gradients already on the model are left untouched
    (computed with torch.autograd.grad, nothing is accumulated into .grad).
    """
    layers = attention_layers(model)
    wanted = [(i, name, p, rows) for i, a in enumerate(layers) for name, (p, rows) in _value_weights(a).items()]
    with torch.random.fork_rng(devices=[]):
        _, loss = model(x, y)
        grads = torch.autograd.grad(loss, [p for _, _, p, _ in wanted], allow_unused=True)
    n = len(layers)
    out = {"v_grad": [0.0] * n, "v_rel": [0.0] * n}
    if any(name == "v_skip" for _, name, _, _ in wanted):
        out.update(skip_grad=[0.0] * n, skip_rel=[0.0] * n)
    for (i, name, p, rows), g in zip(wanted, grads):
        g = torch.zeros_like(p) if g is None else g
        w = p.detach()
        if rows == "uv":
            g, w = _value_rows(layers[i], g), _value_rows(layers[i], w)
        key = "v" if name == "v" else "skip"
        out[f"{key}_grad"][i] = float(g.norm())
        out[f"{key}_rel"][i] = float(g.norm() / w.norm().clamp_min(1e-12))
    return out


def mean_value_grad_norms(model, ds, n_batches: int = 8, batch_size: int = 32, seed: int = 0) -> dict[str, list[float]]:
    """`value_grad_norms` averaged over n_batches MQAR batches shaped like those of the MQARDataset `ds` (its
    length and task), drawn from a fresh generator seeded with `seed`: different models see the same sequences,
    and ds's own training / validation streams are not advanced."""
    g = torch.Generator().manual_seed(seed)
    batches = [mqar_batch(batch_size, ds.T, generator=g, **ds.kw) for _ in range(n_batches)]
    total: dict[str, list[float]] = {}
    for x, y in batches:
        for k, vals in value_grad_norms(model, x, y).items():
            acc = total.setdefault(k, [0.0] * len(vals))
            for j, v in enumerate(vals):
                acc[j] += v / n_batches
    return total
