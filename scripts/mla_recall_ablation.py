"""Why plain MLA does not learn MQAR: ablate MLA's attention one piece at a time (docs/advanced/mla-recall.md).

GQA attention learns the MQAR recall task of llm/recall.py in ~1,000 steps; Multi-head Latent Attention
(llm/mla.py) with the same trunk stays at guessing level, whatever its latent size, RoPE width, lr or
number of steps. This script switches parts of MLAttention back towards plain attention and reruns
scripts/recall_experiment.py on the patched class, to find which part blocks learning:

    nonorm   no RMSNorm on the latent c_kv
    ropeall  RoPE also on the content part q_nope / k_nope (needs mla_rope_dim == head_dim, as mla32r32)
    nonope   no content logits: scores = q_rope · k_rope only (the latent is used for the values alone)
    vx       values from their own projection of x (n_heads · head_dim), not from the latent
    scale    softmax scale 1 / sqrt(mla_rope_dim) instead of 1 / sqrt(head_dim + mla_rope_dim)

Combine with "+": "nonope+vx" takes the latent out of both keys and values (what is left is GQA-like
attention whose only key is the shared rotary one). The patches change the training path (`_naive`)
only; the probes of --probe-every read MLA's own latent logits, so with nonope / ropeall / scale they
describe the unpatched scores — trust the accuracy, not the probes, for those.

    python scripts/mla_recall_ablation.py nonope+vx mqar --seq-len 128 --steps 2000 --seeds 0 \
        --variants mla32r32 --lengths 1 --more-pairs

Everything after the ablation name is passed to scripts/recall_experiment.py unchanged. A diagnostic,
not a feature: the patches live only in this process and nothing in llm/ changes.
"""
import runpy
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm import mla  # noqa: E402

ABLATIONS = ("nonorm", "ropeall", "nonope", "vx", "scale")


def parse(name: str) -> set[str]:
    parts = set(name.split("+"))
    unknown = parts - set(ABLATIONS)
    if unknown or not name:
        raise SystemExit(f"unknown ablation {sorted(unknown) or name!r}; choose from {', '.join(ABLATIONS)} (join with +)")
    return parts


def patch(parts: set[str]):
    """Patch mla.MLAttention in place (this process only). Returns a function that undoes the patch."""
    cls = mla.MLAttention
    init, forward, naive = cls.__init__, cls.forward, cls._naive

    def __init__(self, cfg, layer_idx):
        init(self, cfg, layer_idx)
        if "nonorm" in parts:
            self.kv_norm = nn.Identity()
        if "ropeall" in parts and self.hd != self.dr:
            raise SystemExit("ropeall needs mla_rope_dim == head_dim (e.g. variant mla32r32)")
        if "vx" in parts:     # values straight from the layer input, like Attention.wv
            self.wv_x = nn.Linear(cfg.d_model, self.H * self.hd, bias=False)
            nn.init.normal_(self.wv_x.weight, mean=0.0, std=0.02)

    def patched_forward(self, x, cos, sin, cache=None, absorb=None):
        self._abl_x, self._abl_rope = x, (cos, sin)      # the training path below needs them
        return forward(self, x, cos, sin, cache, absorb)

    def _naive(self, q_nope, q_rope, c_kv, k_rope, cache, pad_mask=None):
        assert cache is None and pad_mask is None, "the ablations patch training only"
        B, _, T, _ = q_nope.shape
        kv = F.linear(c_kv.squeeze(1), self._ukv_weight()).view(B, T, self.H, 2 * self.hd).transpose(1, 2)
        k_nope, v = kv.split([self.hd, self.hd], dim=-1)
        if "vx" in parts:
            v = self.wv_x(self._abl_x).view(B, T, self.H, self.hd).transpose(1, 2)
        if "ropeall" in parts:
            cos, sin = self._abl_rope
            q_nope, k_nope = mla.apply_rope(q_nope, cos, sin), mla.apply_rope(k_nope, cos, sin)
        if "nonope" in parts:
            q_nope = torch.zeros_like(q_nope)
        q = torch.cat([q_nope, q_rope], dim=-1)
        k = torch.cat([k_nope, k_rope.expand(-1, self.H, -1, -1)], dim=-1)
        scale = 1.0 / self.dr ** 0.5 if "scale" in parts else None     # None = SDPA's 1/sqrt(hd + dr)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)

    cls.__init__, cls.forward, cls._naive = __init__, patched_forward, _naive

    def restore():
        cls.__init__, cls.forward, cls._naive = init, forward, naive
    return restore


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit(__doc__)
    patch(parse(argv[0]))
    sys.argv = ["recall_experiment.py", *argv[1:]]
    runpy.run_path(str(ROOT / "scripts" / "recall_experiment.py"), run_name="__main__")


if __name__ == "__main__":
    main()
