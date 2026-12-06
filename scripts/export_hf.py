"""Export a checkpoint to a Hugging Face-style folder (model.safetensors + config.json) and verify it.

    python scripts/train.py --preset nano --steps 400
    python scripts/export_hf.py --ckpt checkpoints/best.pt --out export/nano
    python scripts/export_hf.py --ckpt checkpoints/best.pt --out export/nano-bf16 --dtype bf16 --check

--check reloads the folder (our loader, and `transformers` if it is installed — it is *not* a
requirement of this course) and reports logit differences, greedy-decoding agreement, validation
perplexity, file sizes and load times. See docs/advanced/safetensors-export.md.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.data import TokenDataset  # noqa: E402
from llm.evaluate import perplexity  # noqa: E402
from llm.export import load_pretrained, save_pretrained  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402
from llm.trainer import load_checkpoint  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


@torch.no_grad()
def greedy(forward, ids: list[int], n: int) -> list[int]:
    """Plain greedy decoding without a cache (works for both our model and transformers')."""
    seq = torch.tensor([ids])
    for _ in range(n):
        seq = torch.cat([seq, forward(seq)[:, -1:].argmax(-1)], dim=1)
    return seq[0, len(ids):].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--out", default="export/model")
    ap.add_argument("--dtype", default="fp32", choices=list(DTYPES))
    ap.add_argument("--check", action="store_true", help="reload and compare (ours + transformers if installed)")
    ap.add_argument("--data", default="data/corpus.txt", help="for --check: validation perplexity")
    ap.add_argument("--prompt", default="ROMEO:")
    ap.add_argument("--json", help="write the --check results to this file")
    a = ap.parse_args()

    model = load_checkpoint(a.ckpt).eval()
    tok = BPETokenizer.load(a.tokenizer) if Path(a.tokenizer).exists() else None
    config = save_pretrained(model, a.out, dtype=DTYPES[a.dtype], tokenizer=tok)
    out = Path(a.out)
    st_mb = (out / "model.safetensors").stat().st_size / 1e6
    print(f"wrote {out}/model.safetensors ({st_mb:.2f} MB, {a.dtype}) + config.json "
          f"[{config['architectures'][0]}]  (checkpoint .pt: {Path(a.ckpt).stat().st_size / 1e6:.2f} MB)")
    if not a.check:
        return

    res = {"dtype": a.dtype, "safetensors_mb": st_mb, "pt_mb": Path(a.ckpt).stat().st_size / 1e6}
    t0 = time.perf_counter()
    torch.load(a.ckpt, map_location="cpu")
    res["torch_load_ms"] = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    ours = load_pretrained(out).float().eval()
    res["load_pretrained_ms"] = (time.perf_counter() - t0) * 1e3
    ids = tok.encode(a.prompt) if tok else [0]
    x = torch.randint(0, model.cfg.vocab_size, (4, model.cfg.context_length), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ref = model(x, all_logits=True)[0]
        res["reload_max_abs_diff"] = (ref - ours(x, all_logits=True)[0]).abs().max().item()
    ref_tokens = greedy(lambda s: model(s, all_logits=True)[0], ids, 64)
    res["reload_greedy_agree"] = sum(p == q for p, q in zip(ref_tokens, greedy(lambda s: ours(s, all_logits=True)[0], ids, 64)))
    if tok and Path(a.data).exists():
        ds = TokenDataset.from_text_file(a.data, tok, model.cfg.context_length)
        res["val_ppl_original"] = perplexity(model, ds.splits["val"])["ppl"]
        res["val_ppl_reloaded"] = perplexity(ours, ds.splits["val"])["ppl"]
    try:
        from transformers import AutoModelForCausalLM
    except ImportError:
        print("transformers not installed: skipped the Hugging Face check")
    else:
        t0 = time.perf_counter()
        hf = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
        res["hf_load_ms"] = (time.perf_counter() - t0) * 1e3
        res["hf_class"] = type(hf).__name__
        with torch.no_grad():
            res["hf_max_abs_diff"] = (ref - hf(x).logits).abs().max().item()
        hf_tokens = greedy(lambda s: hf(s).logits, ids, 64)
        res["hf_greedy_agree"] = sum(p == q for p, q in zip(ref_tokens, hf_tokens))
        if tok:
            res["hf_sample"] = tok.decode(hf_tokens)
    for k, v in res.items():
        print(f"{k:>22}: {v:.6g}" if isinstance(v, float) else f"{k:>22}: {v!r}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
