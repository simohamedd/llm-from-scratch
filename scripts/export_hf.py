"""Export a checkpoint to a Hugging Face-style folder (model.safetensors + config.json) and verify it.

    python scripts/train.py --preset nano --steps 400
    python scripts/export_hf.py --ckpt checkpoints/best.pt --out export/nano
    python scripts/export_hf.py --ckpt checkpoints/best.pt --out export/nano-bf16 --dtype bf16 --check
    python scripts/export_hf.py --ckpt checkpoints/best.pt --out export/nano --hf-tokenizer --check

--check reloads the folder (our loader, and `transformers` if it is installed — it is *not* a
requirement of this course) and reports logit differences, greedy-decoding agreement, validation
perplexity, file sizes and load times. See docs/advanced/safetensors-export.md.
--hf-tokenizer also writes tokenizer.json (docs/advanced/hf-tokenizer.md); --check then compares
`AutoTokenizer` with our encoder on the validation text and runs `model.generate` end to end.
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


def check_auto_tokenizer(out: Path, tok, hf_model, a, res: dict) -> None:
    """AutoTokenizer vs our encoder on the validation text, then text in -> text out with transformers only."""
    from transformers import AutoTokenizer
    t0 = time.perf_counter()
    hf_tok = AutoTokenizer.from_pretrained(out)
    res["auto_tokenizer_load_ms"] = (time.perf_counter() - t0) * 1e3
    res["auto_tokenizer_class"] = type(hf_tok).__name__
    if Path(a.data).exists():
        text = Path(a.data).read_text(encoding="utf-8")
        val = text[int(0.9 * len(text)):]
        lines = [line for line in val.split("\n") if line]
        t0 = time.perf_counter()
        ours = tok.encode(val)
        t1 = time.perf_counter()
        theirs = hf_tok(val)["input_ids"]
        t2 = time.perf_counter()
        res["val_tokens"] = len(ours)
        res["val_ids_identical"] = ours == theirs
        res["val_lines_identical"] = f"{sum(tok.encode(x) == hf_tok(x)['input_ids'] for x in lines)}/{len(lines)}"
        res["encode_ms_ours"] = (t1 - t0) * 1e3
        res["encode_ms_hf"] = (t2 - t1) * 1e3
        res["decode_identical"] = hf_tok.decode(theirs) == tok.decode(ours)
    enc = hf_tok(a.prompt, return_tensors="pt")
    with torch.no_grad():
        gen = hf_model.generate(**enc, max_new_tokens=64, do_sample=False)
    res["hf_generate_text"] = hf_tok.decode(gen[0], skip_special_tokens=True)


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
    ap.add_argument("--hf-tokenizer", action="store_true", help="also write a Hugging Face tokenizer.json")
    a = ap.parse_args()

    model = load_checkpoint(a.ckpt).eval()
    tok = BPETokenizer.load(a.tokenizer) if Path(a.tokenizer).exists() else None
    config = save_pretrained(model, a.out, dtype=DTYPES[a.dtype], tokenizer=tok, hf_tokenizer=a.hf_tokenizer and tok is not None)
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
        if tok and (out / "tokenizer.json").exists():
            check_auto_tokenizer(out, tok, hf, a, res)
    for k, v in res.items():
        print(f"{k:>22}: {v:.6g}" if isinstance(v, float) else f"{k:>22}: {v!r}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
