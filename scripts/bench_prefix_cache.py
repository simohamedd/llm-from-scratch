"""Prefix caching (llm/prefix_cache.py) versus a full prefill for every request.

    python scripts/train.py --preset nano --steps 400
    python scripts/bench_prefix_cache.py --ckpt checkpoints/best.pt --system-tokens 96

Two workloads, both built with the chat template the server uses:
  * shared system prompt: N requests = [same system prompt] + [a different short user question]
  * multi-turn chat:      one conversation; every request re-sends all earlier turns + a new one
Greedy decoding, so the cached run must produce exactly the same tokens ("same" column).
Reports prompt tokens actually prefilled, mean time-to-first-token (TTFT) and end-to-end time.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.finetune import format_chat  # noqa: E402
from llm.generate import stream  # noqa: E402
from llm.prefix_cache import PrefixCache  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402
from llm.trainer import load_checkpoint  # noqa: E402

SYSTEM = ("You are the Chorus of an old play. Speak in the manner of the Bard, in verse when you can, "
          "and keep the tale of the two houses of Verona, alike in dignity, whose ancient grudge breaks "
          "to new mutiny, where civil blood makes civil hands unclean. Answer every question as a player "
          "upon the stage would answer it, with wit and with sorrow, and never forget the star-crossed "
          "lovers whose misadventured piteous overthrows do with their death bury their parents' strife. ")
QUESTIONS = ["Who are you?", "What news?", "Where is Romeo?", "Speak of the king.", "Is it day?",
             "What say you?", "Tell me of love.", "Why weep you?", "Who comes here?", "What hour is it?",
             "Shall we fight?", "Where lies the duke?", "Is he dead?", "What is thy name?", "Wilt thou go?",
             "How fares my lord?"]


def run(model, prompts, max_tokens, pcache=None):
    kw = dict(temperature=0, top_k=None, top_p=None, repetition_penalty=1.0, prefix_cache=pcache)
    outs, ttft = [], []
    t0 = time.perf_counter()
    for p in prompts:
        t = time.perf_counter()
        gen = stream(model, torch.tensor([p]), max_tokens, **kw)
        first = next(gen, None)
        ttft.append(time.perf_counter() - t)
        outs.append(([first] if first is not None else []) + list(gen))
    return outs, sum(ttft) / len(ttft), time.perf_counter() - t0


def report(name, model, prompts, max_tokens, repeats):
    best = {}
    for _ in range(repeats):
        for mode in ("off", "on"):
            pc = PrefixCache(model, max_entries=8) if mode == "on" else None
            outs, ttft, total = run(model, prompts, max_tokens, pc)
            prefilled = pc.stats.prefilled_tokens if pc else sum(len(p) for p in prompts)
            if mode not in best or total < best[mode][2]:
                best[mode] = (outs, ttft, total, prefilled)
    (o0, t0, e0, p0), (o1, t1, e1, p1) = best["off"], best["on"]
    print(f"\n{name}: {len(prompts)} requests, prompt lengths {min(map(len, prompts))}-{max(map(len, prompts))} "
          f"tokens, {max_tokens} new tokens each")
    print(f"{'':12} {'prefilled':>10} {'TTFT ms':>9} {'total s':>8}")
    print(f"{'no cache':12} {p0:>10} {t0 * 1e3:>9.2f} {e0:>8.3f}")
    print(f"{'prefix cache':12} {p1:>10} {t1 * 1e3:>9.2f} {e1:>8.3f}")
    print(f"prefill tokens saved {1 - p1 / p0:.1%} | TTFT {t0 / t1:.2f}x faster | end-to-end {e0 / e1:.2f}x | "
          f"same text: {sum(a == b for a, b in zip(o0, o1))}/{len(o0)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--system-tokens", type=int, default=96, help="system prompt length in tokens")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--turns", type=int, default=6, help="multi-turn workload: number of user turns")
    ap.add_argument("--repeats", type=int, default=3, help="keep the fastest of N runs")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    model, tok = load_checkpoint(a.ckpt).eval(), BPETokenizer.load(a.tokenizer)
    ctx = model.cfg.max_seq_len
    system = tok.decode(tok.encode(SYSTEM * 4)[: a.system_tokens])

    shared = [tok.encode(format_chat([{"role": "user", "content": system + q}], add_generation_prompt=True))
              for q in QUESTIONS]
    report("shared system prompt", model, shared, a.max_tokens, a.repeats)

    # multi-turn: generate each answer for real (greedy), then send the whole history again
    history, turns = [{"role": "user", "content": system[: len(system) // 3] + QUESTIONS[0]}], []
    for i in range(a.turns):
        ids = tok.encode(format_chat(history, add_generation_prompt=True))
        if len(ids) + a.max_tokens >= ctx:
            break
        turns.append(ids)
        ans = tok.decode(list(stream(model, torch.tensor([ids]), a.max_tokens, temperature=0, top_k=None,
                                     top_p=None, repetition_penalty=1.0, stop_ids={tok.token_id("<|eos|>")})))
        history += [{"role": "assistant", "content": ans}, {"role": "user", "content": QUESTIONS[i + 1]}]
    report("multi-turn chat", model, turns, a.max_tokens, a.repeats)


if __name__ == "__main__":
    main()
