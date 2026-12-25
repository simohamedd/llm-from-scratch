"""Evaluation — how good is a checkpoint, measured three ways.

A training run prints "val loss 2.88", but that number comes from a few random windows and moves
between runs. To compare checkpoints honestly you want fixed, repeatable measurements:

1. **Perplexity on held-out text** (`perplexity`). Slide a window over the *whole* validation
   stream so every token is scored exactly once. With ``stride < context`` the windows overlap and
   only the last ``stride`` targets of each window are scored, so every scored token sees at least
   ``context - stride`` tokens of history (the Hugging Face "strided perplexity" recipe). We also
   report **bits per byte**: total NLL in bits divided by the UTF-8 bytes of the scored text. Unlike
   loss or perplexity per token it does not depend on the tokenizer, so models with different
   vocabularies can be compared (used by GPT-2 / The Pile / Llama papers for this reason).

2. **Exact match after greedy generation** (`exact_match`). Give a prompt, decode greedily,
   pull the answer out of the completion, normalise it (lowercase, no punctuation) and compare to
   the reference. Our built-in task is LAMBADA-style **last word**: predict the next word of a
   held-out passage (`last_word_tasks`). It also works for chat prompts (``chat=True``) such as the
   addition task of `llm/grpo.py`.

3. **Multiple choice by log-likelihood** (`multiple_choice`). No generation: score each option as
   ``sum log p(option tokens | context)`` and pick the best — how lm-evaluation-harness runs
   HellaSwag, ARC or MMLU on base models. ``acc`` uses the raw sum (biased towards short options),
   ``acc_norm`` divides by the option's length in bytes. The built-in task is a 4-way **cloze**:
   the true next word against three words sampled from the same text (`cloze_tasks`).

Nothing here trains or changes the model; it only reads it.
"""
from __future__ import annotations

import math
import random
import re
import string
from typing import Callable

import torch
import torch.nn.functional as F

from .batching import batch_generate_ids

WORD = re.compile(r"[A-Za-z]+")


# ----------------------------------------------------------------- 1. perplexity
def strided_windows(n_tokens: int, context: int, stride: int) -> list[tuple[int, int, int]]:
    """Windows ``(begin, end, n_scored)`` over a stream of ``n_tokens`` ids.

    Window inputs are ``ids[begin:end]``, targets ``ids[begin+1:end+1]``; only the last
    ``n_scored`` targets count. Together they score targets 1..n_tokens-1 exactly once."""
    assert 0 < stride <= context, "need 0 < stride <= context"
    out, prev_end = [], 0
    for begin in range(0, n_tokens - 1, stride):
        end = min(begin + context, n_tokens - 1)
        out.append((begin, end, end - prev_end))
        prev_end = end
        if end == n_tokens - 1:
            break
    return out


def token_bytes(tokenizer, ids) -> int:
    """UTF-8 bytes the ids decode to (special tokens count as their text)."""
    inv = {v: k.encode() for k, v in tokenizer.special_tokens.items()}
    return sum(len(inv[i]) if i in inv else len(tokenizer.vocab[i]) for i in ids)


@torch.no_grad()
def perplexity(model, ids: torch.Tensor, context_length: int | None = None, stride: int | None = None,
               batch_size: int = 8, tokenizer=None) -> dict[str, float]:
    """Deterministic loss / perplexity of ``model`` on a 1-D stream of token ids.

    ``stride`` defaults to the context (no overlap, fastest). Pass ``tokenizer`` to also get
    bits per byte. Returns tokens, loss (nats / token), ppl, bits_per_token (and bits_per_byte)."""
    model.eval()
    device = next(model.parameters()).device
    T = context_length or model.cfg.context_length
    ids = ids.long().cpu()
    windows = strided_windows(len(ids), T, stride or T)
    total_nll, total_tok = 0.0, 0
    for i in range(0, len(windows), batch_size):
        chunk = windows[i:i + batch_size]
        x = torch.zeros(len(chunk), T, dtype=torch.long)          # right padding: causal attention means
        y = torch.full((len(chunk), T), -100, dtype=torch.long)    # pads never influence real positions
        for r, (b, e, n) in enumerate(chunk):
            x[r, :e - b] = ids[b:e]
            y[r, e - b - n:e - b] = ids[e - n + 1:e + 1]           # score only the new targets
        logits, _ = model(x.to(device), all_logits=True)
        y = y.to(device)
        total_nll += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1),
                                     ignore_index=-100, reduction="sum").item()
        total_tok += int((y != -100).sum())
    loss = total_nll / max(total_tok, 1)
    out = {"tokens": total_tok, "loss": loss, "ppl": math.exp(loss), "bits_per_token": loss / math.log(2)}
    if tokenizer is not None:
        out["bits_per_byte"] = total_nll / math.log(2) / token_bytes(tokenizer, ids[1:].tolist())
    return out


# ----------------------------------------------------------------- 2. exact match
def normalize_answer(s: str) -> str:
    """SQuAD-style: lowercase, drop punctuation, collapse whitespace."""
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(s.split())


def first_word(completion: str) -> str:
    m = WORD.search(completion)
    return m[0] if m else ""


def first_line(completion: str) -> str:
    return completion.strip().split("\n")[0]


@torch.no_grad()
def exact_match(model, tokenizer, prompts: list[str], answers: list[str], extract: Callable[[str], str] = first_line,
                normalize: Callable[[str], str] = normalize_answer, max_new_tokens: int = 8, chat: bool = False,
                batch_size: int = 64) -> dict:
    """Greedy-decode every prompt, ``extract`` the answer, compare ``normalize``-d strings.

    ``chat=True`` wraps each prompt as a user turn + ``<|assistant|>`` (fine-tuned models).
    Returns accuracy, n and the extracted predictions."""
    assert len(prompts) == len(answers)
    if chat:
        from .grpo import encode_prompt
        encode = lambda p: encode_prompt(tokenizer, p)  # noqa: E731
    else:
        encode = lambda p: tokenizer.encode(p, allow_special=False) or [tokenizer.token_id("<|bos|>")]  # noqa: E731
    eos, pad = tokenizer.token_id("<|eos|>"), tokenizer.token_id("<|pad|>")
    preds = []
    for i in range(0, len(prompts), batch_size):
        outs = batch_generate_ids(model, [encode(p) for p in prompts[i:i + batch_size]], max_new_tokens=max_new_tokens,
                                  temperature=0.0, repetition_penalty=1.0, stop_ids={eos}, pad_id=pad)
        preds += [extract(tokenizer.decode(o)) for o in outs]
    hits = [normalize(p) == normalize(a) for p, a in zip(preds, answers)]
    return {"accuracy": sum(hits) / max(len(hits), 1), "n": len(hits), "predictions": preds}


def last_word_tasks(text: str, n: int, context_chars: int = 200, min_len: int = 3,
                    seed: int = 0) -> list[tuple[str, str]]:
    """LAMBADA-style items ``(passage, next word)`` cut from ``text``.

    The passage is the ``context_chars`` characters before the word, ending right before the
    space (so the model must produce " word"). Words of at least ``min_len`` letters that follow
    a space and stand alone (next char is not a letter) are candidates."""
    cands = [m for m in re.finditer(r"(?<= )[A-Za-z]+\b", text)
             if m.start() > context_chars and len(m[0]) >= min_len and not text[m.end():m.end() + 1].isalnum()]
    rng = random.Random(seed)
    picks = sorted(rng.sample(range(len(cands)), min(n, len(cands))))
    return [(text[cands[i].start() - 1 - context_chars:cands[i].start() - 1], cands[i][0]) for i in picks]


# ----------------------------------------------------------------- 3. multiple choice
@torch.no_grad()
def option_logprobs(model, tokenizer, context: str, options: list[str]) -> torch.Tensor:
    """``sum log p(option | context)`` for each option, in one padded forward pass."""
    model.eval()
    device = next(model.parameters()).device
    T = model.cfg.context_length
    ctx = tokenizer.encode(context, allow_special=False) or [tokenizer.token_id("<|bos|>")]
    rows, spans = [], []
    for opt in options:
        o = tokenizer.encode(opt, allow_special=False)
        seq = (ctx + o)[-(T + 1):]                        # keep the option, trim history on the left
        rows.append(seq)
        spans.append(len(o))
    L = max(len(r) for r in rows) - 1
    x = torch.zeros(len(rows), L, dtype=torch.long)
    y = torch.full((len(rows), L), -100, dtype=torch.long)
    for r, (seq, k) in enumerate(zip(rows, spans)):
        x[r, :len(seq) - 1] = torch.tensor(seq[:-1])
        y[r, len(seq) - 1 - k:len(seq) - 1] = torch.tensor(seq[-k:])
    logits, _ = model(x.to(device), all_logits=True)
    logp = logits.float().log_softmax(-1)
    y = y.to(device)
    tok = logp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (tok * (y != -100)).sum(-1).cpu()


def multiple_choice(model, tokenizer, items: list[tuple[str, list[str], int]]) -> dict[str, float]:
    """Accuracy over ``(context, options, gold index)`` items.

    ``acc``: argmax of the summed log-prob. ``acc_norm``: argmax of log-prob per byte of the option
    (removes the bias towards short options)."""
    hit = hit_norm = 0
    for context, options, gold in items:
        lp = option_logprobs(model, tokenizer, context, options)
        nbytes = torch.tensor([max(len(o.encode()), 1) for o in options], dtype=torch.float)
        hit += int(lp.argmax()) == gold
        hit_norm += int((lp / nbytes).argmax()) == gold
    n = max(len(items), 1)
    return {"acc": hit / n, "acc_norm": hit_norm / n, "n": len(items)}


def cloze_tasks(text: str, n: int, n_options: int = 4, context_chars: int = 200, min_len: int = 3,
                seed: int = 0) -> list[tuple[str, list[str], int]]:
    """4-way cloze items: the true next word (as " word") against words drawn from the same text.

    Distractors are sampled by frequency among words with at least ``min_len`` letters, so they
    are plausible tokens of the corpus; chance level is ``1 / n_options``."""
    pool = [w for w in WORD.findall(text) if len(w) >= min_len]     # one entry per occurrence = by frequency
    assert len({w.lower() for w in pool}) >= n_options, "text has too few distinct words"
    rng = random.Random(seed + 1)
    items = []
    for context, word in last_word_tasks(text, n, context_chars, min_len, seed):
        options = [word]
        while len(options) < n_options:
            w = rng.choice(pool)
            if w.lower() not in {o.lower() for o in options}:
                options.append(w)
        rng.shuffle(options)
        items.append((context, [" " + o for o in options], options.index(word)))
    return items
