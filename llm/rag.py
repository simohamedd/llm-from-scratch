"""Retrieval-Augmented Generation (RAG) over local documents — with our own model's embeddings.

An LLM only knows what was in its training data and what fits in its prompt. RAG adds a search
step in front of generation (Lewis et al. 2020; every "chat with your docs" product today):

    documents ──chunk──► chunks ──embed──► index          (once, offline)
    question  ──embed──► query vector ──top-k──► best chunks ──stuff into prompt──► generate

The pieces, each a few lines you can read top to bottom:

1. **Chunking** (`chunk_text`). Split each document into pieces of at most ``chunk_tokens``
   tokens, cut on line boundaries so a sentence is not torn in half, optionally overlapping by
   ``overlap_tokens`` so a fact on a chunk border is in at least one chunk whole. Small chunks are
   precise to retrieve, big chunks carry more context; 100-500 tokens is typical.

2. **Dense embeddings** (`embed_texts`). We have no separate embedding model, so we reuse the LM
   itself: run the chunk through the Transformer, take the hidden states of one layer (by default
   the final normalised one) and **mean-pool** them over the tokens. A causal LM's vectors share a
   large common direction (every chunk looks alike: "it is English text"), so the index stores
   **centred** vectors (subtract the mean chunk vector, then L2-normalise) — the "all-but-the-top"
   trick (Mu & Viswanath 2018). Similarity is then a cosine = a dot product.
   Real systems use a model *trained* for this (contrastive pairs: E5, BGE, GTE,
   text-embedding-3, Qwen3-Embedding); an LM trained only to predict the next token is a weak
   retriever, which the measured numbers in ``docs/advanced/rag.md`` show honestly.

3. **Lexical search** (`BM25`). The classic baseline (Robertson & Zaragoza 2009, still the default
   in Elasticsearch / Lucene): score = Σ over query words of idf(word) × saturated term frequency,
   normalised by chunk length. No model at all, and hard to beat on exact names and rare words.

4. **Hybrid** (`reciprocal_rank_fusion`). Combine both rankings with RRF (Cormack et al. 2009):
   score(chunk) = Σ_rankings 1 / (60 + rank). Uses only ranks, so the two score scales never
   need calibrating. Most production stacks (Elasticsearch, Weaviate, Vespa, pgvector setups) do this.

5. **Prompt stuffing** (`build_prompt`, `rag_generate`). Put the top-k chunks before the question
   (best first), drop the weakest ones until the prompt fits the context window with room for the
   answer, and generate as usual — with the chat template for an SFT model or plain text for a
   base model.

Nothing here trains or changes the model; the index is a few tensors and word counts.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .finetune import format_chat
from .generate import stream

WORD = re.compile(r"[a-z0-9']+")


# ----------------------------------------------------------------- 1. chunking
def chunk_text(text: str, tokenizer, chunk_tokens: int = 128, overlap_tokens: int = 0) -> list[str]:
    """Split ``text`` into chunks of at most ``chunk_tokens`` tokens, cut on line boundaries.

    Whole lines are packed greedily; a single line longer than the budget is cut into token
    windows. With ``overlap_tokens > 0`` each new chunk starts with the trailing lines of the
    previous one (as many as fit in ``overlap_tokens``). Joining the chunks of a run with no
    overlap gives back the original text exactly."""
    assert chunk_tokens > 0 and 0 <= overlap_tokens < chunk_tokens
    units: list[tuple[str, int]] = []
    for line in text.splitlines(keepends=True):
        ids = tokenizer.encode(line, allow_special=False)
        if len(ids) <= chunk_tokens:
            units.append((line, len(ids)))
            continue
        for i in range(0, len(ids), chunk_tokens):        # an over-long line: token windows
            piece = ids[i:i + chunk_tokens]
            units.append((tokenizer.decode(piece), len(piece)))
    chunks: list[str] = []
    cur: list[tuple[str, int]] = []
    n_new = 0                                              # units in `cur` not carried over
    for unit in units:
        if cur and sum(n for _, n in cur) + unit[1] > chunk_tokens:
            if n_new:
                chunks.append("".join(t for t, _ in cur))
            carry, size = [], 0                            # trailing lines for the overlap
            for t, n in reversed(cur):
                if size + n > overlap_tokens or len(carry) + 1 >= len(cur):
                    break
                carry.insert(0, (t, n))
                size += n
            while carry and size + unit[1] > chunk_tokens:   # overlap must leave room for new text
                size -= carry.pop(0)[1]
            cur, n_new = carry, 0
        cur.append(unit)
        n_new += 1
    if cur and n_new:
        chunks.append("".join(t for t, _ in cur))
    return chunks


def load_documents(paths: list[str | Path], suffixes=(".txt", ".md")) -> dict[str, str]:
    """Read text files (or every ``*.txt`` / ``*.md`` under a folder) into ``{path: text}``."""
    docs: dict[str, str] = {}
    for p in map(Path, paths):
        files = sorted(f for f in p.rglob("*") if f.suffix in suffixes) if p.is_dir() else [p]
        for f in files:
            docs[str(f)] = f.read_text(encoding="utf-8", errors="replace")
    return docs


# ----------------------------------------------------------------- 2. dense embeddings
@torch.no_grad()
def hidden_states(model, idx: torch.Tensor, layer: int | None = None) -> torch.Tensor:
    """Hidden states ``(B, T, d_model)`` after block ``layer`` (1-based; 0 = token embeddings).

    ``None`` = after the last block *and* the final RMSNorm — what the LM head reads."""
    n = model.cfg.n_layers
    layer = n + 1 if layer is None else layer
    assert 0 <= layer <= n + 1, f"layer must be in 0..{n} (or None)"
    T = idx.shape[1]
    cos, sin = model.rope_cos[:T], model.rope_sin[:T]
    x = model.tok_emb(idx)
    for block in model.blocks[:min(layer, n)]:
        x = block(x, cos, sin)
    return model.norm(x) if layer == n + 1 else x


@torch.no_grad()
def embed_texts(model, tokenizer, texts: list[str], layer: int | None = None,
                batch_size: int = 32) -> torch.Tensor:
    """One vector per text: mean of its token hidden states, shape ``(len(texts), d_model)``.

    Texts longer than the context are cut to their first ``context_length`` tokens. Batches are
    right-padded; with causal attention a pad token at the end cannot change the real tokens
    before it, and pads are left out of the mean, so the result does not depend on batching."""
    model.eval()
    device = next(model.parameters()).device
    ctx = model.cfg.context_length
    pad = tokenizer.special_tokens.get("<|pad|>", 0)
    rows = [(tokenizer.encode(t, allow_special=False) or [pad])[:ctx] for t in texts]
    out = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        L = max(len(r) for r in batch)
        idx = torch.full((len(batch), L), pad, dtype=torch.long, device=device)
        mask = torch.zeros(len(batch), L, 1, device=device)
        for j, r in enumerate(batch):
            idx[j, :len(r)] = torch.tensor(r, device=device)
            mask[j, :len(r)] = 1.0
        h = hidden_states(model, idx, layer).float()
        out.append((h * mask).sum(1) / mask.sum(1))
    return torch.cat(out) if out else torch.zeros(0, model.cfg.d_model)


# ----------------------------------------------------------------- 3. lexical search (BM25)
def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


class BM25:
    """Okapi BM25 over a list of texts.

        score(q, d) = Σ_{w in q} idf(w) · tf(w,d)·(k1+1) / (tf(w,d) + k1·(1 − b + b·|d|/avgdl))
        idf(w)      = ln(1 + (N − df(w) + 0.5) / (df(w) + 0.5))

    ``k1`` caps how much repeating a word helps, ``b`` how much long chunks are penalised."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(words(t)) for t in texts]
        self.len = [sum(c.values()) for c in self.tf]
        self.avgdl = sum(self.len) / max(len(self.len), 1) or 1.0
        df = Counter(w for c in self.tf for w in c)
        n = len(texts)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> torch.Tensor:
        q = words(query)
        out = torch.zeros(len(self.tf))
        for i, (tf, n) in enumerate(zip(self.tf, self.len)):
            norm = self.k1 * (1 - self.b + self.b * n / self.avgdl)
            out[i] = sum(self.idf.get(w, 0.0) * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in q if w in tf)
        return out


# ----------------------------------------------------------------- 4. hybrid ranking
def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """RRF: each ranking (best first) gives item i a score 1 / (k + rank), rank starting at 1."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, start=1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (k + rank)
    return fused


# ----------------------------------------------------------------- the index
@dataclass
class Hit:
    score: float
    text: str
    source: str
    chunk_id: int


class RAGIndex:
    """Chunks + their embeddings + BM25 statistics, searchable three ways.

        index = RAGIndex(model, tok, chunk_tokens=96)
        index.add(open("notes.md").read(), source="notes.md")
        hits = index.search("who is the prince?", k=3, method="hybrid")

    ``model=None`` gives a BM25-only index. ``layer`` picks the hidden layer to embed with
    (None = final normalised layer); ``center`` subtracts the mean chunk vector before cosine."""

    METHODS = ("dense", "bm25", "hybrid")

    def __init__(self, model=None, tokenizer=None, chunk_tokens: int = 128, overlap_tokens: int = 0,
                 layer: int | None = None, center: bool = True):
        assert tokenizer is not None, "a tokenizer is needed to chunk and embed"
        self.model, self.tok = model, tokenizer
        self.chunk_tokens, self.overlap_tokens = chunk_tokens, overlap_tokens
        self.layer, self.center = layer, center
        self.chunks: list[str] = []
        self.sources: list[str] = []
        self._dirty = True

    def add(self, text: str, source: str = "doc", chunk: bool = True) -> "RAGIndex":
        """Add one document (chunked) or, with ``chunk=False``, one ready-made chunk."""
        pieces = chunk_text(text, self.tok, self.chunk_tokens, self.overlap_tokens) if chunk else [text]
        pieces = [p for p in pieces if p.strip()]           # a whitespace-only chunk can't answer anything
        self.chunks += pieces
        self.sources += [source] * len(pieces)
        self._dirty = True
        return self

    def add_documents(self, docs: dict[str, str]) -> "RAGIndex":
        for source, text in docs.items():
            self.add(text, source)
        return self

    def build(self) -> "RAGIndex":
        """(Re)compute the BM25 statistics and the normalised chunk embeddings."""
        self.bm25 = BM25(self.chunks)
        self.vectors, self.mean = None, None
        if self.model is not None and self.chunks:
            v = embed_texts(self.model, self.tok, self.chunks, self.layer)
            self.mean = v.mean(0, keepdim=True) if self.center else torch.zeros(1, v.shape[1])
            self.vectors = F.normalize(v - self.mean, dim=-1)
        self._dirty = False
        return self

    def dense_scores(self, query: str) -> torch.Tensor:
        assert self.model is not None, "dense search needs a model"
        q = embed_texts(self.model, self.tok, [query], self.layer)
        return self.vectors @ F.normalize(q - self.mean, dim=-1)[0]   # cosine similarity

    def ranking(self, query: str, method: str = "hybrid", exclude: set[int] | None = None) -> list[tuple[int, float]]:
        """All chunk ids with scores, best first."""
        assert method in self.METHODS, f"method must be one of {self.METHODS}"
        if self._dirty:
            self.build()
        exclude = exclude or set()

        def ranked(scores: torch.Tensor) -> list[tuple[int, float]]:
            order = torch.argsort(scores, descending=True, stable=True).tolist()
            return [(i, float(scores[i])) for i in order if i not in exclude]

        if method == "bm25" or (method == "hybrid" and self.model is None):
            return ranked(self.bm25.scores(query))
        if method == "dense":
            return ranked(self.dense_scores(query))
        dense = [i for i, _ in ranked(self.dense_scores(query))]
        lexical = [i for i, _ in ranked(self.bm25.scores(query))]
        fused = reciprocal_rank_fusion([dense, lexical])
        return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))

    def search(self, query: str, k: int = 4, method: str = "hybrid") -> list[Hit]:
        return [Hit(s, self.chunks[i], self.sources[i], i) for i, s in self.ranking(query, method)[:k]]


# ----------------------------------------------------------------- 5. prompt stuffing + generation
def build_prompt(question: str, hits: list[Hit], tokenizer=None, max_tokens: int | None = None,
                 chat: bool = False) -> str:
    """Context chunks (best first) + the question, in one prompt.

    With ``tokenizer`` and ``max_tokens`` the weakest chunks are dropped until the prompt fits.
    ``chat=True`` wraps it in the chat template for an SFT model; otherwise it is plain text
    ending in "Answer:" for a base model to continue."""
    hits = list(hits)
    while True:
        context = "\n\n".join(f"[{i + 1}] {h.text.strip()}" for i, h in enumerate(hits))
        body = (f"Use the context to answer the question.\n\nContext:\n{context}\n\n"
                f"Question: {question}")
        prompt = (format_chat([{"role": "user", "content": body}], add_generation_prompt=True)
                  if chat else body + "\nAnswer:")
        if not hits or tokenizer is None or max_tokens is None or len(tokenizer.encode(prompt)) <= max_tokens:
            return prompt
        hits.pop()                                        # drop the weakest chunk and retry


def rag_generate(model, tokenizer, index: RAGIndex, question: str, k: int = 3, method: str = "hybrid",
                 chat: bool = False, max_new_tokens: int = 64, **gen_kw) -> tuple[str, list[Hit]]:
    """Retrieve, stuff, generate. Returns ``(answer, hits used)``."""
    hits = index.search(question, k, method)
    budget = model.cfg.max_seq_len - max_new_tokens
    prompt = build_prompt(question, hits, tokenizer, budget, chat)
    ids = tokenizer.encode(prompt)[-budget:]
    device = next(model.parameters()).device
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = stream(model, x, max_new_tokens=max_new_tokens, stop_ids={tokenizer.token_id("<|eos|>")}, **gen_kw)
    return tokenizer.decode(list(out)), hits
