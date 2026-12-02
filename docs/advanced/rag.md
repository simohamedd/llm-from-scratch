# Advanced — Retrieval-Augmented Generation (RAG) over local documents

**Code:** `llm/rag.py` · **Scripts:** `scripts/rag.py`, `scripts/rag_experiment.py` · **Tests:** `tests/test_27_rag.py`
· **Chapter:** [7 — Apps](../07-apps.md)

A language model only knows two things: what was in its training data and what is in its prompt.
Your notes, your company wiki or yesterday's meeting are in neither. **RAG** (Lewis et al. 2020)
fixes that with a search step in front of generation: find the few passages that matter and paste
them into the prompt. Every "chat with your docs" product, ChatGPT / Claude file search,
Perplexity and most enterprise assistants are built on this loop.

```
offline:   documents ──chunk──► chunks ──embed──► vectors  +  word counts (BM25)
query:     question ──embed──► top-k chunks (dense / BM25 / hybrid) ──► prompt = context + question ──► generate
```

## How it works

### 1. Chunking — `chunk_text(text, tok, chunk_tokens, overlap_tokens)`
Documents are too long to embed or to paste whole, so they are cut into chunks of at most
`chunk_tokens` tokens. We cut on **line boundaries** (whole lines are packed greedily, a single
over-long line is cut into token windows) so a sentence is rarely torn in half. With
`overlap_tokens > 0` each chunk starts with the last lines of the previous one, so a fact sitting on
a border is whole in at least one chunk. Without overlap, `"".join(chunks) == text` exactly (tested).

Small chunks are precise to retrieve but carry little context; big ones the opposite. 100-500
tokens with 10-20 % overlap is a common default.

### 2. Dense embeddings from our own LM — `embed_texts`, `hidden_states`
We have no separate embedding model, so we reuse the Transformer from chapter 2: run the chunk
through it, take the hidden states of one layer (default: after the final RMSNorm — exactly what
the LM head reads) and **mean-pool** over the tokens:

```
e(chunk) = mean_t h_t          (pads excluded; right padding can't change earlier tokens under causal attention)
```

A causal LM's vectors all share one big common direction ("this is English text"), which makes
every pair of chunks look similar. The index therefore stores **centred** vectors — subtract the
mean chunk vector, then L2-normalise ("all-but-the-top", Mu & Viswanath 2018) — and scores with a
cosine (= a dot product of unit vectors). `layer=` picks another block's output.

### 3. Lexical search — `BM25`
The classic baseline, still the default in Lucene / Elasticsearch / OpenSearch:

```
score(q, d) = Σ_{w ∈ q} idf(w) · tf(w,d)·(k1+1) / (tf(w,d) + k1·(1 − b + b·|d|/avgdl))
idf(w)      = ln(1 + (N − df(w) + 0.5) / (df(w) + 0.5))           k1 = 1.5, b = 0.75
```

Rare words (names!) weigh a lot, repeating a word saturates (`k1`), long chunks are penalised (`b`).
No model, no training, ~25 lines.

### 4. Hybrid — `reciprocal_rank_fusion`
Combine the two rankings with RRF (Cormack et al. 2009): `score(i) = Σ_rankings 1 / (60 + rank_i)`.
Only ranks are used, so cosine similarities and BM25 scores never need calibrating against each
other. Elasticsearch, OpenSearch, Weaviate, Vespa and most pgvector setups ship this.

### 5. Prompt stuffing — `build_prompt`, `rag_generate`
The top-k chunks go before the question, best first and numbered `[1] [2] …` (so an answer can
cite them). If the prompt does not fit `context − max_new_tokens`, the **weakest** chunk is dropped
and we retry. `chat=True` wraps everything in the chat template for an SFT checkpoint; otherwise
the prompt ends in `Answer:` for a base model to continue.

## How to run

```bash
python scripts/rag.py --docs docs/ README.md --question "What is LoRA?"              # hybrid search + answer
python scripts/rag.py --docs docs/ --ckpt checkpoints/sft.pt --chat                 # interactive, SFT model
python scripts/rag.py --docs docs/advanced --no-model --question "how does speculative decoding verify draft tokens"
python scripts/rag_experiment.py --ckpt checkpoints/best.pt                         # the measurements below
```

```python
from llm.rag import RAGIndex, load_documents, rag_generate
index = RAGIndex(model, tok, chunk_tokens=96, overlap_tokens=16).add_documents(load_documents(["docs/"]))
for h in index.search("what does the router do?", k=3, method="hybrid"):    # "dense" | "bm25" | "hybrid"
    print(round(h.score, 3), h.source, h.text[:80])
answer, hits = rag_generate(model, tok, index, "what does the router do?", k=3, chat=True)
```

The BM25-only command above, run over the 20 docs in `docs/advanced/` (1,414 chunks), returns
`draft-model-speculative-decoding.md` and `mtp-speculative-decoding.md` as its top hits, without
any model. With the Shakespeare nano checkpoints the *generated* answers are Shakespeare-flavoured
nonsense: a 0.8M-parameter model trained on plays can't read a question. The retrieval and the
prompt it builds are the part to study; plug in a bigger SFT checkpoint to get answers.

## Measured results

Nano model (0.80M params, Tiny Shakespeare, BPE vocab 512) after 400 steps (val 2.861) and 1200
steps (val 2.728), CPU. Everything is evaluated on the held-out last 10 % of the text.

**Retrieval — inverse cloze task** (Lee et al. 2019, the ORQA pre-training task). The validation
text is cut into 716 chunks of ≤ 96 tokens; from 299 of them one line (≥ 4 words, not a speaker
tag) is **removed** and used as the query. The correct answer is the chunk it was taken from —
which no longer contains it, so the query must be matched by topic, names and style, not by copy.

| retriever | R@1 % | R@5 % | MRR |
|---|---|---|---|
| random | 0.1 | 0.7 | 0.010 |
| **BM25** | **6.4** | **14.0** | **0.107** |
| dense nano400, block 1, centred | 0.3 | 2.3 | 0.021 |
| dense nano400, block 2, centred | 0.7 | 3.7 | 0.029 |
| dense nano400, block 3, centred | 1.3 | 4.7 | 0.034 |
| dense nano400, block 4, raw / centred | 1.3 / 1.0 | 3.7 / 4.3 | 0.032 / 0.033 |
| dense nano400, final + norm, raw / centred | 2.0 / 1.7 | 4.7 / 4.7 | 0.039 / 0.039 |
| hybrid RRF (BM25 + dense nano400 final) | 3.3 | 10.7 | 0.075 |
| dense nano1200, final + norm, raw / centred | 2.0 / 2.0 | 4.0 / 4.3 | 0.037 / 0.038 |
| hybrid RRF (BM25 + dense nano1200 final) | 2.7 | 8.4 | 0.064 |

**Retrieval-augmented LM loss** (In-Context RALM, Ram et al. 2023). At 300 held-out positions,
query 13,897 training-split chunks (≤ 48 tokens) with the previous 32 tokens, put the top-1 chunk
in front, and measure the loss on the next 48 tokens.

| context before the 32-token prefix | nano400 loss | nano1200 loss |
|---|---|---|
| none | 2.8194 | 2.6690 |
| random training chunk | 2.8193 | 2.6716 |
| BM25 top-1 | 2.8189 | 2.6696 |
| dense top-1 | 2.8199 | 2.6751 |
| hybrid top-1 | 2.8205 | 2.6730 |
| true preceding 48 tokens (upper bound) | 2.8162 | 2.6637 |

What this says, honestly:

- **A next-token LM is a poor embedding model.** Mean-pooled hidden states beat random by 4×
  (MRR 0.039 vs 0.010) but lose to BM25 by almost 3×. Later layers are better than early ones;
  centring changes little here; 3× more pre-training did *not* make the embeddings better. This is
  why real systems train a separate embedding model with a contrastive loss on (query, passage)
  pairs instead of pooling a generative model.
- **Hybrid only helps when both retrievers are decent.** Fusing a strong BM25 with a weak dense
  ranking with equal RRF weights *halves* BM25's R@1 (6.4 → 3.3 %).
- **RAG needs a model that can use its context.** Every retrieved context moves the loss by
  ≤ 0.006, inside noise — and even the *true* preceding text only helps by 0.003-0.005, because a
  model this small barely looks beyond the last few dozen tokens. RAG pays off with models that
  do in-context copying well (RETRO, Atlas and RALM report large gains from ~100M parameters up).
- Cost: chunking + indexing 13.9k chunks (538k tokens) with the nano model takes ~11 s on a 2-core CPU;
  BM25 needs no model and scores 716 chunks for 299 queries in 0.9 s.

## Exercises

1. Make the dense retriever good: fine-tune the model for a few hundred steps with an in-batch
   **contrastive (InfoNCE) loss** on (removed line, rest of chunk) pairs — the ICT task itself is
   free training data. How close to BM25 do you get?
2. Try last-token pooling (what E5-Mistral / Qwen3-Embedding do with a decoder LM, often with an
   `<|eos|>` appended) instead of the mean.
3. Weighted RRF: give BM25 weight `w` and dense `1 − w`. Sweep `w` on the ICT task.
4. Add a **re-ranker**: score the top-20 BM25 hits by the LM's log-likelihood of the query given
   the chunk (`llm/evaluate.py:option_logprobs` already does this kind of scoring) and re-sort.
5. Sweep `chunk_tokens` (48 / 96 / 192) and `overlap_tokens` for the retrieval table.
6. Turn RAG into a tool for the agent loop (next roadmap item): the model decides *when* to search.

## Who uses it

Practically every LLM product that answers about private or fresh data: ChatGPT / Claude
projects and file search, Perplexity, Microsoft Copilot, Google NotebookLM, Cursor's codebase
index. Libraries: LlamaIndex, LangChain, Haystack. Vector stores: FAISS, pgvector, Qdrant, Chroma,
Weaviate, Milvus. Hybrid BM25 + dense with RRF is built into Elasticsearch, OpenSearch, Vespa and
Weaviate. Dedicated embedding models: OpenAI text-embedding-3, Cohere Embed, Voyage, BGE, E5, GTE,
Nomic, Qwen3-Embedding.

References: Lewis et al. 2020 (RAG); Robertson & Zaragoza 2009 (BM25); Cormack et al. 2009 (RRF);
Lee et al. 2019 (ORQA / inverse cloze task); Karpukhin et al. 2020 (DPR); Ram et al. 2023 (In-Context
RALM); Borgeaud et al. 2022 (RETRO); Mu & Viswanath 2018 (all-but-the-top).
