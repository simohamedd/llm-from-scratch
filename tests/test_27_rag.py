import math

import torch

from helpers import tiny_model, tiny_tok

DOC = "".join(f"Line {i}: the {w} sat by the river and spoke of {w}s.\n"
              for i, w in enumerate(["cat", "dog", "king", "queen", "fox", "owl", "horse", "bird"] * 3))


def test_chunks_respect_budget_and_rebuild_text():
    from llm.rag import chunk_text
    tok = tiny_tok()
    for size in (8, 30, 64, 5000):
        chunks = chunk_text(DOC, tok, chunk_tokens=size)
        assert "".join(chunks) == DOC                    # no overlap: lossless
        assert all(len(tok.encode(c)) <= size for c in chunks)
    assert len(chunk_text(DOC, tok, 5000)) == 1
    # whole lines are kept together when they fit
    assert all(c.endswith("\n") for c in chunk_text(DOC, tok, 64))


def test_overlap_repeats_trailing_lines():
    from llm.rag import chunk_text
    tok = tiny_tok()
    plain = chunk_text(DOC, tok, 128)
    over = chunk_text(DOC, tok, 128, overlap_tokens=50)
    assert len(over) > len(plain)
    assert all(len(tok.encode(c)) <= 128 for c in over)
    for a, b in zip(over, over[1:]):                     # each chunk starts with the end of the previous
        assert a.splitlines()[-1] == b.splitlines()[0]
    lines = set(DOC.splitlines())
    assert set(l for c in over for l in c.splitlines()) == lines   # nothing lost


def test_overlong_line_is_split():
    from llm.rag import chunk_text
    tok = tiny_tok()
    long = "fox " * 200
    chunks = chunk_text(long, tok, 16)
    assert len(chunks) > 1 and all(len(tok.encode(c)) <= 16 for c in chunks)
    assert "".join(chunks) == long


def test_hidden_states_match_model_forward():
    from llm.rag import hidden_states
    tok = tiny_tok()
    model = tiny_model(tok.vocab_size).eval()
    idx = torch.tensor([tok.encode("The quick brown fox jumps")])
    h = hidden_states(model, idx)                        # final normed states -> same logits as forward
    logits, _ = model(idx, all_logits=True)
    assert torch.allclose(model.logits(h), logits, atol=1e-5)
    assert torch.equal(hidden_states(model, idx, 0), model.tok_emb(idx))
    assert hidden_states(model, idx, 1).shape == h.shape


def test_embeddings_are_batch_invariant_mean_pools():
    from llm.rag import embed_texts, hidden_states
    tok = tiny_tok()
    model = tiny_model(tok.vocab_size)
    texts = ["the fox", "a lazy dog jumps over the quick brown fox", "Ça va?"]
    alone = torch.cat([embed_texts(model, tok, [t]) for t in texts])
    batched = embed_texts(model, tok, texts, batch_size=3)      # right-padded batch
    assert batched.shape == (3, model.cfg.d_model)
    assert torch.allclose(alone, batched, atol=1e-5)
    idx = torch.tensor([tok.encode(texts[1])])
    assert torch.allclose(batched[1], hidden_states(model, idx).mean(1)[0], atol=1e-5)
    long = "fox " * 200                                  # cut to the context window
    assert embed_texts(model, tok, [long]).isfinite().all()


def test_bm25_matches_formula_and_ranks_rare_words():
    from llm.rag import BM25
    docs = ["the cat sat", "the dog sat on the mat", "a fox", "the the the"]
    bm = BM25(docs)
    s = bm.scores("fox")
    assert int(s.argmax()) == 2 and (s[[0, 1, 3]] == 0).all()
    # hand-computed score of "cat" in doc 0
    n, df, avgdl = 4, 1, (3 + 6 + 2 + 3) / 4
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    expect = idf * 1 * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * 3 / avgdl))
    assert abs(float(bm.scores("cat")[0]) - expect) < 1e-6
    # a common word is worth less than a rare one
    assert bm.idf["the"] < bm.idf["fox"]


def test_reciprocal_rank_fusion():
    from llm.rag import reciprocal_rank_fusion
    fused = reciprocal_rank_fusion([[0, 1, 2], [2, 1, 0]], k=60)
    assert abs(fused[1] - 2 / 62) < 1e-12
    assert abs(fused[0] - (1 / 61 + 1 / 63)) < 1e-12 and fused[0] == fused[2]
    assert reciprocal_rank_fusion([[5]]) == {5: 1 / 61}


def test_index_finds_exact_chunk_all_methods():
    from llm.rag import RAGIndex
    tok = tiny_tok()
    model = tiny_model(tok.vocab_size)
    facts = ["Paris is the capital of France.", "The owl hunts mice at night.",
             "Copper conducts electricity well.", "Bread rises because of yeast."]
    index = RAGIndex(model, tok, chunk_tokens=128)
    for i, f in enumerate(facts):
        index.add(f, source=f"doc{i}")
    for method in ("dense", "bm25", "hybrid"):
        for i, f in enumerate(facts):                    # an exact copy is always its own nearest neighbour
            hit = index.search(f, k=1, method=method)[0]
            assert hit.source == f"doc{i}" and hit.text == f, method
    hits = index.search("which animal hunts mice", k=2, method="bm25")
    assert hits[0].source == "doc1" and len(hits) == 2
    dense = index.search(facts[0], k=4, method="dense")
    assert abs(dense[0].score - 1.0) < 1e-4 and dense[0].score >= dense[-1].score


def test_centering_and_bm25_only_index():
    from llm.rag import RAGIndex
    tok = tiny_tok()
    model = tiny_model(tok.vocab_size)
    texts = ["the fox", "the dog", "the lazy dog", "brown fox jumps"]
    idx = RAGIndex(model, tok, center=True)
    for t in texts:
        idx.add(t, chunk=False)
    idx.build()
    assert idx.vectors.shape == (4, model.cfg.d_model)
    assert torch.allclose(idx.vectors.norm(dim=-1), torch.ones(4), atol=1e-5)
    raw = RAGIndex(model, tok, center=False)
    for t in texts:
        raw.add(t, chunk=False)
    raw.build()
    # without centring every pair of chunks looks alike; centring spreads them out
    off = ~torch.eye(4, dtype=torch.bool)
    assert (idx.vectors @ idx.vectors.T)[off].mean() < (raw.vectors @ raw.vectors.T)[off].mean()
    lexical = RAGIndex(None, tok)
    for t in texts:
        lexical.add(t, chunk=False)
    assert lexical.search("lazy", k=1, method="hybrid")[0].text == "the lazy dog"


def test_build_prompt_fits_budget_and_rag_generate_runs():
    from llm.rag import Hit, RAGIndex, build_prompt, rag_generate
    tok = tiny_tok()
    hits = [Hit(1.0, "the fox " * 5, "a", 0), Hit(0.5, "the dog " * 30, "b", 1)]
    full = build_prompt("Who?", hits)
    assert full.index("[1] the fox") < full.index("[2] the dog") and full.endswith("Answer:")
    short = build_prompt("Who?", hits, tok, max_tokens=len(tok.encode(full)) - 1)
    assert "[2]" not in short and "[1] the fox" in short          # weakest chunk dropped first
    chat = build_prompt("Who?", hits[:1], chat=True)
    assert chat.startswith("<|bos|><|user|>") and chat.endswith("<|assistant|>")
    model = tiny_model(tok.vocab_size)
    index = RAGIndex(model, tok, chunk_tokens=16).add(DOC)
    torch.manual_seed(0)
    answer, used = rag_generate(model, tok, index, "Who sat by the river?", k=2, max_new_tokens=5)
    assert isinstance(answer, str) and len(used) == 2
