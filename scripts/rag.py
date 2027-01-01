"""Ask questions about your own documents with your own model (RAG).

    python scripts/rag.py --docs notes/ README.md --question "What is LoRA?"
    python scripts/rag.py --docs docs/ --ckpt checkpoints/sft.pt --chat          # interactive, SFT model
    python scripts/rag.py --docs docs/ --no-model --question "speculative"       # BM25 search only

Prints the retrieved chunks (score, source) and, unless --search-only / --no-model, the answer.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.rag import RAGIndex, load_documents, rag_generate  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", nargs="+", required=True, help="text / markdown files or folders")
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    ap.add_argument("--question", help="ask once and exit (otherwise interactive)")
    ap.add_argument("--k", type=int, default=3, help="chunks put in the prompt")
    ap.add_argument("--method", default="hybrid", choices=RAGIndex.METHODS)
    ap.add_argument("--chunk-tokens", type=int, default=96)
    ap.add_argument("--overlap-tokens", type=int, default=16)
    ap.add_argument("--layer", type=int, default=None, help="hidden layer to embed with (default: final)")
    ap.add_argument("--chat", action="store_true", help="use the chat template (SFT checkpoint)")
    ap.add_argument("--search-only", action="store_true", help="show the retrieved chunks, don't generate")
    ap.add_argument("--no-model", action="store_true", help="BM25 only, no checkpoint needed")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.7)
    a = ap.parse_args()

    tok = BPETokenizer.load(a.tokenizer)
    model = None
    if not a.no_model:
        from llm.trainer import load_checkpoint
        model = load_checkpoint(a.ckpt).eval()
    docs = load_documents(a.docs)
    index = RAGIndex(model, tok, a.chunk_tokens, a.overlap_tokens, layer=a.layer).add_documents(docs).build()
    method = "bm25" if model is None else a.method
    print(f"indexed {len(docs)} documents -> {len(index.chunks)} chunks ({method} search)")

    def ask(q):
        for h in index.search(q, a.k, method):
            print(f"  [{h.score:.3f}] {h.source}#{h.chunk_id}: {h.text.strip()[:120]!r}")
        if model is not None and not a.search_only:
            answer, _ = rag_generate(model, tok, index, q, k=a.k, method=method, chat=a.chat,
                                     max_new_tokens=a.max_new_tokens, temperature=a.temperature)
            print(f"\n{answer.strip()}\n")

    if a.question:
        ask(a.question)
        return
    while True:
        try:
            q = input("question> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q:
            ask(q)


if __name__ == "__main__":
    main()
