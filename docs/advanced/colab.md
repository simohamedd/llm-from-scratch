# Advanced — The whole course in one Colab notebook

**Notebook:** [`notebooks/colab_course.ipynb`](../../notebooks/colab_course.ipynb) ·
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/simohamedd/llm-from-scratch/blob/main/notebooks/colab_course.ipynb)
· **Runner:** [`scripts/run_notebook.py`](../../scripts/run_notebook.py) · **Test:** `tests/test_33_colab_notebook.py`
**Builds on:** every chapter

## The idea
The course is meant to be run, not just read. A laptop CPU is enough for the `nano` preset, but not
everyone has a Python + PyTorch setup at hand, and the larger presets want a GPU. Google Colab gives
anyone a free T4 GPU in the browser. So: one notebook that clones the repo and runs **every chapter
end to end**, in order, with nothing to install.

Two rules shaped it:

1. **The notebook adds no code of its own.** Every step is a course script (`!python scripts/…`) or a
   few lines of Python calling `llm/`. What you run in Colab is exactly what the chapters teach; a fix in
   `llm/` fixes the notebook too.
2. **It must not rot.** A notebook nobody executes breaks quietly the first time a script gains or
   loses a flag. So the repo can run the notebook *without Jupyter*, and a test does so on every commit.

## What it runs

| § | Chapter | Cell does |
|---|---|---|
| 0 | setup | clone the repo (skipped inside a checkout), `pip install` FastAPI / uvicorn / httpx, pick sizes for GPU or CPU |
| 1 | [Tokenization](../01-tokenizer.md) | download Tiny Shakespeare, train BPE, show how a line splits into tokens |
| 2 | [Transformer](../02-transformer.md) | build the preset, count parameters, check *cached decoding == full forward* |
| 3 | [Pre-training](../03-pretraining.md) | `scripts/train.py`, keep the result as `checkpoints/base.pt` |
| 4 | [Inference](../04-inference.md) | greedy vs temperature + top-p vs temperature + top-k |
| 5 | [Fine-tuning](../05-finetuning.md) | LoRA-SFT + DPO (`scripts/finetune.py`), chat with the result |
| 6 | [Serving](../06-serving.md) | int8 / int4 table (`scripts/eval_quant.py`); start `llm.serve` on a free port, call `/v1/chat/completions` plain and streamed |
| 7 | [Apps](../07-apps.md) | RAG search over the course docs; the calculator tool-calling experiment |
| 8 | [Evaluation](evaluation.md) · [Export](safetensors-export.md) | base vs SFT table; export to safetensors + `config.json` + `tokenizer.json` with `--check` |
| 9 | any advanced chapter | train a second model with `FLAGS = "--qk-norm --optimizer muon"` and a same-length baseline, compare them |
| 10 | — | zip the exported model and download it |

The second cell holds every knob. On a GPU it trains `micro` (4.7M params, context 256, vocab 1024,
3,000 steps); on CPU it falls back to `nano` (0.8M, context 128, vocab 512, 600 steps).
`COURSE_QUICK=1` shrinks everything to a ~1 minute smoke run, which is what the test uses.

Section 9 needed one small change to the course: `scripts/train.py --out-dir DIR` (default
`checkpoints`, so nothing else changes), so two training runs no longer overwrite each other's `best.pt`.

## How the headless runner works
An `.ipynb` file is JSON: `{"nbformat": 4, "cells": [{"cell_type": "code", "source": [...]}, ...]}`.
"Running a notebook" is just executing the code cells in order **in one shared namespace** (that is all a
kernel is, from the notebook's point of view). `scripts/run_notebook.py` does exactly that with
`exec`, after translating the three bits of IPython syntax the notebook uses into plain calls:

```
!python scripts/train.py --steps {STEPS}   ->  __shell__('python scripts/train.py --steps {STEPS}')
%cd llm-from-scratch                       ->  __cd__('llm-from-scratch')
%pip install -q -r requirements.txt        ->  __shell__('<this python> -m pip install -q -r requirements.txt')
```

`__shell__` expands every `{expr}` by evaluating it in the namespace (IPython's rule), runs the command
with `check=True` and swaps `python` for the running interpreter. Indentation is kept, so `!cmd` inside
an `if` works, and `\` continuation lines are joined. Like a kernel, the working directory goes on
`sys.path`, so `from llm.model import GPT` works after `%cd`. The first failing command or exception
stops the run and names the cell; each cell's wall time is printed (and written with `--json`). It uses
only the standard library — no `jupyter`, `nbconvert` or `papermill`.

The test (`tests/test_33_colab_notebook.py`) checks four things:
- the file is valid nbformat 4, committed without outputs, opens on a GPU runtime, and every code cell
  parses as Python once the magics are translated;
- every `!python …` command names a script that exists **and only flags that script declares** — the
  usual way notebooks rot — and every `{VAR}` it uses is set in the config cell;
- the translator and the runner (shared namespace, failing command stops the run);
- **the notebook runs end to end** in `COURSE_QUICK` mode on a copy of the repo with a pre-seeded corpus
  (no network), including the HTTP server answering, the quantization table, the export and section 9.

Running it for real found a bug in the course: `scripts/eval_quant.py` crashed on its int8 row
(`Int8Linear` gained a `dequantize()` method when QLoRA landed, and the script then read a `.weight` it
doesn't have). Fixed, with a regression test.

## Run it
In the browser: click the badge, *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*.

Locally, or in CI:

```bash
python scripts/run_notebook.py notebooks/colab_course.ipynb                 # the full CPU-sized run
COURSE_QUICK=1 python scripts/run_notebook.py notebooks/colab_course.ipynb  # ~1 minute smoke run
python scripts/run_notebook.py notebooks/colab_course.ipynb --json timings.json
```

Run it from a checkout (it trains into `checkpoints/` and writes `export/`, `my_llm.zip`), or from an
empty folder, where it clones the repo first exactly as on Colab.

## Measured result
`python scripts/run_notebook.py notebooks/colab_course.ipynb`, CPU-sized settings (no GPU in this
environment), 2 CPU cores, torch 2.15, Tiny Shakespeare. **All 17 code cells ran in 501 s (8.4 min).**

| § | step | time | result |
|---|---|---|---|
| 1 | tokenizer (vocab 512, 100k chars) | 7 s | 2.17 bytes / token on the corpus |
| 2 | cache check | <1 s | max \|full − cached\| = 7e-7 |
| 3 | pre-training nano, 600 steps | 131 s | val ppl 511 → **15.2** |
| 5 | LoRA-SFT 300 + DPO 30 steps | 11 s | `"Say hello."` → `"Hello! How can I help you today?"` |
| 6 | quantization | 3 s | int8 ppl 15.77 = fp32 (3.25 → 1.06 MB); int4 Q4_0 g32 15.89 (0.71 MB) |
| 6 | server | 2 s | 38-token answer over HTTP, 39 SSE events streamed |
| 7 | RAG (BM25, 416 chunks) | 3 s | top hit for "How does LoRA fine-tuning work?" = chapter 5 |
| 7 | tool calling, 600 steps | 178 s | arithmetic 3.3 % from weights vs **43.3 %** with the calculator |
| 8 | evaluation + export | 11 s | export reloads bit-exactly, 64/64 greedy tokens identical |
| 9 | `--qk-norm --optimizer muon` vs baseline, 300 steps each | 155 s | val ppl **16.72 vs 19.19** |

Things worth noticing in those numbers, honestly reported:

- **Section 9 is a real result**, not a demo: at 300 steps QK-norm + Muon reaches ppl 16.72 against the
  baseline's 19.19 (bits/byte 2.26 vs 2.37). Last-word exact match (5.5 % vs 6.5 %) and cloze accuracy
  (42.0 % vs 39.5 %) are within noise at 200 items.
- **Short tool-calling runs don't reach the doc's numbers.** With 600 steps the tool user gets 43 %
  (add 55 %, sub 75 %, **mul 0 %**); [the tool-calling chapter](tool-calling.md) measures 100 % at its
  default 1,500 steps. The GPU settings use 1,500.
- **SFT costs the base skill.** The fine-tuned model's perplexity on Shakespeare jumps 15.3 → 94.4: 300
  LoRA steps on a dozen chat examples overwrite a lot of a 0.8M model. That is catastrophic forgetting in
  miniature, and the reason real SFT mixes in pre-training data.
- **RAG uses BM25 here.** With 400-token chunks BM25 finds chapter 5; the hybrid ranking puts a
  gradient-checkpointing paragraph first, because a model trained on Shakespeare embeds Markdown poorly
  (the [RAG chapter](rag.md) measures BM25 ~3× better than this model's embeddings).

The GPU settings (`micro`, 3,000 steps, tool calling at 1,500 steps) could not be timed here — there is
no GPU in this environment. A 150-step CPU run of `micro` (4.69M params, vocab 1024) at the default
learning rate trains smoothly (val ppl 1063 → 74 → 49 → 42.7 at steps 0 / 50 / 100 / 150, ~1.8 s per
step on 2 cores); the first GPU run will show how long the whole notebook takes on a T4.

## Exercises
1. Change `FLAGS` in section 9 to `--experts 4 --top-k 2`, then `--mla-kv-rank 32`, then
   `--schedule wsd`. Which helps most at 300 steps? Does the ranking hold at 3,000 on a GPU?
2. Fix the forgetting: mix Tiny Shakespeare windows into the SFT batches (or lower the step count) and
   find the cheapest change that keeps the base perplexity under 20 while `"Say hello."` still works.
3. Add a cell that runs `scripts/finetune.py --qlora nf4` and compares it with the LoRA model.
4. Teach `scripts/run_notebook.py` to write each cell's stdout back into the notebook's `outputs`
   (nbformat `stream` outputs), so a CI run produces a pre-rendered notebook to publish.
5. Add a CI job that runs `COURSE_QUICK=1 python scripts/run_notebook.py notebooks/colab_course.ipynb`
   on its own (the unit test already does it; a job would surface notebook breakage as its own red X).

## Where this pattern is used
Executable notebooks tested in CI are standard in ML projects: Hugging Face's course and the
`transformers` / `diffusers` docs ship "Open in Colab" notebooks generated from their tutorials; fast.ai's
`nbdev` runs every notebook as a test; `papermill` (Netflix) parameterises and executes notebooks in
pipelines; Karpathy's *Zero to Hero* series is a set of Colab notebooks. The runner here is the
minimal version of `papermill` / `nbclient`: same idea, ~150 lines, no kernel process.
