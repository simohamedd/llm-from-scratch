"""The Colab notebook: valid nbformat, every command matches a real script + flag, and it runs end to end."""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from helpers import TEXT, tiny_model, tiny_tok

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "colab_course.ipynb"
sys.path.insert(0, str(ROOT / "scripts"))
import run_notebook as rn  # noqa: E402


def test_notebook_structure():
    nb = rn.load_notebook(NB)
    assert nb["metadata"]["accelerator"] == "GPU"                    # Colab opens it on a GPU runtime
    cells = nb["cells"]
    assert cells[0]["cell_type"] == "markdown"
    badge = rn.cell_source(cells[0])
    assert "colab.research.google.com/github/simohamedd/llm-from-scratch/blob/main/notebooks/colab_course.ipynb" in badge
    for c in cells:
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None   # committed clean
            ast.parse(rn.translate(rn.cell_source(c)))                    # valid Python once magics are translated
    ids = [c["id"] for c in cells]
    assert len(ids) == len(set(ids))
    # every chapter is covered
    text = "".join(rn.cell_source(c) for c in cells)
    for ch in ["01-tokenizer", "02-transformer", "03-pretraining", "04-inference", "05-finetuning",
               "06-serving", "07-apps"]:
        assert f"docs/{ch}.md" in text


def declared_flags(target: str) -> set[str]:
    path = ROOT / (target.replace(".", "/") + ".py" if not target.endswith(".py") else target)
    assert path.exists(), f"notebook calls a missing script: {target}"
    return set(re.findall(r'add_argument\(\s*"(--[\w-]+)"', path.read_text()))


def test_every_command_uses_real_scripts_and_flags():
    cmds = rn.shell_commands(rn.load_notebook(NB))
    python_cmds = [c for c in cmds if c.startswith("python")]
    assert len(python_cmds) >= 10
    seen = set()
    for c in python_cmds:
        target, flags = rn.script_flags(c)
        known = declared_flags(target)
        unknown = [f for f in flags if f not in known]
        assert not unknown, f"{c!r}: unknown flags {unknown}"
        seen.add(target)
    for script in ["scripts/prepare_data.py", "scripts/train.py", "scripts/finetune.py", "scripts/evaluate.py",
                   "scripts/export_hf.py", "scripts/rag.py", "scripts/eval_quant.py"]:
        assert script in seen
    # every {VAR} used in a shell line is defined by the config cell
    config = rn.code_cells(rn.load_notebook(NB))[1]
    for c in cmds:
        for var in rn.BRACES.findall(c):
            assert re.search(rf"\b{var}\b", config) or var == "FLAGS", var


def test_translate_magics():
    src = "x = 3\n!echo {x+1} \\\n   done\nif x:\n    %cd /tmp\n%pip install -q foo\n%matplotlib inline\n"
    out = rn.translate(src)
    assert "__shell__('echo {x+1} done')" in out
    assert "    __cd__('/tmp')" in out                                   # indentation kept
    assert "-m pip install -q foo" in out
    assert "pass  # ignored magic: %matplotlib inline" in out
    ast.parse(out)
    assert rn.expand("train --steps {x * 2}", {"x": 21}) == "train --steps 42"
    assert rn.script_flags("python scripts/train.py --steps {S} --qk-norm") == ("scripts/train.py", ["--steps", "--qk-norm"])
    assert rn.script_flags("python -m llm.serve --port=8000") == ("llm.serve", ["--port"])
    assert rn.script_flags("git clone x") == (None, [])


def test_runner_shares_namespace_and_stops_on_error(tmp_path):
    def nb(cells):
        p = tmp_path / "t.ipynb"
        p.write_text(json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": [
            {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": c}
            for c in cells]}))
        return p
    cwd = os.getcwd()
    try:
        t = rn.run(nb(["N = 5", "!echo {N} > out.txt", "assert open('out.txt').read().strip() == '5'"]),
                   cwd=tmp_path, log=lambda *a: None)
        assert [x["cell"] for x in t] == [1, 2, 3]
        try:
            rn.run(nb(["!exit 3"]), cwd=tmp_path, log=lambda *a: None)
            raise AssertionError("a failing shell command must stop the run")
        except subprocess.CalledProcessError:
            pass
    finally:
        os.chdir(cwd)


def test_eval_quant_weight_error_int8_and_int4():
    """Regression: the int8 row of scripts/eval_quant.py crashed (Int8Linear has no .weight)."""
    import copy

    import eval_quant
    from llm.quantize import quantize_int4, quantize_int8
    base = tiny_model(tiny_tok().vocab_size)
    e8 = eval_quant.weight_error(base, quantize_int8(copy.deepcopy(base)))
    e4 = eval_quant.weight_error(base, quantize_int4(copy.deepcopy(base), 32))
    assert 0 < e8 < e4 < 0.2                                         # int8 is the more precise one
    assert eval_quant.weight_error(base, copy.deepcopy(base)) == 0.0


def test_notebook_runs_end_to_end_quick(tmp_path):
    """Run every cell in COURSE_QUICK mode on a copy of the repo (no network: the corpus is pre-seeded)."""
    work = tmp_path / "repo"
    keep = ["llm", "scripts", "docs", "data", "notebooks", "requirements.txt"]
    for name in keep:
        src = ROOT / name
        (shutil.copytree(src, work / name, ignore=shutil.ignore_patterns("__pycache__", "corpus.txt", "*.tokens.pt"))
         if src.is_dir() else shutil.copy(src, work / name))
    (work / "data" / "corpus.txt").write_text(("ROMEO: But soft, what light through yonder window breaks? " * 20
                                               + TEXT + "\n") * 40, encoding="utf-8")
    env = {**os.environ, "COURSE_QUICK": "1"}
    r = subprocess.run([sys.executable, "scripts/run_notebook.py", "notebooks/colab_course.ipynb", "--json", "t.json"],
                       cwd=work, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    out = r.stdout
    assert "max |full - cached|" in out
    assert "streamed" in out and "data: [DONE]" in out               # the OpenAI-compatible server answered
    assert "| int8 per-row |" in out                                   # quantization table complete
    assert (work / "export" / "model" / "model.safetensors").exists()
    assert (work / "checkpoints" / "advanced" / "best.pt").exists()   # section 9: --out-dir kept runs apart
    assert torch.load(work / "checkpoints" / "advanced" / "best.pt", map_location="cpu")["model_config"]["qk_norm"]
    assert (work / "my_llm.zip").exists()
