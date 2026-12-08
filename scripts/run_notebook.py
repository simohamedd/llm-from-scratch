"""Run a Jupyter / Colab notebook top to bottom without Jupyter — to check it still works.

    python scripts/run_notebook.py notebooks/colab_course.ipynb                 # full run (slow on CPU)
    COURSE_QUICK=1 python scripts/run_notebook.py notebooks/colab_course.ipynb  # smoke run, ~1 min
    python scripts/run_notebook.py notebooks/colab_course.ipynb --json timings.json

A notebook is just JSON: a list of cells, each with a type ("markdown" / "code") and its source
lines. Running one is therefore simple: execute the code cells in order, in ONE shared namespace
(so variables carry over from cell to cell, like a kernel). The only extra work is the IPython
syntax that is not Python, of which the course notebook uses three forms:

    !python scripts/train.py --steps {STEPS}   shell command; {expr} is evaluated in the namespace
    %cd llm-from-scratch                        change directory
    %pip install -q -r requirements.txt         pip in the running interpreter

Each cell's wall time is printed (and optionally written as JSON), which is how the timings table in
docs/advanced/colab.md was measured. A failing shell command or exception stops the run with the
cell number — exactly what you want in CI. No dependency beyond the standard library.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

BRACES = re.compile(r"\{([^{}]+)\}")


def load_notebook(path: str | Path) -> dict:
    """Read an .ipynb file and check the bits of the nbformat-4 structure we rely on."""
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    if nb.get("nbformat") != 4 or not isinstance(nb.get("cells"), list):
        raise ValueError(f"{path}: not an nbformat-4 notebook")
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") not in ("markdown", "code", "raw") or not isinstance(cell.get("source"), (list, str)):
            raise ValueError(f"{path}: cell {i} is malformed")
    return nb


def cell_source(cell: dict) -> str:
    src = cell["source"]
    return src if isinstance(src, str) else "".join(src)


def code_cells(nb: dict) -> list[str]:
    return [cell_source(c) for c in nb["cells"] if c["cell_type"] == "code"]


def expand(command: str, ns: dict) -> str:
    """IPython-style interpolation: every {expr} in a shell line is replaced by str(eval(expr))."""
    return BRACES.sub(lambda m: str(eval(m.group(1), ns)), command)


def translate(source: str) -> str:
    """Turn IPython lines into plain Python calls to the helpers injected by `run`.

    Indentation is kept, so `!cmd` inside an `if` block works too. Continuation lines ending in a
    backslash are joined first (IPython does the same for shell lines)."""
    out, lines, i = [], source.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        while line.rstrip().endswith("\\") and line.lstrip().startswith(("!", "%")) and i + 1 < len(lines):
            i += 1
            line = line.rstrip()[:-1].rstrip() + " " + lines[i].strip()
        stripped, indent = line.lstrip(), line[: len(line) - len(line.lstrip())]
        if stripped.startswith("!"):
            out.append(f"{indent}__shell__({stripped[1:].strip()!r})")
        elif stripped.startswith("%cd "):
            out.append(f"{indent}__cd__({stripped[4:].strip()!r})")
        elif stripped.startswith("%pip "):
            out.append(f"{indent}__shell__({(sys.executable + ' -m pip ' + stripped[5:].strip())!r})")
        elif stripped.startswith("%"):
            out.append(f"{indent}pass  # ignored magic: {stripped}")
        else:
            out.append(line)
        i += 1
    return "\n".join(out)


def shell_commands(nb: dict) -> list[str]:
    """Every `!` command in the notebook (continuations joined, {expr} left unexpanded)."""
    cmds = []
    for src in code_cells(nb):
        for line in translate(src).splitlines():
            m = re.match(r"\s*__shell__\((.*)\)\s*$", line)
            if m:
                cmds.append(eval(m.group(1)))
    return cmds


def script_flags(command: str) -> tuple[str | None, list[str]]:
    """('scripts/train.py' or 'llm.serve', ['--steps', ...]) for a `python ...` command, else (None, [])."""
    try:
        argv = shlex.split(BRACES.sub("X", command))
    except ValueError:
        return None, []
    if not argv or not argv[0].startswith("python"):
        return None, []
    if argv[1:2] == ["-m"]:
        target, rest = argv[2], argv[3:]
    else:
        target, rest = argv[1], argv[2:]
    return target, [a.split("=")[0] for a in rest if a.startswith("--")]


def run(path: str | Path, cwd: str | Path | None = None, env: dict | None = None, log=print) -> list[dict]:
    """Execute every code cell of the notebook; return [{cell, seconds, first_line}, ...]."""
    nb = load_notebook(path)
    if cwd:
        os.chdir(cwd)
    if env:
        os.environ.update(env)
    if "" not in sys.path:                          # a kernel imports from its working directory
        sys.path.insert(0, "")
    ns: dict = {"__name__": "__main__"}

    def __shell__(command: str):
        command = expand(command, ns)
        if command.startswith("python "):           # run with *this* interpreter, like a kernel would
            command = shlex.quote(sys.executable) + command[len("python"):]
        log(f"  $ {command}")
        sys.stdout.flush()
        subprocess.run(command, shell=True, check=True)

    def __cd__(target: str):
        os.chdir(os.path.expanduser(expand(target, ns)))

    ns.update(__shell__=__shell__, __cd__=__cd__)
    timings = []
    for n, src in enumerate(code_cells(nb), 1):
        first = next((s for s in src.splitlines() if s.strip()), "")
        log(f"[cell {n}] {first[:80]}")
        sys.stdout.flush()
        t0 = time.time()
        exec(compile(translate(src), f"<cell {n}>", "exec"), ns)
        sys.stdout.flush()
        timings.append({"cell": n, "seconds": round(time.time() - t0, 2), "first_line": first})
    return timings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--cwd", default=None, help="directory to run in (default: current)")
    ap.add_argument("--json", help="write per-cell timings here")
    a = ap.parse_args()
    nb_path = Path(a.notebook).resolve()
    json_path = Path(a.json).resolve() if a.json else None
    t0 = time.time()
    timings = run(nb_path, cwd=a.cwd)
    total = time.time() - t0
    print(f"\nall {len(timings)} code cells ran in {total:.0f}s")
    for t in timings:
        print(f"  cell {t['cell']:2d}  {t['seconds']:7.1f}s  {t['first_line'][:70]}")
    if json_path:
        json_path.write_text(json.dumps({"total_seconds": round(total, 1), "cells": timings}, indent=2))


if __name__ == "__main__":
    main()
