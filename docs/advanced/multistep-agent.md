# Advanced — Multi-step agents: chained tool calls and recovering from tool errors

**Code:** `llm/multistep.py` (+ small opt-in hooks in `llm/tools.py`) · **Script:**
`scripts/multistep_agent_experiment.py` · **Tests:** `tests/test_30_multistep_agent.py` ·
**Chapter:** [7 — Apps](../07-apps.md) · **Builds on:** [Tool calling & agent loop](tool-calling.md)

[Tool calling](tool-calling.md) taught a 0.77M model to answer `What is 47*38?` with **one** call. Real
agent work is a **chain** — each step needs the previous step's result — and real tools **fail**. This
page adds both, and shows the one trick real agent models use to survive failures: *put failures in the
SFT data*.

```
What is (47+12)*38?
<tool_call>{"name":"add","arguments":{"x":47,"y":12}}</tool_call>       ← the model's mistake (seen, NOT trained)
<tool_response>error: TypeError: add() got an unexpected keyword argument 'x'</tool_response>
<tool_call>{"name":"add","arguments":{"a":47,"b":12}}</tool_call>       ← the correction (trained)
<tool_response>59</tool_response>
<tool_call>{"name":"mul","arguments":{"a":59,"b":38}}</tool_call>       ← step 2 copies 59 from step 1
<tool_response>error: ToolUnavailable: service busy, retry</tool_response>   ← the world failed
<tool_call>{"name":"mul","arguments":{"a":59,"b":38}}</tool_call>       ← retry the same call (trained)
<tool_response>2242</tool_response>
2242
```

## How it works

### 1. Chained calls need nothing new in the loop
`run_agent` already loops *call → execute → observe* until the model answers without a call, so a
2-step chain is just two iterations. What is new is the **data**: `chained_trajectory()` builds
`(a op1 b) op2 c` problems where the second call's `a` is the first call's result. The model must learn
to copy a number out of a `<tool_response>` into its next call — the same induction-copy skill as
copying from the question, one hop further back.

### 2. Two kinds of failure
| kind | example | right reaction |
|---|---|---|
| environment error | timeout, rate limit, 503 → `error: ToolUnavailable: service busy, retry` | retry the **same** call |
| model mistake: invented tool | `times(a,b)` → `error: unknown tool 'times'` | fix the **name** |
| model mistake: wrong arguments | `add(x,y)` → `error: TypeError: … unexpected keyword argument 'x'` | fix the **arguments** |

`run_agent` never crashes on these — `execute_call` turns every failure into an `error: …` string the
model reads as the tool result. Whether the model *does something sensible* with it is a training question.

### 3. Error-injected SFT data
`inject_error(messages, tools, kind, rng)` takes a clean trajectory and, before a random tool-calling
turn, inserts one failed attempt and its error, then lets the original (correct) call follow as the
recovery. Two details matter:

* **Real error strings.** The error text is produced by calling the real `execute_call` (on the real tool,
  or on an always-down copy for environment errors), so the model trains on exactly the strings it will
  see when deployed.
* **Loss masking of the mistake.** If the bad call were trained on, SFT would *teach the model to make it*.
  So the wrong call is rendered into the context but marked `"train": False`: `conversation_segments`
  gives it label `-100`. Only the correction is learned. For an environment error the first call was
  correct, so it stays trained.

`agent_dataset(single, chained, tools, error_frac)` mixes 1-step and 2-step trajectories and injects one
error into `error_frac` of them (kinds cycled evenly). `error_frac=0` is the clean baseline.

### 4. A reproducible evaluation harness
* `flaky_tools(tools, p, seed)` — every call fails with probability `p` (one seeded RNG).
* `corrupting_chat_fn(chat_fn, p, seed)` — with probability `p` the model's call is swapped for a typical
  mistake (wrong name or wrong argument names), **at most once per episode**: it measures "does the model
  recover from one mistake of its own?" without waiting for it to make one.
* `run_agent(..., max_consecutive_errors=k)` — opt-in guard: give up after `k` failed calls in a row
  instead of burning the whole `max_turns` budget on a stuck retry loop.

### 5. A trap found on the way: truncated trajectories
A 1-step trajectory with a retry is ~300 byte-tokens and a 2-step one with a retry up to 469 — longer than
a 256 context. `encode_conversation` truncates to the context, so the *end* of the trajectory — the retry
and the final answer, the very thing being taught — was silently never trained, and the model garbled the
retry's `</tool_call>`. `sft_conversations` now logs a warning when it truncates; the experiment uses
context 512.

## Run it
```bash
python scripts/multistep_agent_experiment.py                    # the table below (~35 min on 2 CPU cores)
python scripts/multistep_agent_experiment.py --steps 300 --n-test 30   # quick smoke run
python scripts/multistep_agent_experiment.py --train-on-mistakes       # ablation: don't mask the wrong calls
python -m pytest -q tests/test_30_multistep_agent.py
```

## Measured result
Bytes tokenizer, fresh 0.77M model (d_model 128, 4 layers, context 512), 1500 SFT steps, batch 32, same
init and batch order for both arms. Train: 3,000 one-step + 6,000 two-step problems; the *recovery* arm has
one injected error in 30 % of them (⅓ environment, ⅓ wrong name, ⅓ wrong arguments). Test: 150 held-out
two-step problems (+ 60 held-out one-step) through `run_agent(max_turns=8, max_consecutive_errors=3)`,
with failure probability `p = 0.3`.

| arm | 1-step clean | 2-step clean | 2-step flaky tools | 2-step corrupted calls |
|---|---:|---:|---:|---:|
| clean SFT | 100.0 % | **100.0 %** | 54.0 % | 50.7 % |
| recovery SFT (30 % injected errors) | 100.0 % | 98.0 % | **78.0 %** | **93.3 %** |

Correct answers split by how many tool errors happened in the episode:

| arm / condition | 0 errors | 1 error | 2+ errors |
|---|---:|---:|---:|
| clean — flaky | 81 / 81 | **0 / 69** | — |
| clean — corrupted | 76 / 76 | **0 / 74** | — |
| recovery — flaky | 79 / 81 | **38 / 42** | **0 / 27** |
| recovery — corrupted | 75 / 76 | **65 / 74** | — |

**Reading it.**
* Chaining is easy at this scale: both arms solve 98–100 % of held-out 2-step problems when nothing fails.
* The clean model **never** recovers — 0 of 143 episodes with an error. It has never seen `error:` in a
  tool response and simply answers right after it (mean 2.7 turns instead of 3).
* With failures in the SFT data the same model recovers from a single error 88–90 % of the time — retrying
  after a timeout and *correcting* a wrong tool name or argument names it never produces itself, since those
  calls were loss-masked. Example: `add({"x":73,"y":58}) -> error: TypeError … 'x' -> add({"a":73,"b":58})
  -> 131 -> mul({"a":131,"b":12}) -> 1572`.
* It recovers from **one** error, not two: the training data never had two failures in a row, and all 27
  episodes where the retry failed again were lost. That makes flaky tools (78 %) harder than corrupted calls
  (93 %), where at most one corruption happens per episode. The model learns the patterns in its data, no
  more.
* Cost: 2-step clean accuracy 100 → 98 % (2 of 150) — within run-to-run noise here: an earlier run with a
  different batch order gave recovery 100 % clean / 82 % flaky / 100 % corrupted. The recovery arm's
  conversations are also ~19 % longer on average (282 vs 236 tokens), so it trains on more tokens per step.

## Exercises
1. Fix the 0 / 27: inject *up to two* consecutive failures (`inject_error` twice on the same turn) into a
   few percent of the data and re-measure the `2+` column.
2. Run `--train-on-mistakes`. Does the model start *making* the masked mistakes on clean tools? Count
   calls to `plus` / `times` and `{"x":…}` arguments.
3. Make a tool fail **permanently** for some inputs (e.g. `div` by zero) and teach the model to give up
   gracefully ("cannot divide by zero") instead of retrying until `max_consecutive_errors`.
4. Add 3-step problems (`((a op b) op c) op d`) only at test time. Does a model trained on ≤ 2 steps
   generalise to 3?
5. Give the error more information (`error: unknown tool 'times'; available: add, sub, mul`). Does the
   correction rate on unseen invented names go up?
6. Wire `flaky_tools` around MCP tools (`llm/mcp.py`) and kill the server mid-run: is a dead server an
   environment error the model can retry?

## Which real models use it
* **Llama 3 / 3.1** tool-use SFT and **Qwen 2.5 / Qwen 3** agent data include multi-step trajectories and
  traces where the model reads an error and corrects itself; **AgentTuning** (Zeng et al. 2023),
  **FireAct** and **ToolLLM** train on multi-step agent trajectories collected from stronger models.
* **SWE-agent** / **OpenHands** trajectories used to train coding agents are mostly *error → fix* loops
  (failed tests, tracebacks). Masking failed actions from the loss vs. keeping them is a design choice those
  papers discuss; masking is what we do here.
* Agent frameworks (OpenAI Agents SDK, LangGraph, Claude Code) add the harness side: return tool exceptions
  to the model as text, cap retries, and stop runaway loops — `max_consecutive_errors` in miniature.
