# H200 lab: GPU experiments inside a check's prepare()

`okc check` is our only H200 access. A check's `prepare()` runs untimed for up to 300 s, and the last 16,000
characters of stdout come back in `profiles/<file>.<job>.log`. The lab uses that spare prepare time to run timing
experiments on synthetic data and print one compact line per result. **Measurement only: nothing in here goes into a
submission** (a lab-embedded file is for `okc check`, never `okc submit`).

## Files

| file | what |
|---|---|
| `labutil.py` | judge-like timing: `capture(fn)`, `time_graph(g)` (512 MB read-flush before each replay, event-timed replay, median us), `empty_us()` (same for a 1-kernel graph: the fixed overhead), `bench(fn)`, `cupti_batch(graphs)` (one torch.profiler session: per-graph kernel span / per-kernel durations / gaps), `emit(line)`, `f1(x)` |
| `lab.py` | runner: `run(modules, budget_s, max_chars, only=None, allow_risky=True)` |
| `embed.py` | inlines labutil + lab + modules into a host file and wraps its `prepare` |
| `run_local.py` | local CLI: `python run_local.py exp_a.py exp_b.py --budget 100 [--only n1,n2] [--no-risky]` |
| `exp_*.py` | experiment modules (see BACKLOG.md for what each decides) |
| `RESULTS.md` | append-only H200 results (job id, numbers, what it decides) |
| `BACKLOG.md` | prioritised experiment list; track agents append requests here |

## Embedding the lab into your own check (track agents)

```bash
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
.venv-judge/bin/python dev/h200_lab/embed.py problems/<track>/cand_x.py problems/<track>/cand_x_lab.py \
    --modules dev/h200_lab/exp_dram.py,dev/h200_lab/exp_launch.py --only dram_size,launch_chain \
    --budget 120 --max-chars 6000
# test locally first (your own local harness on the _lab file), then:
okc check problems/<track>/cand_x_lab.py --no-wait --json
grep '^LAB ' problems/<track>/profiles/cand_x_lab.<job>.log
```

What embed does: the host file is copied unchanged (first line `# okc: problem=...` kept). Each of labutil.py, lab.py
and the modules is wrapped in its own function scope (`def _h200lab_mod_<name>(_H200LAB_NS): ...; return
dict(locals())`), so no name can clash with your file, and no `exec`/`eval` is used. A new `prepare()` at the end
calls your `prepare` first (your tuning prints come first, your returned state is passed through unchanged), then
runs the lab once per process. Lab budget = `min(--budget, 300 - 20 - your prepare time)`.

Budget rules of thumb:
- `--budget`: whole check ≤ 10 min including your tests and timing. Know your host's run time (e.g. the prefill
  starter takes ~4 min) and keep host prepare + lab ≤ ~280 s.
- `--max-chars`: your own prints + lab must stay under 16,000 chars or the head gets cut. Default 6000 for track
  checks; ~12000 for lab-only checks. Each torch.profiler session also writes two `USDT ... profiler_start/stop`
  lines to **stderr** (not counted by the runner; may or may not land in the log).
- `--risky` is off by default: risky experiments (clusters, TMA/mbarrier, inline PTX, CUPTI C API) can leave a
  sticky CUDA error that would fail your host's tests. Only lab-only checks should use `--risky`.

## Writing an experiment module

```python
import torch, triton, triton.language as tl
import labutil as LU          # rewired to the embedded copy by embed.py

@triton.jit
def _k(x_ptr): ...

def exp_mything(budget_s):     # budget_s: seconds left for the whole lab; stop early if you are long
    g = LU.capture(lambda: _k[(132,)](x))
    r = LU.time_graph(g)       # dict(med, p10, p90, min, n) in us, cold L2
    LU.emit("partial result")  # printed immediately (survives a later crash)
    return [f"x={LU.f1(r['med'])}us net={LU.f1(r['med'] - LU.empty_us())}"]

EXPERIMENTS = [dict(name="mything", fn=exp_mything, est_s=10, risky=False, doc="one line")]
```

Rules: synthetic data only; no subprocess / network / reading harness files; no `global`, `from x import *`,
`globals()`, `exec`/`eval` (embed rejects them); module-level code only defines things (no GPU work at import);
free your tensors (the runner calls `gc.collect()` + `empty_cache()` after each experiment); anything that could
raise a sticky CUDA error must pass locally (compute-sanitizer where possible) and be marked `risky=True`.
Output: one line per measurement, ≤ ~200 chars, no tensor dumps.

Timing conventions in result lines: `ev` = event-timed graph replay after a 512 MB flush (what the judge sees
before its ~4 us subtraction), `net` = ev − empty-graph ev, `span` = CUPTI first-kernel-start → last-kernel-end
inside a replay (kernel time without launch latency), `gap` = CUPTI idle between consecutive kernels.
