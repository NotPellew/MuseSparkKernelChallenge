# Experiment manifests (for track agents)

One Python file per track defining `EXPERIMENTS = [dict(...), ...]`. `run_all.py` loads every `*.py` here except
`common.py` and files starting with `_`. Toolkit track keys (experiment name prefix, `--track`, `--problem`): `env`
(P0), `bf16`, `attention`, `moe`, `decode`, `prefill`, `compress`, `lab` (cross-track P4).

**Next session (2026-10-24 ~14:20 UTC refresh): `next_session.py`** holds every entry of plan `next` (the default of
go.sh / rental_start.sh / prep_rental.sh; order `h200/order_next.txt`, plan `h200/PLAN_NEXT.md`). Its entries carry
explicit track keys and the names `<track>.nx.*` (`<track>.nx.calib.board`, `<track>.nx.nearby.board`,
`<track>.nx.ncu.board_multi`, `<track>.nx.tournament_r5`, ...), tagged `plans=("next", "60", "120")`. The board file of
each track comes from `h200/BOARD.json` (the manifest refuses to load on a sha256 mismatch). A new entry for the next
session goes into next_session.py (helper `nx()`) AND a line in order_next.txt.

**Round-9 refresh (2026-10-25 ~04:00 UTC): `r9_session.py`** adds 18 entries `<track>.nx.r9.*` to plan `next`
(round-9 submit candidates and labs from `h200/LEADS.json`, sha256-pinned like BOARD.json; WV9 under compute-sanitizer;
ncu / nsys of the round-9 open questions). `BOARD.json` now holds the 2026-10-25 board files, and next_session.py
switches off its round-4 entries that were answered since (`OBSOLETE_R9`). Helper scripts that are not manifests
live in `experiments/r9tools/` (run_all only loads `*.py` directly in this folder, so a helper `.py` here would be
loaded as a manifest). Order: `h200/order_next.txt`; plan: `h200/PLAN_NEXT.md`; exact commands:
`h200/notes/r9_commands.txt`.

The per-track round-2/3 manifests below are Saturday / Sunday only since the refresh (their "60"/"120" tags were
removed, so `--day none` / `--plan` no longer mixes them in).

Round-2/3 files (2026-10-24): the round-2 manifests are named after the problem folders and keep the toolkit track key:

| file | track key | names | candidates |
|---|---|---|---|
| `bf16_proj.py` | bf16 | `bf16.sat.*`, `bf16.sun.*` | `h200/candidates/bf16_proj/` |
| `attention_decode.py` | attention | `attention.*sat_*`, `attention.*sun_*` | `h200/candidates/attention_decode/` |
| `moe_w4a16.py` | moe | `moe.*sat_*`, `moe.*sun_*` | `h200/candidates/moe_w4a16/` |
| `decode_layer.py` | decode | `decode.sat.*`, `decode.sun.*` | `h200/candidates/decode_layer/` |
| `prefill_layer.py` | prefill | `prefill.sat.*`, `prefill.sun.*` | `h200/candidates/prefill_layer/` |
| `compress.py` | compress | `compress.sat.*`, `compress.sun.*` | `h200/candidates/compress/` |
| `env.py`, `lab.py` | env, lab | P0 probes, P4 wildcards (untagged: every plan) | |
| `next_session.py` | all five + bf16 | `<track>.nx.*` (plan `next`) | board files from `h200/BOARD.json`; round-5 drop zones (off since round 9) |
| `r9_session.py` | all five | `<track>.nx.r9.*` (plan `next`) | round-9 leads + labs from `h200/LEADS.json` |

`bf16.py`, `attention.py`, `moe.py`, `decode.py`, `prefill.py` are empty stubs (their docstrings say where each old
entry went); keep them empty, or their untagged entries would run in every plan next to the new ones.

## Days and run order

Every round-2 entry carries a day tag in `plans`: `("saturday",)` / `("sunday",)` (bf16, decode) or
`("saturday", "60", "120")` / `("sunday", "60", "120")` (attention, moe, prefill, compress). Entries without `plans`
run in every plan. `go.sh N --day saturday` passes `--plan-name saturday --order h200/order_saturday.txt` to run_all:
only that day's entries (plus untagged ones), in the order file's order (P0 first; unlisted entries afterwards in
phase order). A NEW entry must therefore (1) carry the day tag and (2) be added to `h200/order_<day>.txt` at the right
place, or it only runs if time is left at the end. Manifest-time branches (an okc check returned or not) are fine:
list every branch's name in the order file; names that are not selected are simply absent.

Plan `next` dry-runs (what preflight prints): `run_all.py --dry-run --budget 46m --plan-name next --order
h200/order_next.txt --caps +h200,+sglang,+ncu,+nsys,+nvcc` (60-minute rental, new VM) and `--budget 106m` (120 min).

Check your change before handing over (CPU only, takes a second):

```bash
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python h200/run_all.py --validate                 # strict check, all manifests
OKC_NOLOCK=1 dev/gpurun bash h200/go.sh 56 --reserve 3 --day saturday --dry-run              # the day's plan, all tracks
OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python h200/run_all.py --dry-run --budget 30m --plan-name saturday \
    --order h200/order_saturday.txt --track bf16 --caps +h200,+sglang,+ncu,+nsys,+nvcc     # your entries only
```

## Experiment dict

| key | meaning |
|---|---|
| `name` | unique; the track prefix is added if missing (`calib.x` -> `bf16.calib.x`) |
| `phase` | `P0` env, `P1` calibration, `P2` tournaments / sweeps, `P3` ncu / nsys, `P4` wildcards |
| `priority` | lower runs first inside a phase (keep 10-30 for "must run", 50+ for "if time allows") |
| `est_s` | estimated wall seconds on the H200 incl. imports / compile / prepare (drives the budget planner) |
| `timeout_s` | hard kill (default `max(3 * est_s, est_s + 180)`) |
| `cmd` | argv list or a string (run with `bash -c`); placeholders `{py} {repo} {h200} {out} {stamp} {results}` |
| `fn` | instead of `cmd`: a callable `fn(ctx) -> dict` (or `"module:function"`), run in its own subprocess; the dict becomes the metrics. `ctx` has `out, repo, h200, stamp, py, results` |
| `needs` | capabilities: `gpu`, `h200`, `sglang` (baseline runnable), `ncu` (counters readable), `nsys`, `nvcc`, `root`, `docker`, `clock_lock`. Unmet -> recorded as skipped (re-tried on resume) |
| `decides` | one line: which decision this result feeds (shows up in the plan and the report) |
| `parse` | optional regex (named groups) or `{metric: regex}` applied to stdout |
| `plans` | optional tuple of plan names (`"saturday"`, `"sunday"`, `"60"`, `"120"`): only in those plans (`go.sh --day D` passes `--plan-name D`; without `--day` the plan is `60` / `120` by minutes) |
| `enabled` | `False` keeps an entry in the file without running it |
| `env`, `cwd` | extra environment variables (placeholders allowed), working dir (default repo root) |
| `kind="tournament"` | see below |
| `_anything` | free-form keys starting with `_` are ignored by the runner (e.g. compress's `_rule`, `_day`) |

Metrics are parsed automatically from stdout lines `REPLICA_SUMMARY {json}` (judge_replica.py), `METRIC k=v ...`
and `METRICS_JSON {json}`. Print those from your own scripts to get numbers into results.jsonl and the report.
Exit code 3 = "tool missing / blocked" -> recorded as skipped, not failed.

## Helpers (`common.py`)

```python
from common import calib, replica, tournament, ncu, nsys, shell

replica("bf16", "sweep.splitk4", "h200/candidates/bf16/splitk4.py", "--no-tests --no-baseline --shapes 0,2,4",
        phase="P2", priority=40, est_s=90, decides="split-K 4 vs 2 on m1 shapes")
tournament("bf16", name="tournament_compress", candidates=["h200/candidates/bf16/compress_*.py"],
           incumbent="submission.py", args="--no-baseline --check all", priority=30)
ncu("bf16", "cand_compress_pooler1", "h200/candidates/bf16/compress_v1.py", index=2, kernel="czk|skinny",
    count=1, full_count=2, priority=30, est_s=180, graph_totals=False, decides="decode cost per weight vs DRAM time")
# ncu(..., kernel="X", fast_kernel=".*"): fast metrics on every kernel of the replay, --set full only on kernel "X"
shell("bf16", "lab_ws", ["{py}", "{repo}/dev/tough/ws_test.py", "--out", "{out}"], phase="P4", est_s=120)
```

Paths are repo-relative; a bare file name means the track's problem dir (`rel()` in common.py).

## Tournaments

`tournament(track, candidates=[globs], incumbent=file, args=...)` runs `judge_replica.py` once per file (incumbent
first, then candidates in file-name order: prefix names with `10_`, `20_` to control order), each in its own
subprocess, then writes `exp/<name>/ranking.{json,md}`:

- `speedup`: vs SGLang. With `--no-baseline` it uses the SGLang timings cached by this session's P1 calibration
  (unpaired) and falls back to the incumbent's okc profile numbers (`compare=`, "standin") for shapes not cached.
- `vs_incumbent`: load-weighted geo-mean of incumbent time / candidate time over the same shapes, same session
  (independent of SGLang): the main ranking key.
- duel: if the winner beats the incumbent by more than `duel_threshold` (1%), it is re-timed PAIRED against the
  incumbent (`judge_replica.py --vs`, same process, swapped order, the judge's paired-ratio statistics);
  `duel_est_s=` sets its estimate (default: one cached run + 60 s). The duel records `duel_ci` (judge-style, +-1.5%
  floor) and `duel_ci_raw` (unfloored bootstrap; `ci_raw_lo` in progress.log): "confirmed" in REPORT.md and every
  "CI low > 1.000" rule use the raw one, since the floored CI cannot confirm a gain below ~1.5%.
- `parse=` on a tournament applies to every file's run (e.g. moe's `fused=` prepare outcome).

Tournaments run partially when the phase budget runs out and continue on resume / in the leftover sweep;
finished candidates are never re-run. A tournament with no candidate files is skipped.

## Dropping speculative candidates

Put files into the track's candidate folder (see `h200/candidates/README.md`). They must be complete submission files
(first line `# okc: problem=...`), frozen (no tuning in `prepare` unless that is the experiment), and should pass the
track's local harness first. Compile-check Hopper-only code locally with `nvcc -arch=sm_90a` (CUDA 13.4).

## Judge replica options worth knowing (`h200/judge_replica.py --help`)

`--shapes 0,3` / `--shapes-re 'layer=router'` subset, `--shape 'm 48, layer o'` ad-hoc shape, `--nearby[-only]`,
`--reps N`, `--no-tests`, `--tests-only`, `--no-baseline` (cached SGLang), `--vs other.py` (paired A/B),
`--check all` (judge checks every repetition), `--fast-fields` (decode/prefill), `--kernels` (per-shape kernel
table like okc's profile), `--cold-cache` (judge-like compile time), `--flush-mb`, `--gate-us`.
