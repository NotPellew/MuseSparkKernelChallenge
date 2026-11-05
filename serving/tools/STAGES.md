# Serving patches: the staged check

The rule is in `AGENTS.md`, section "Serving patches". This file has the commands, the pass conditions and the limits.
Written 2026-11-05 about 23:30 UTC. MEASURED = a named record or command. CLAIMED = an estimate with its basis.

Which rules source wins: live `/rules#serving`, `llms.txt` news and `GET /api/v1/serving`, then
`serving/organizer_snapshot_20261105/`, then `serving/RULES.md` (older copy, still says 720 KB; the limit is 400 KB).

## Why

- M0d went through 13 review rounds (`serving/m0_20261103/REVIEW_*`) and passed an H200 qualification on synthetic
  weights, then was frozen on 2026-11-04. Nothing in that path could see a property of the real weights.
- The real-weight run that gave the result cost 14.4 GPU-min, about $0.54 (`dev/kb/serving.md`). M0d's self-test fell back to stock on
  9 of 32 sampled (layer, rank) items, from layers 1, 2, 31 and 59. No sampled layer had all 8 ranks fast. MEASURED.
- **The cause was mostly the test, not the kernel.** Real layers have one post-norm channel with a huge gain (14.875
  against a median of 0.805 on layer 1), so one legitimate one-step rounding difference can fail a single-row gate. The
  bounds had been set on board weights, which have no such channel. Stock fails the same gates (12 failures against
  M0d's 27, gate batch). There was no crash and no nonfinite output. `serving/m0_20261104_realprobe/DIAGNOSIS_fallback.md`.
- **It is not a clean bill of health.** The sealed gate verdict is DOES NOT SUPPORT, because 1 of 25 failures (L59.r2)
  is not a one-step flip; the later near-tie analysis is strong but not proof. Agreement with stock is still unmeasured.
- **What it would have cost:** about 18 % of layers with all 8 ranks fast, so a step gain of about 3-6 % instead of about
  20-30 % (CLAIMED, simulation in the diagnosis, section 4).

## The stages

A stage passes only on one recorded patch md5. Record each result in the patch's directory, in `STAGES.log`:
`STAGE <n> PASS|FAIL|WAIVED md5=<patch md5> <UTC> <evidence path>`.

| stage | where | who may start it | what only this stage can show |
|---|---|---|---|
| 1 local | this PC, CPU | anyone | the patch is legal, applies, and its code passes its own tests |
| 2 tiny | 2a this PC, 2b one H200 | 2b: Yannic's GO | the patched server loads, captures graphs and serves 220-token turns |
| 3 real weights | one H200 | Yannic's GO | what the code does on the real checkpoint's bytes |
| 4 `okc serve check` | judge's 8×H200 | Yannic's GO | real model, TP8 / EP8, drafter, tokens, agreement, TTFT at c=16 |

Stages 2b and 3 may share one VM session (one start). Tiny runs first, and the job stops there if it fails.

### Stage 1: local

```bash
md5sum <patch>
python3 -I serving/tools/check_patch.py --selftest    # last line: selftest: PASS
python3 -I serving/tools/check_patch.py <patch>       # result CLEAN, exit 0
bash <patch dir>/tests/make_tree.sh <empty dir> <patch>   # git apply --whitespace=error-all on a55ab7d5, exit 0
# then every offline test the patch has; for M0e, see <patch dir>/tests/ (each file's docstring has its command)
```

**Pass:** all of these on the exact file:
1. The live rules were re-read and match what `check_patch.py` enforces (`max_patch_bytes`, forbidden words, suffixes).
2. Self-test PASS, patch CLEAN, patch applies.
3. Every offline test of the patch exits 0. A test that did not run counts as failed. A scorer's fixtures must include
   runs that have to fail, not only happy paths (`dev/kb/serving.md`, M0e v1 review).
4. If the patch changes CUDA: host and device both compile for sm_90a with the judge's nvcc (`dev/tools/preflight.py`;
   cubin-only once missed a real bug), or a byte-identity proof such as M0e's `tests/prove_device_code.py` holds.

**`check_patch.py` cannot see:** precision, the 8 experts / window / norms, registered parameter names and shapes, and
whether maintainers could merge it. Those stay with the reviewers. Never run `okc serve diff` in `serving/sglang`: its
working tree holds an older overlay.

### Stage 2: tiny model

**2a, this PC:**
```bash
python3 serving/tools/tiny_muse/make_tiny.py --out <dir>
python3 serving/tools/tiny_muse/verify_tiny.py <dir>   # verify_tiny: PASS
```
Build it fresh: `~/tiny-muse` from 2026-10-27 fails `verify_tiny` (old `post_expert_norm` tensor name, MEASURED).

**2b, one H200, judge image.** Three servers, each started fresh: stock, stock again, patched.
```bash
MODEL=<dir> bash serving/tools/tiny_muse/launch_tiny.sh > server.log 2>&1 &     # healthy after more than 6 min on the H200
python3 -I serving/tools/tiny_muse/client.py --concurrency 1 --turns 3 --save-ids ids_c1.json
python3 -I serving/tools/tiny_muse/client.py --concurrency 4 --turns 3 --save-ids ids_c4.json
```
The patched arm runs the image's own package with the patch applied (`cp -r` it, `git apply`, `PYTHONPATH`; method of
`serving/rehearsal_2026-10-30/make_overlay.py`). `pip install -e` does not work: the Rust `.so` files live only in the
image's package. Compare two runs with:
```bash
python3 -I -c 'import json,sys; a,b=[json.load(open(p)) for p in sys.argv[1:3]]; k=sorted(set(a)|set(b)); same=sum(a.get(x) is not None and a.get(x)==b.get(x) for x in k); print(f"{same} of {len(k)} turns identical"); sys.exit(same!=len(k))' ids_a.json ids_b.json
```

**Pass:** all of these:
1. `client.py` exits 0 in every arm at both loads: "3 of 3" and "12 of 12" turns ok, 0 bad. That means every planned
   turn finished with exactly 220 tokens.
2. Layers on the stock path match stock as well as stock matches itself: patched-vs-stock identical turns are at least
   stock-vs-stock's (rule D5, `serving/rehearsal_2026-10-30/README.md`). Never compare against a bare bit-identity bar.
3. The patched log's per-rank summary states the fast and stock layer counts with reasons, and they are what the patch
   should do at TP1 / EP1. A layer on the fast path gives report-only agreement: random logits have tiny margins, so flips
   are overstated (same README, section 5).

**Does not show:** the real drafter (`launch_tiny.sh` has none; `make_shard.py`'s `shard2` has one, and needs `rehearse.py`
updated first, see Known gaps), verify shapes T = 8c, EP8, real weights, real agreement.

**This PC cannot do 2b** (MEASURED 2026-11-05, RTX 5070 Ti, judge image, `lmsysorg/sglang:dev-muse-spark-open`). Stock
SGLang loads tiny and dies in prefill graph capture: first out of memory at `--cuda-graph-max-bs-prefill` default, then
with a smaller pool on `norm_residual.cuh:729`, "Requested cluster size 16 exceeds this kernel/device limit 12". The
patched tree stops at the same line.

### Stage 3: real weights on one H200

A sealed job under `h200/spec/RUN_TEMPLATE.md`, with a fresh price and Yannic's GO. Base it on
`serving/m0_20261104_realprobe/` and `serving/m0e_20261105_v2/box/`. Keep their operator lessons: detached launcher,
incremental pulls, fetch retries before any VM stop.

**Pass:** all of these from a scorer that recomputes every expectation and trusts no producer's conclusion:
1. Verdict PASS, launcher exit 0, cleanup verified, every planned item present.
2. **No false fallback** on at least 20 held-out (layer, rank) items, including all 8 ranks of at least 2 layers and
   layers late in the model (gate and up scales differ up to 7.1x at layer 59). Held out means no bound, diagnosis or
   design choice has used those layers.
3. Every required planted defect is caught through the real path. No crash, nonfinite output or integrity stop.
4. The designed code path ran, checked per side (launch counts, library names). A recorded but unchecked path does not count.

**Read a pass correctly:** 0 failures in 20 bounds the per-item fallback rate only at 13.9 % (one-sided 95 %, independent
items), and at that rate about 30 % of layers have all 8 ranks fast. It is a smoke test, not a rate. M0d's 9 of 32 fails it.

**A failure goes to Yannic as written.** Never widen a bound, re-run or re-cut to turn it into a pass. A new rule means a
new prereg and a new run. Bit share against stock is report-only and not an agreement estimate (`PREREG_v3`).

**A patch with no self-test or fallback** records fallback as N/A and still has to run what it changed on real weights.

**Does not show:** exactly 220 tokens, token agreement, TTFT, TP8 / EP8 collectives, real activations. One GPU cannot run
the real model. Checks that need an H200 and are not in the job, such as M0e's `offline/qualify_offline.py`, are reported
as uncovered, not assumed.

### Stage 4: `okc serve check`

Re-read the live rules and news first. Reassert the md5, then run it once. Procedure and decision tree:
`serving/release_m0d_20261104/OPENING_CHECKLIST.md` sections 1-5 (its dates and M0d details are out of date).
```bash
okc serve check <patch> --no-wait
okc serve status <job> --wait --json     # save the raw JSON beside the patch
```

**Pass:** the service's own verdict on a c=16 run, and:
1. Every request returned exactly 220 tokens.
2. The service reports agreement with stock as passed. It is self-calibrated and has no published number, so we set no
   threshold of our own.
3. TTFT at most 2x stock's. Above that, the load cannot raise the score.
4. A clear speed gain, at least 5 % (the team's rule; stock's spread at c=16 was 0.68 %). Less means suspected fallback, and
   the patch does not go on to a scored run. More does not prove coverage: a rank can still be stock.

**The field names are unverified** (leads from the `okc` binary). Write the real schema here after the first check.

**Does not show:** c = 1, 4, 32, rare races, or which layers ran fast unless the result exposes logs.

No re-rolls of the same bytes. `okc serve submit` needs a stage 4 pass of the same md5, two reviews from different
vendors and Yannic's separate OK. Quota: 3 checks and 1 scored run a day, reset 00:00 UTC.

## Freeze, byte changes, waivers

- **Frozen** means packaged for stage 4. A sealed run packet pins bytes for one run and is not a freeze, so the sealing
  `RUN_TEMPLATE.md` requires does not conflict with running real weights first.
- **Run real weights early.** Harness reviews make a run safe to start; they are not evidence about the patch. Do not add
  review rounds on a patch that has not met real weights.
- **Any byte change restarts at stage 1.** One exception: a reviewed, deterministic finalizer that writes values from a
  stage 3 artifact and is proven to change nothing else (M0e's `tools/finalize_bounds.py`, `tests/test_finalizer.py`,
  `tests/prove_device_code.py`) keeps the stage 3 result, but stages 1 and 2 run again on the final bytes. Yannic confirmed
  this exception, 2026-11-05 about 23:50 UTC.
- **Only Yannic can waive a stage**, for one named md5. The result counts as a probe, not a pass, and cannot lead to a
  scored run. Record it in `STAGES.log` and here.

- **No H200** (the rule in `AGENTS.md`). Yannic records in `STAGES.log` that no H200 is available for one md5. Stages 2b and
  3 are then replaced by a CPU check: the patch's self-test statistics on real slices, with an FP32 emulation standing in
  for the kernel (`serving/m0_20261104_realprobe/diagnosis/`; about 2 GB of slices, deleted afterwards). **Pass:** no clean
  item fails a gate, including a late layer, and the required planted defects are caught. Stage 2a still runs. **It cannot
  show** anything about the sm_90a kernel or a live server, so stage 4 is then the first real run, and a stage 4 pass may lead
  to a scored run with Yannic's separate OK. The report names the replaced stages.

**Waivers:**

| md5 | what | Yannic | status |
|---|---|---|---|
| `d3dc7926` (frozen M0d) | one `okc serve check` at 2026-11-10T17:02Z as an agreement probe, despite failing stage 3; no retry | YES 2026-11-05T19:52Z, given before this rule | confirmed under this rule by Yannic, 2026-11-05 about 23:50 UTC |

## What already covers each stage

| stage | existing source | what the stage adds |
|---|---|---|
| 1 | `check_patch.py`, `tests/make_tree.sh`, `dev/tools/preflight.py`, patch `tests/` | one list, bound to the md5 |
| 2 | `tiny_muse/`, `PORT_PLAN_moe.md` §7 P2 and P5, rehearsal rules D4 and D5 | a client that fails closed; ids to compare |
| 3 | `RUN_TEMPLATE.md`, `m0_20261104_realprobe/`, `m0e_*/PREREG_m0e.md` | required before freeze, not optional |
| 4 | `OPENING_CHECKLIST.md`, `AGENTS.md` "a submit needs a passing check of the same md5" | the stage order in front of it |

This replaces the ladder in `PORT_PLAN_moe.md` §7, which has no real-weight rung, and the stages in `dev/kb/serving.md` §5.

## Known gaps (not closed by this rule)

- **H200 availability is thin** (Yannic, 2026-11-05 about 23:50 UTC: probably no H200 for the serving track, certainly no
  full server). He then said one single-H200 session of about 9-12 GPU-min for M0e can still be had (2026-11-06 CET). That
  is not a start GO: it still needs his GO, a fresh price and the review of the exact packet. Without that session M0e's
  small-build bounds stay unset, it admits no layer and it serves as stock. The live-server EP8 harness for M0e is not
  being built.
- **M0e cannot take the fast path on tiny, on any GPU.** MEASURED in the judge image against M0e v2 patch `6afbe2f6`:
  `_check_ep` refuses tiny ("32 global experts: the self-test needs experts outside the rank"), and until a
  stage 3 artifact sets them, the small-build bounds reject every layer. On a non-SM90 card the hook does not run at all.
  So stage 2 proves M0e's integration and stock path only, and M0e's first fast path in a live server is stage 4.
- **The first real 220-token, agreement and TTFT evidence is stage 4.** Yannic ruled out an 8×H200 rental on 2026-10-27,
  so only 3 checks a day stand in for it.
- **`rehearse.py` and `summarize.py` do not yet parse M0e's log.** `FAST_RE` expects `layout=`, which M0e no longer
  prints, and `n_fallback` also counts the summary line's "stock Marlin". They need an update before use with M0e.
- **`tiny_muse/H200_COMMANDS.md` is stale:** it runs `launch_tiny.sh` with `python`, and step 5 uses `pip install -e`.
