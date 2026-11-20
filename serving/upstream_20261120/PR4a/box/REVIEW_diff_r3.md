# PR 4a · Narrow diff check (round 3), H200 packet 545b3846… / box 440c494a…

Reviewer: Claude Sonnet 5.5 (not the builder; builder is GPT). Read-only except this file. No git write, no VM,
no `okc`, no secret read. Run: `box/local_checks.py` (offline fixture, stub docker/sudo/nvidia-smi) and two
pure-Python scorer reads, on CPU. Baseline: commit `317a80537` (old seals 7c9aae34… / e1988918…, both re-hashed
from `git show` and confirmed).

## Verdict: CLEAR TO START

No blocking item under (a) false or wrong-evidence verdict, (b) cap or failed stop, (c) VM left running, or
(d) secret. The packet differs from the reviewed one only in the lines `FIX_r2.md` lists.

## Fable's list

| # | Item | Result |
|---|---|---|
| 1 | `git diff 317a80537 -- h200 box` touches only the allowed files | **PASS.** 8 files: `h200/score.py` (only `calls_per_graph`, `score.py:38-41`), `h200/PREREG.md` (only the T8 text, lines 45-56), `box/local_score_check.py` (+5 lines, 142-147), `h200/MD5SUMS`, `box/SEALED.md5`, `box/queue.txt`, `box/local_checks.log`, and the already committed `box/REVIEW_harness_opus_r2.md` (new file, 123 lines). Every other file under `h200/` and `box/` (release.py, host_entry.sh, external_stop.sh, queue_guard.sh, config.sh, container.sh, request.spec, seal_check.sh, stage.sh, unpack.sh, make_seal.sh, queue.template, README.md, requirements.txt, local_checks.py, bench.py, parity.py, run.sh, pins.sh) is byte-identical to `317a80537`. Working tree equals HEAD (`git status` empty for PR4a). |
| 2 | 4 of 36 `SEALED.md5` members differ; 2 of 6 `MD5SUMS` members differ; `md5sum -c` passes; queue.txt = template + seal | **PASS.** `SEALED.md5` md5 = `440c494a941a07833909954754ad75f0`; `h200/MD5SUMS` md5 = `545b3846096a5018ebdcd0ff81af7736`. Manifest diff: exactly `local_score_check.py`, `h200/MD5SUMS`, `h200/PREREG.md`, `h200/score.py` (36 lines; wheels, stage/sglang.pack, stage/shallow, G patch and p4_validity.py unchanged). `md5sum -c box/SEALED.md5` from the repo root: all 36 OK. `md5sum -c h200/MD5SUMS`: 6 OK. `sed s/@SEAL@/440c494a…/ queue.template \| cmp - queue.txt` is identical; the queue row has one line, `#HOLD`, 115m, guard arg `440c494a…`. |
| 3 | `calls_per_graph` prints 10 / 2 / 1 | **PASS.** `{'1': 10, '8': 2, '32': 1, '128': 1, '256': 1, '1024': 1, '8192': 1, '16384': 1, '128-random': 1}`. |
| 4 | Fresh `local_checks.py` exits 0 with the two new assertions | **PASS.** Exit 0 in 44 s from the repo root. It executes `local_score_check.py` (the new loop and `table["8"]["calls_per_graph"] == 2` at lines 142-147 run inside `main`), `host_entry.sh 440c494a… --check`, the source unpack/archive check, `release.py --check`, the bare-release refusal (1), the four host/guard cases (valid 0/0; setup_failure, interrupted, body_timeout 3/3; duplicate 3) and the price fixture. Temp `.check.*` dirs were removed; no tracked file changed. |

## Static working-set check (my own run)

Using the new `score.py`: working set = `min(T × calls_per_graph, 32) × EXPERT_BYTES` against 4 × 62,914,560 B.

| Case | Bytes | × L2 | ≥ 4 × L2 |
|---|---|---|---|
| 1 | 283,115,520 | 4.50 | yes |
| 8 | 452,984,832 | 7.20 | yes |
| 32, 128, 256, 1024, 8192, 16384 | 905,969,664 | 14.40 | yes |

The same expression on the OLD `score.py` from `317a80537` fails only at case 8 (226,492,416 B, 3.60 × L2),
as Opus found. So the new assertion would have caught the round-2 defect, and it passes on the new packet.

## Other cross-checks (T8 path end to end)

- `bench.py` is unchanged and takes its call count from `score.calls_per_graph` (`bench.py:12, 178`). The
  replay count `200 // len(batches)` gives 100 for T8 (`bench.py:293`), as PREREG now says. `timing()` divides
  by `replays × calls`.
- The scorer's own count checks follow the setting: `unique_experts == min(tokens × calls, 32)` = 16 at T8,
  `local_routes == tokens × calls` = 16 (`score.py:97-99`). Sample rows: `min(16, 8)` = 8 in both bench
  (`bench.py:304-306`, `linspace` over 16 rows capped at 8) and the scorer (`score.py:109`). Trace launches
  `3 × calls` follow (`score.py:409`).
- The T8 routing (`row × 5 + offset` mod 32, offsets 0 and 1) gives experts {0, 3, 5, 10, 15, 20, 25, 30} and
  {1, 4, 6, 11, 16, 21, 26, 31}: 16 distinct, which matches Fable's list.
- The cap, stop and fuse paths (`config.sh`, `release.py`, `host_entry.sh`, `external_stop.sh`,
  `queue_guard.sh`) are byte-identical to the round-2 reviewed bytes, so the round-2 findings on them
  (CLEAR) carry over.

## Notes (not blocking)

1. `h200/PREREG.md:1` still reads "fix round 1". It is sealed, so leave it; fix in the next version.
2. `128-random` is outside the static check (it covers the eight `SHAPES` only). The in-run guard
   (`bench.py:182-186`) covers it when the run starts, and Fable marked its pass CLAIMED (needs 9 of 32 local
   experts; about 31 expected). If it failed, the warm arm would stop, not give a false verdict, so this is
   not a blocker; the 120-minute cap and the stop path are unchanged.
3. The `L2_cache_size` property read happens for the first time on the H200 (CLAIMED by Fable, torch API checked
   in the pinned image). The assertion fails closed.
4. `PR_BODY_draft.md` was edited as agreed (lines 30-36, 55-57); it is not sealed and not in either manifest.
5. `local_checks.py` prints "mkdir … claim: File exists" in the duplicate-entry case. This is the expected
   refusal path (duplicate returns 3), not an error.
6. `box/.stage.r0` is an unsealed leftover directory (mode 700) beside `box/stage`; it is not in any manifest or
   queue row. No effect on the seal.
7. T8 now has half a graph launch in each call (two calls per graph), as Fable noted; state calls per graph for
   T1 and T8 in the PR timing table.
