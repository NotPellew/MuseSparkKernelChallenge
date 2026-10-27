# Presubmit review — `muse_bf16_proj` r12a

**CLEAN**

`dev/r12/cand_r12_a.py`, md5 `fb695806`, 4808 lines. Judge check `a2299f3c4d3b4a3f`: passed,
9/9, speedup **1.39417** CI [1.37326, 1.41509], prepare 102.1 s. Board row
`dev/r11/cand_r11_b.py` (md5 `2543c8d7`) is 1.3665.

The change is exactly what it claims: two `LT_FROZEN` entries replaced, with a per-key
fallback to the r11 entry when the new blob is rejected or fails its check. Nothing else in
the file differs, and the only judge-visible difference is those two routes.

---

## Issues

### Blocking — none

### Low

**L1. The restore log line is printed even when the restore does not land.**
`cand_r12_a.py:4630-4633` prints `[r12] restored previous lt …` whenever
`_lt_apply_r12_base` *returns*, not when the previous algo actually installed. In fault
injection S6 (new algo fails validation **and** the previous build raises) the log says
`[r12] restored previous lt poo128 poo256` while the table is left on the pre-LT `cublas_t`
entries (`[lt-table]` correctly shows nothing for pooler). State is correct; only the
message is wrong, so a future judge log could read "restored" when it actually fell all the
way back. Cheap fix: print only the keys whose table entry now matches `R12_LT_PREV`.
Not a reason to hold the submission: this line never runs on the H200 path (both new algos
landed there) and on sm_120 it reads as "attempted", which is also what happened.

**L2. ~120 of the 214 added lines are unreachable in this file.**
`R12_QK = {}` and `R12_LIB = {}`, so `_r12_apply_lib`, `_r12_apply_qk`, `_r12_ref`,
`_r12_ok`, `_r12_poison_ok` and the `kernel_fn` wrapper (lines 4637-4808) never take their
bodies; the wrapper costs one `state.get("r12qk")` per timed call, host-side, so it is
outside the captured graph. `R12_WS_NEED = 33554432` equals the base `LT_WS_BYTES`, so
`if R12_WS_NEED > LT_WS_BYTES` (4610-4611) is dead too. No correctness risk — dead code,
no imports, no I/O — but the real delta for upstreaming is lines 4601-4635, and the quack
branch of `_r12_apply_qk` ships here without ever having run in this file.

### Informational

**I1. The submitted file does not poison-replay its LT entries.** Its self-check is
`_lt_err` (rel-L2 against FP64 within `max(5e-4, 1.25×F.linear)` plus bit-exact one-hot probe
rows), run twice per entry. The "the kernel really writes under graph replay" evidence is
(a) the H200 lab's `_r12_poison` before every `LABWIN` (0 `LABDROP` in the L2 log) and
(b) the judge's own output check on the timed replays, which passed. Pre-existing design for
every frozen LT entry; no action.

**I2. Probe rows are checked at rows 0, 5, 10 … on both sides.** `_synthetic_x` makes those
rows one-hot and `_lt_err` compares exactly those, while the judge's probe rows are a
different random subset (`PROBE_EVERY = 8`). For a single-nonzero row the product is one
scaled weight value, exact for both k1r0 and k4r2, and check A passed the judge's own probe
rows on the timed pooler shapes — so this is a latent weakness of the pre-existing check, not
of this delta.

**I3. The gain is small but repeatable: +1.2 % to +2.0 %.** Check A 1.39417
[1.37326, 1.41509] and check B (same scored route, `cand_r12_lab3.py`) 1.38394
[1.3632, 1.4047], against the board 1.36648 [1.34598, 1.38697]. A's interval is above the
board's point estimate, B's overlaps it; both runs are above the board. The gain comes from
2 of 30 scored rows (pooler m=128 −12 %, m=256 −17 %), so the rerun median should land
around 1.38. Worth submitting; do not expect much more than ~1.5 %.

**I4. An exception *inside* the restore pass aborts the rest of `_lt_post`.**
The base `_lt_apply` catches per-key exceptions, so the only escapes are the two statements
after its try (a `KeyError` on a missing table key) or a non-`Exception`. That path skips
`_lt_post`'s blob pruning, the `state["wt"]`/`lt_wt` cleanup and the warm-up loop, and
`_post_prepare_lt_base` prints `[lt] post FAILED`. The table stays consistent — a table
entry is only written after the key exists, so no `lt` choice can point at a missing blob —
but the un-warmed kernels could make the judge's first capture slow. Pre-existing in the
base file, and unreachable for these two keys (both are always in the table and the restore
only re-runs algos that worked in r11).

---

## Evidence

### (a) Exact delta

Literal diff (`diff -u dev/r11/cand_r11_b.py dev/r12/cand_r12_a.py`): one hunk,
`@@ -4592,3 +4592,217 @@`, **+214 lines, 0 deleted**, and `cand_r12_a.py` starts with the
exact bytes of `cand_r11_b.py` (byte-prefix check `csrc.startswith(bsrc)` is true). So
nothing above line 4592 changed, not even whitespace.

AST diff (`dev/research/r12a_review_work/ast_diff.py`): the base's 248 top-level nodes are `ast.dump`-identical
to the first 248 nodes of the candidate. 19 nodes are appended:

- values/state: `R12_LT`, `R12_QK`, `R12_LIB`, `R12_WS_NEED`, `R12_LT_PREV`, `LT_FROZEN`
  (rebound to the merge), the dead `if R12_WS_NEED > LT_WS_BYTES`, `_R12_QFN`
- functions: `_lt_apply` (rebound), `_r12_ref`, `_r12_ok`, `_r12_poison_ok`,
  `_r12_apply_lib`, `_r12_apply_qk`, `_post_prepare` (rebound), `kernel_fn` (rebound)
- aliases: `_lt_apply_r12_base`, `_post_prepare_r12_base`, `_kernel_fn_r12_base`

No imports anywhere in the tail; no `reference`, `subprocess`, `socket`, `urllib`, no file
or network access, no harness/frame access. Only `LT_FROZEN`, `_lt_apply`, `_post_prepare`
and `kernel_fn` are rebound.

Regenerated with the generator:

```
python3 -c "import mk_r12; t=open('profiles/cand_r12_lab2.9085c5444b1a463d.log').read();
            mk_r12.build(mk_r12.parse_wins(t), '/tmp/opencode/regen_cand_r12_a.py')"
→ fb695806 4808 lines wins 2 ; and the regenerated file is byte-identical to cand_r12_a.py
```

`mk_r12.py` asserts `BASE_MD5 == 2543c8d7…` (the board row), `ast.parse` passes, and the
tail is checked for `import reference` / `import subprocess` / `import socket` / `urllib`.
`parse_tz` finds no router store-kernel win, so the generator does not refuse to write.
`parse_wins` picks the highest-pct win per shape, which is the confirmed best
(pooler 256 14.66 %, pooler 128 10.56 %), matching `R12_LT`.

The delta itself (identical to what the generator emitted):

| key | new | previous |
|---|---|---|
| `('pooler',128)` | wt 1, `(66, 15, 1, 0, 1, 3, 35, 0, 5)` = `LTt:66/15/k1r0/s1c3/st35/cl5` | wt 1, `(66, 21, 4, 2, 0, 3, 35, 0, 5)` = `LTt:66/21/k4r2/s0c3/st35/cl5` |
| `('pooler',256)` | wt 1, `(66, 17, 1, 0, 0, 0, 35, 0, 5)` = `LTt:66/17/k1r0/s0c0/st35/cl5` | wt 0, `(66, 135, 1, 0, 0, 2, 35, 0, 7)` = `LT:66/135/k1r0/s0c2/st35/cl7` |

Note pooler 256 also changes weight layout, wt 0 → 1. `_lt_wmat` then uses
`state["lt_wt"]["pooler"]`, a transposed contiguous BF16 copy (same values, lossless); that
copy already existed for pooler 128, so nothing new is stored and `keep_t` in `_lt_post`
keeps it (`lw` includes pooler because its table entry now has wt=1).

### (b) Blob install and restore

**Install.** `LT_FROZEN` is merged at import (`4609`), `_lt_apply` is wrapped (`4613-4635`),
and `_post_prepare` (the last stage of the prepare chain) calls `_lt_post`, which creates
`state["lt"] = {"algos", "ws"}` and then calls the wrapped `_lt_apply`. The wrapper runs the
base apply, then for each `R12_LT` key tests *landed* as
`cur[0]=="lt" and cur[1][1]==wt and cur[1][2][3]==attrs` (`4620-4625`). Why that is the right
test: a base choice is `("lt", (m, wt, (layer, m, wt, attrs)))`, so `[1][1]` is wt and
`[1][2][3]` is the attribute tuple — precisely the algo identity, and `_fmt` prints it, so
the judge log's `[lt]` line is the same fingerprint.

**Restore.** If a key did not land and the key existed before (`R12_LT_PREV`, `4608`), the
base `_lt_apply` is re-run with `LT_FROZEN` temporarily holding only the missed keys →
the r11 blob is rebuilt, re-validated by the same `_lt_err`, and installed. `finally`
restores the full dict, so the module global is unchanged after prepare (no cross-call
state, no re-entrancy: `_lt_post` calls `_lt_apply` exactly once, and the restore calls the
captured base function directly).

**Every failure path, checked by fault injection** (`dev/research/r12a_review_work/fault_inject.py`):
the real extension is replaced by a fake whose
`lt_algo_build` always verifies and whose `lt_gemm` returns the exact BF16 reference, so the
new algos really install on this sm_120 box; each scenario then breaks one link. Every
scenario ends with "no `lt` table entry without a registered blob" and all of
`m = 128, 256, 96, 112, 127, 144, 192, 224` within the reference check:

| scenario | `[lt]` result | final pooler entries |
|---|---|---|
| S0 nothing broken | both new land | new / new |
| S1 new fails `_lt_err` | `kept cublas_t (INJECTED …)` | r11 prev / r11 prev |
| S2 new raises in `lt_gemm` | `kept cublas_t (RuntimeError …)` | r11 prev / r11 prev |
| S3 only poo256 new fails | poo128 new, poo256 kept | new / r11 prev (per-key independence) |
| S4 new and prev both fail | both kept | cublas_t / cublas_t |
| S5 prev build raises, new fine | both new land | new / new (restore never runs) |
| S6 new fails and prev build raises | both kept, restore cannot land | cublas_t / cublas_t |

S1/S2 show the r11 entries installed by the second pass
(`LTt:66/21/k4r2/s0c3/st35/cl5` and `LT:66/135/k1r0/s0c2/st35/cl7`) — exactly the r11 route.
S1/S2/S3 also show the failed new blobs pruned from `state["lt"]["algos"]` by `_lt_post`'s
`used` filter (final blob list `[(21,1),(28,1),(135,0)]`), so no leaked blobs.

**Half-installed state is impossible** in the sense that matters: the table is only rewritten
after `_lt_add` has registered the blob and `_lt_err` has passed, so a table `lt` entry can
never reference a missing blob (asserted after every scenario). A failed restore leaves the
pre-LT `cublas_t` entry, which is correct output at lower speed.

**Graph capture / workspace.** The runtime path is `_run` → `lt_gemm`, a single
`cublasLtMatmul` with a prebuilt 72-byte algo blob and `state["lt"]["ws"]`, a 32 MB tensor
allocated once in `_lt_post` and kept alive in `state` (unchanged: `R12_WS_NEED` equals the
base 32 MB, so the `if` at 4610 does nothing). `lt_gemm` checks
`ws.numel() >= blob.workspaceSize`; the LABWIN lines report workspace 0 for both new blobs
(split-K 1 needs no reduction workspace), so there is headroom, and an oversized need would
raise inside `_lt_err`'s try and be turned into a fallback. No host syncs and no
input-dependent branching in `kernel_fn`; the new entries are only reachable at exactly
m = 128 / 256 because `_run` requires `x.shape[0] == mm`.

**Nearby m.** `_r11_ours('pooler', m)` is only true for m ≤ 64 and the scored m, so
96 / 112 / 127 / 129 / 144 / 192 / 224 / 255 / 257 take `F.linear(x, W[:n])` and never even
reach the table; `_run`'s exact-m guard is a second line of defense. Measured locally: all of
those shapes report `ours=False`, `entry` = the untouched bucket, and output bit-identical to
`F.linear` (see (d)).

**Deterministic selection.** Two constant dicts, no timing, no autotune at runtime; the
generator froze the values from a log. Nothing is measured in prepare except the fixed
`_lt_err` checks.

### (c) Precision vs `reference.py`

The rules allow 1 % relative L2 for BF16 layers (5× per row), and probe rows within 1e-3
(exact here). Both new entries are BF16 weights → BF16 output with FP32 accumulation; k1r0
only drops the intermediate FP32 partial-sum buffer and the `splitKreduce` kernel, it does
not lower the accumulation precision. H200, same run, same fresh weights:

```
poo128: lt LTt:66/15/k1r0/s1c3/st35/cl5 err 2.1e-04 (F.linear 2.1e-04)
poo256: lt LTt:66/17/k1r0/s0c0/st35/cl5 err 2.1e-04 (F.linear 2.1e-04)
qkv128: lt LTt:66/28/k4r2/s0c0/st35/cl4 err 9.2e-05 (F.linear 1.4e-04)   <- unchanged
```

Both new algos are as accurate as SGLang's own `F.linear` on the same inputs — 47× inside the
1 % bound — and the probe rows were bit-exact (otherwise `_lt_err` would have returned
"probe rows" instead of an error). The r11 entry for pooler 128 was 1.1e-04; the new one is
2.1e-04, i.e. the split-K reduction was marginally *more* accurate in absolute terms, but at
parity with the baseline call, so this is not a precision regression against the spec. The
router (FP32, 1e-4 tolerance) and the unpooler's ≤ 8-token slice are untouched.

Judge-side confirmation: 9/9 tests and (per TASK.md) every timed call is checked against the
reference, so the scored pooler m=128/256 outputs were checked with the judge's own random
probe rows and passed.

### (d) Local run — RTX 5070 Ti, sm_120, everything through `dev/gpurun`

Candidate copied bit-for-bit to `/tmp/opencode/rev/cand_r12_a.py` (md5 `fb695806`) and the
board file to `…/cand_r11_b.py` (md5 `2543c8d7`); logs in
`dev/research/r12a_review_work/`.

Restore path, as designed for this GPU (every frozen LT blob is rejected):

```
[lt] poo128: rejected here; poo256: rejected here; qkv128: rejected here
[lt] poo128: rejected here; poo256: rejected here        <- second pass, qkv128 not retried
[r12] restored previous lt poo128 poo256
[lt-table] {}
[table+lt] … poo128:cublas_t; poo256:cublas_t …          <- identical to the r11 table
```

- `dev/r11/replay_r11.py --mock --force-frozen`: `frozen adopted 9/9`, `ALL OK` in 33 s,
  prepare 0.9 s. 165 shape/layer combinations, scored at 50 graph replays and nearby at 20,
  fresh inputs every replay (every third `dist="outliers"`), 256 MB cold-L2 flush each time,
  `reference.check_implementation` on every replay: **0 bad, 0 routing mismatches**.
- `dev/r5/gate_r5.py --mock`: 9/9 judge tests PASS, `nearby: 260 cases, 0 failed`,
  `graph: 0 failed`, `ALL OK`, prepare 1.0 s.
- Route equality (`dev/research/r12a_review_work/cmp_route.py`): after prepare, `state["table"]`
  (35 entries), `state["prec_alt"]` and `LT_FROZEN` are **identical** between r12a and r11b;
  `state["lt"]` is `None` in both. Over 125 shapes (5 layers ×
  1,2,3,7,8,9,15,16,17,31,32,33,48,64,96,112,127,128,129,144,192,224,255,256,257) **all 109
  non-router outputs are byte-identical** between the two files, including pooler
  96/112/127/128/129/144/192/224/255/256/257.
- The 16 router shapes (m ≥ 17) whose hashes differ are run-to-run nondeterminism, not the
  delta: running `cand_r11_b.py` twice differs on exactly the same 16 shapes (split-K
  atomics), and r12a vs r11b differs on exactly that set.
- Graph-replay timing, same harness, 20 reps with cold L2: median r12a/r11b ratio **1.001**
  over 125 shapes (min 0.962, max 1.053); pooler m=128 112.9 vs 114.5 µs, m=256 201.6 vs
  202.3 µs. On this GPU the change is behaviourally invisible, as expected.

### (e) Judge log — H200

`dev/r12/profiles/cand_r12_a.a2299f3c4d3b4a3f.log`:

```
line 18 [lt] poo128: lt LTt:66/15/k1r0/s1c3/st35/cl5 err 2.1e-04 (F.linear 2.1e-04);
            poo256: lt LTt:66/17/k1r0/s0c0/st35/cl5 err 2.1e-04 (F.linear 2.1e-04);
            qkv128: lt LTt:66/28/k4r2/s0c0/st35/cl4 err 9.2e-05 (F.linear 1.4e-04)
line 19 [lt-table] {('pooler',128): (1,(66,15,1,0,1,3,35,0,5)),
                    ('pooler',256): (1,(66,17,1,0,0,0,35,0,5)),
                    ('qkv_gate',128): (1,(66,28,4,2,0,0,35,0,4))}
line 20 [table+lt] … poo128:LTt:66/15/k1r0/s1c3/st35/cl5; poo256:LTt:66/17/k1r0/s0c0/st35/cl5; …
line 21 [r12] no override
```

So both new algos installed after passing `_lt_err` (rel-L2 and probe rows), the restore pass
never ran (no `restored` line), `R12_LIB`/`R12_QK` stayed empty, and qkv128 kept its r11
entry. No `FAILED`, no error line anywhere in the 22-line tail.

Comparing the final routing tables of the two judge runs: 35 entries each, and exactly two
differ — `poo128` and `poo256`. Everything else (qkv/o/unpooler/router at every bucket) is
byte-for-byte the same route as the board row, which is the "nothing else changes" claim
measured on the judge rather than on the diff. The same holds one stage earlier: the
`[prec]` line's 12 `layer:bucket:choice` decisions plus the `bad 0` counters are identical
between the two runs; only the reported error magnitudes differ (2.1e-04 vs 1.8e-04 etc.),
which is fresh random weights per run, not a routing change.

Expected kernels (`…a2299f3c4d3b4a3f.txt`), against the r11 run
(`dev/r11/profiles/cand_r11_b.22ea3f25cceb483b.txt`):

| | r11_b | r12_a |
|---|---|---|
| profile 22 pooler m=128 | `nvjet_sm90_tst_256x64_64x5_1x2_h_bz_splitK_NNT` 22.6 µs + `cublasLt::splitKreduce_kernel<32,16,…>` 3.3 µs = 25.9 µs | `nvjet_sm90_tst_64x64_64x13_1x2_h_bz_NNT` 20.4 µs, one kernel |
| profile 27 pooler m=256 | `nvjet_sm90_tst_80x128_64x8_4x2_h_bz_TNN` 30.2 µs | `nvjet_sm90_tst_64x128_64x8_1x2_v_bz_NNN` 25.6 µs, one kernel |

Both are consistent with the declared attributes: split-K 1 shows no reduction kernel and a
single launch; `cl5` is corroborated as cluster 1x2 by two independent configs (r11 pooler
128 `cl5` and the new pooler 256 `cl5` both print `_1x2_`, while r11 pooler 256 `cl7` prints
`_4x2_`); the layout prefix tracks wt (wt=1 → `N…`, wt=0 → `T…`), and the tile/stage counts
change with the new tile ids 15/17. (The driver's id→tile table is not public, so
"id 15 is 64x64" is inferred from the attrs + profile, not read directly.)

Score effect on the scored rows (`yours`, r11 → r12): pooler m=128 23.82 → 20.91 µs
(paired 1.083 → 1.206), pooler m=256 29.06 → 24.20 µs (1.077 → 1.260); every other row is
within its own noise (e.g. qkv 128 16.17 → 16.04, o 128 7.42 → 7.31, unpooler 128 19.18 →
18.93, router 128 7.32 → 7.37). Overall 1.36648 → 1.39417, `score_us` 3535.2 → 3465.0,
prepare 102.1 s (limit 300 s), status `ok`.

**Log ↔ file linkage.** The `[lt]`/`[lt-table]` attrs in the log are exactly the file's
`R12_LT`, a fingerprint only this file produces; the file's mtime (13:53 UTC) precedes the
run's first log line (14:05 UTC; log timestamps are UTC — check B was queued 14:21 UTC and
its log starts 14:22:22). I read the log as this file's run.

---

## Reproduce

The candidate was run from a scratch copy so the author's `profiles/` logs were not
overwritten; reproduce that first (`md5sum` must be `fb6958060bac55180b4e5bd698186ef2`):

```
mkdir -p /tmp/opencode/rev && cp dev/r12/cand_r12_a.py /tmp/opencode/rev/
```

Then, on the 5070 Ti box:

```
dev/gpurun .venv-judge/bin/python dev/r11/replay_r11.py /tmp/opencode/rev/cand_r12_a.py --mock --force-frozen
```
dev/gpurun .venv-judge/bin/python dev/r5/gate_r5.py      /tmp/opencode/rev/cand_r12_a.py --mock
dev/gpurun .venv-judge/bin/python dev/research/r12a_review_work/cmp_route.py /tmp/opencode/rev/cand_r12_a.py r12a
dev/gpurun .venv-judge/bin/python dev/research/r12a_review_work/fault_inject.py /tmp/opencode/rev/cand_r12_a.py
```

`cmp_route.py` prints the table, the LT state and per-shape output hashes for one candidate
(run it on both files and diff); `fault_inject.py` runs the S0-S6 scenarios above.
`ast_diff.py` (in the same directory) is the literal/AST delta check.

## Limits of this review

- No `okc` command was run and no existing source file was touched; the judge-side claims
  rest on the saved log/profile of `a2299f3c4d3b4a3f` plus the L2 lab log.
- There is no sm_90 GPU here, so the new blobs themselves could only be exercised through
  the fake-extension fault injection; their real H200 behaviour is evidenced by the judge
  log and the lab's confirmations (14.66 % / 10.56 % paired, poison-clean, `bad=0`,
  no `LABDROP`).
- The dead `_r12_apply_lib` / `_r12_apply_qk` paths were reviewed by reading only; they are
  unreachable with the frozen constants in this file.
