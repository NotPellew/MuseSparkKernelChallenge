FIX FIRST

# Independent Opus 5.5 re-check: M0e offline v2 H200 packet

**Review time:** MEASURED `2026-11-08 12:05:07 UTC` (`date -u` immediately before writing).

**Scope.** This reviews the sealed bytes of `serving/m0e_offline_20261108_v2/`. It is not a serving-stage verdict and not a patch-quality verdict.

**What was not used:** no GPU, VM, vmctl, okc, Docker, network, weight fetch, Git mutation or messages to other threads.

**How it ran.** Every script ran on a copy of the packet and its pinned inputs, in managed session `20261108T113526-m0e-offline-v2-opus-review-d2d3e6bf45e1`. Reproduction scripts and outputs are in:

`/home/yannic/.local/state/dev-job/jobs/20261108T113526-m0e-offline-v2-opus-review-d2d3e6bf45e1/artifacts/` (my scripts are under `opus/`)

Only this file was added to the packet.

## Blocking finding

### 1. The decode known answers still contain zero-versus-zero tokens; Kimi's finding 4 is closed for codes, not for answers

**Where:**

- construction: `qualify_offline.py:97-100` (`ka_code`) and `:116-127`;
- scorer: `summary.py:104-105`, where only `nz > 0` is required per (family, T) row;
- claims: `PREREG.md:32`, `REPORT.md:32`, `REPORT.md:36-40`;
- the packet's own standard: `REPORT_v1.md:20` ("a zero-vs-zero result is vacuous");
- fixtures that check codes only: `tests/fix_round.py:52-58` and `tests/deadline_fixtures.py:62-64`.

**What v2 fixed.** Every gate, up and down row now has a nonzero-magnitude code. Codes 0 and 8 are excluded, and each GEMM output receives exactly one product.

**What remains.** Kimi's finding 4 objected to complete token cases whose expected output is zero, because the aggregate `nonzero_elements > 0` gate cannot see them. That class is still present. Two causes produce it:

- **Stock's first rounding flushes small GEMM2 results.** The comparison model is `m0_box.ref_reference(..., stock_first=True)`. It rounds GEMM accumulators below 2^-7 onto a 2^-14 grid (`serving/m0_20261103/box/m0_box.py:733-744`). In the LUT/PRMT families, products of small block scales leave |GEMM2 acc| between 1e-7 and 2.4e-5. That is below 2^-15, so the result rounds to exactly 0.
- **SiLU underflows on large negative gates.** In the SC6 family the block scales are 2 to 448. A negative gate code then drives SiLU to (nearly) 0, so the whole token output is 0. All 30 SC6 zero tokens have negative gate codes.

**MEASURED reproduction (CPU, `opus/ka_sim.py`, `opus/ka_sim.json`).**

Method:

- The construction is replicated exactly: the same CPU generator draws and order as `synthetic_layer`, the same forced endpoints, `ka_code` taken verbatim from the sealed source via AST, and the same `x`, `ids` and `tw`.
- It is fed to the packet's pinned independent reference, in FP64 with `stock_first=True`. This is the same call the scorer's `differing_elements` compares against.

Results:

| family | T32: tokens whose whole known answer is 0 | T64: tokens whose whole known answer is 0 |
|---|---|---|
| lut | 3/32 `[0,18,28]` | 6/64 |
| prmt | 2/32 `[0,21]` | 3/64 |
| prmt_sc6 | 10/32 | 20/64 |

- **Total: 44 of 288 token cases are zero-versus-zero.** In SC6, the family the real weights use most, the share is 30 of 96.
- The "one product per GEMM" property holds: the maximum is 1 product per GEMM1 and GEMM2 output in every case, and the gate and up outputs each have exactly 1 product at the hot column.
- For comparison, the v1 construction gives 65/288 zero tokens on the same replication (`opus/ka_variants.json`). v2 reduced the vacuous cases but did not remove them.

**Why the scorer passes it (MEASURED, `opus/scorer_probes.json`):** I set `nonzero_elements=1` on all six rows and kept `differing_elements=0`. `judge('decode-ka')` returned **PASS**. For these tokens, `diff == 0` only shows that the kernel reproduces the flush (and, in SC6, the gate sign). It says nothing about the decoded magnitudes of the gate, up or down codes, or of their scales.

**Smallest fix.** Keep every bound and comparator unchanged, and do three things:

1. **Change the construction so every one-hot token has a nonzero known answer.** One verified example (`opus/ka_variants.json`, variant `cand_pos_gate_upper_half_hot_scales`: **0/288 zero tokens**):
   - gate rows cycle only the positive codes 1..7;
   - up and down rows keep the full signed cycle (1..7, 9..15), so negative decode stays covered through GEMM1's up rows and through GEMM2;
   - the block-scale bytes that the one-hot columns read are moved into the upper half of each family's byte range;
   - the forced family endpoint bytes go into blocks that no token reads. Today flat index 0 is token 0's own gate block, which is why token 0 is zero in LUT and PRMT.
2. **Add a CPU fixture** that runs this exact construction through the pinned `m0_box.ref_reference` and asserts T nonzero tokens in all six cases. It must fail first on v2, which has 44 zero tokens.
3. **Tighten `summary.py:105` from `nz > 0` to `nz == t`.** Each token's answer is exactly one element. Since `diff == 0` is also required, this is equivalent to "every token's known answer is nonzero".

This needs a new seal and a re-review.

## Kimi's five v1 findings on v2

| # | status on v2 | evidence |
|---|---|---|
| 1 all-empty widths/handoffs | **closed** | Kimi's `adversarial.py`, unmodified (md5 `784161ad…`, identical to the copy in `tests/review_reproductions/`), on the v2 copy: `widths_all_empty`, `handoffs_all_empty` → INCOMPLETE; full CLI → rc 3, INCOMPLETE. On the v1 copy it still gives PASS, rc 0 (`kimi_repro/adversarial_*.json`). `summary.py:82` derives `T-((T+3)//4)` and checks `all_empty == (T==1)`; this matches `mixed_batch` in `patch.diff:4694-4720` (token i has i%4 local routes). |
| 2 numeric plus witness | **closed** | `mixed_numeric_and_witness` → INCOMPLETE; exclusivity is enforced at `summary.py:141-142`. My extra probes: both null → INCOMPLETE; witness not on the allow-list → INCOMPLETE; equal to the bound → caught; just below the bound → FAIL. |
| 3 impossible counts | **closed** | `decode_impossible_nonzero_count` and `global_impossible_scale_count` → INCOMPLETE. Every count is bounded by its physical inventory (`summary.py:85,102-104,115-121`). |
| 4 zero-product known answers | **closed for codes; NOT closed for answers** | Blocking finding 1. |
| 5 commands past S+1800 | **closed** | Kimi's `stop_boundary.py` cannot run on v2 (its fake lacks `SP.command_timeout`). My adaptation (`opus/stop_boundary_v2.py`) uses the real `stop_plan`, the real AST-extracted `cleanup/cmd/utc/event/mark`, the real `bounded.run`, a real wall clock and `sleep 100` stand-ins. Entries at S+1795/1799/1799.5/1800/1801 in both UNKNOWN and STOPPED: **no process started at or after S+1800**. One clipped command was reaped at S+1800.006. Every later `date`, timer and disarm call was refused before any process was created. |

## Requested checks

1. **Seals (MEASURED).**
   - v2 matches the brief: PREREG `2d62e841…`, PINS `2464ac37…`, MD5SUMS `4597b66e…`, patch `6afbe2f6…`.
   - **49/49** PINS rows verify from the repo root and **86/86** MD5SUMS rows from inside the directory. MD5SUMS lists exactly the 86 files present (excluding itself and SEAL.json).
   - v1: SEAL.json values match, and its MD5SUMS and PINS verify.
   - The same checks pass again on my scratch copy.
2. **New fail-open paths in the fixes.**
   - None found in the scorer. Sol's sweep reproduced **1100/1100** on v2 and 1035/1100 on v1.
   - **32 extra probes** of my own (`opus/scorer_probes.py`) covered:
     - vacuous all-empty rows and contradictory flags;
     - out-of-domain counts, bool/float `T` and `sc6`;
     - extra or unknown fields, missing `excess`, nested duplicate keys;
     - PASS with rc 1;
     - a valid FAIL beside a malformed check (FAIL keeps precedence);
     - malformed warm and cleanup records.

     31 matched the PREREG. The exception is a robustness note (N4), not a PASS. Missing exit evidence no longer masks a FAIL: Kimi's `valid_fail_plus_missing_own_rc` now gives FAIL, rc 1.
   - The operator gained one new coupling (N1).
3. **Deadlines.**
   - Enforced in code for every session command, the fuse and the post-watch commands. Measured as above.
   - Box side:
     - the work stops at S+1380 (TERM), with KILL following at S+1425;
     - a detached watchdog removes the container at S+1380;
     - the fetch is killed at the work end;
     - the guard expires and the host sampler stops at S+1500;
     - the VM stop comes after these.
   - Residual gap: N2 (an escaped descendant can hold `bounded.run` past its deadline).
4. **Known answers.** One product per GEMM: yes. Codes are nonzero, and both zero encodings (0 and 8) are excluded: yes (MEASURED). Every answer nonzero: **no**, see finding 1.
5. **Device identity (MEASURED).**
   - I extracted the 11 `muse_spark_wgs/` files from `patch.diff` (`git apply --include`). They match the box overlay pins in `m0e_20261105_v4/manifest/tree_m0e.md5` (11/11).
   - The pinned v4 `prove_device_code.py` then gave **IDENTICAL**: CUDA and C++ text, CUDA SHA256 `2db4a3d2…`, child source, and for lut, prmt and prmt_sc6 × {main, small}: equal defines, equal `load_inline` keyword arguments and equal PDL.
   - The scorer's `library_names` and `expected_defines` equal the proof's names and defines for all three families (`opus/device_code_proof_opus.json`).
   - This proves identity of source and build inputs, not of SASS.
6. **Operator and idle guard.**
   - **HOLD_START:** copied first (`session.py:191`), renamed only just before the start (`:235`), restored byte for byte by the cleanup (`:151-154`) and by the fuse (`emergency_stop.py:12-13`).
   - **Fuse:** armed and read back before the start (`:229-233`).
   - **One start:** a single `must('start')` (`:237`). Hourly spacing is asserted (`:207`) and also enforced in `vmctl.sh`.
   - **Price gate:** `:216-223`, MEASURED on the AST-extracted expression. 2.99 passes; 3, 3.00, 3.0001, NaN, Infinity, negative values, EUR and a wrong unit are refused.
   - **Fetch before stop:** in both normal and exceptional cleanup (`:141-150`).

   Sibling idle-guard holes, MEASURED on copies (`opus/idle_holes.json`, `opus/idle_fifo_term.json`):
   - **Sibling hole 1 (OWNER symlinked to /dev/null):** refused before the flag is touched (`idle_guard.sh:37`), start rc 1, nothing left behind. There is still no read-back of the owner id; see N3.
   - **Sibling hole 2 (a partial rollback kills the releaser):** absent. This guard has no code path that kills the expiry releaser. With an injected `rm` that keeps STATE but removes OWNER, the rollback still removes FLAG, and only an inert STATE record remains.
   - **Missing pid file** (pid file is a directory): start returns 0 and leaves no pid file (`:57` is unchecked). Even so, nothing is stranded, with or without the operator's release.
7. **Real weights (MEASURED source and plan audit).**
   - **Plan:** 14 ranges, total 1,811,961,856 B. Each range lies inside its file and has length = shape × dtype. Each file's official `lfs_oid` is 64-hex. `manifest_md5` equals the md5 of the pinned manifest. The IDs are exactly the 14 that `real_items.py` loads.
   - **Tokenless:** `hfrange.py` sends only User-Agent, Accept-Encoding and Range headers (`:202,267`). The preflight refuses the run if an HF token variable or token file is present (`remote_preflight.sh:7-28`).
   - **Kept out of results and git:** `.part` and `.bin` files live in `/var/tmp/m0e_offline_*` scratch. The results transfer filters by suffix and caps file size at 200 MB. `.gitignore` covers `*.bin` and `*.safetensors`.
   - No bytes were fetched.
8. **Fail-first (MEASURED).**
   - The v2 suites pass **67/67** (25 + 5 + 3 + 6 + 7 + 9 + 12).
   - On old code: `fix_round.py` on the v1 copy fails 9 of 12; `fixtures.py` on the deliberately broken baseline scorer gives 21 failures and 1 error; `idle_fixtures.py` on the v4 guard fails 1 test.
   - Gap: no fixture fails on the current zero-answer construction (finding 1).

Also held: RUN_TEMPLATE item 11 (no bit-identity gates where order is not deterministic). The decode-KA bit comparison is sound because each output element has one product and each token one local route. Note that the zero-answer tokens additionally expose the PREREG's acknowledged +0/−0 risk.

## Notes (not blocking)

- **N1. New in v2: the fuse's stop depends on restoring HOLD_START first** (`emergency_stop.py:12-13`).
  - **MEASURED:** with the `h200/` directory not writable, `execute()` raised PermissionError and ran no fetch, stop or status.
  - v1's shell fuse kept going after a failed `cp`. The session's own restore at `session.py:151-154` also precedes its stop sequence, so the two stop paths now share one point of failure.
  - The trigger is implausible: `h200/` had to be writable at S for the rename, there is 246 GB free, and HOLD_START is empty.
  - Cheap fix: wrap the restore in try/except, log the failure, and always run fetch, stop and status.
- **N2. `bounded.py:24` calls `communicate()` without a timeout after `killpg`.**
  - **MEASURED:** a descendant that escapes the group with `setsid` and keeps stdout open held a 2 s deadline for 8 s.
  - No configured command is known to do this: there is no ControlMaster or ControlPersist in `~/.ssh/config`, and OpenSSH is 10.2.
  - Fix: `communicate(timeout=1)`, then close the pipes.
- **N3. The idle guard does not read back OWNER, and does not refuse non-regular files** (`idle_guard.sh:37,45`).
  - **MEASURED:** with OWNER as a FIFO, acquisition blocks.
  - Under the production group TERM (`detached.sh`'s timeout) the EXIT-trap rollback leaves no flag. Only a KILL-only exit strands FLAG and STATE.
  - Someone would have to plant the FIFO deliberately.
  - For parity with the sibling fix: add `[[ ! -e $OWNER || -f $OWNER ]]` and an owner-id read-back, and check the pid-file write at `:57`.
- **N4. An out-of-range float literal crashes the summary writer.**
  - **MEASURED:** `1e999` parses to inf. `judge` handles it, but `summary.py:214` (`allow_nan=False`) then raises, so there is no `summary.json` and the exit code is 1, the same code as FAIL.
  - The producer cannot emit such a literal (`qualify_offline.py:276` uses `allow_nan=False`).
  - Fix: write `numbers_and_records` only for parsed finite data, and give crashes their own exit code.
- **N5. The results safety check can trip on transient `.tmp` files (inherited; CLAIMED low probability).**
  - `session.py:77` asserts allowed suffixes on every file. `qualify_offline.py:276` (`<check>.tmp`) and hfrange's `fetch_state.tmp` (rewritten every 2 s during the fetch) briefly create `.tmp` files.
  - A collision raises out of an incremental pull, aborts the session and stops the VM mid-run. This is fail-safe for billing but wastes the run.
  - A stale `.tmp` left by a KILL would also block the final fetch.
  - Fix: tolerate or ignore `*.tmp` in the safety script.
- **N6. Within one check, a malformed row turns the whole check INCOMPLETE,** which hides a valid FAIL in another row of the same check. This is not fail-open. At the overall level, FAIL keeps precedence (MEASURED).
- **N7. Preconditions, not defects.**
  - `owner_go` and `numerics_only_confirmed` default to false. This start is separate from Yannic's 11-08 v5 GO and needs its own GO and owner confirmation of the numerics-only basis (PREREG:88-95,117-123).
  - RUN_TEMPLATE item 14 asks for a KernelLab review before release.
  - The fuse readback `NextElapseUSecRealtime` is still not compared against the requested deadline (Kimi's note; unchanged).

## Not verified

- No H200 output, timing, memory peak or mutant sensitivity.
- Whether the kernel writes +0 rather than −0 on the zero tokens.
- That my CPU replication equals the producer's GPU tensors bit for bit. This is CLAIMED: same CPU generator and same operations, but GPU FP64 `exp` could differ in the last place; the zero decisions have large margins.
- Real box behaviour: live SSH, systemd timer firing, nebius stop latency, the idle-check script on the VM, public-range reachability.
- The 20 GPU-min estimate remains CLAIMED.
- I did not review the patch's kernel code.
