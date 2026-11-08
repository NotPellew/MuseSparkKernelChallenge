FIX FIRST

# Independent Opus 5.5 re-check: M0e offline v4 H200 packet

**Review time:** MEASURED `2026-11-08 15:27:00 UTC` (`date -u` immediately before writing).

**Scope.** The sealed bytes of `serving/m0e_offline_20261108_v4/`, the v3 → v4 diff, and a fresh independent check of decode-ka. This is not a serving-stage verdict and not a patch-quality verdict. The builder is Sol; this is the cross-vendor check.

**What was not used:** no GPU (every run had `CUDA_VISIBLE_DEVICES=` empty), VM, vmctl, okc, Docker, network, weight fetch, git mutation or messages to other threads. Only this file was added to the packet.

**How it ran.** Every script ran on copies of the repository subset in managed sessions:

- `20261108T143119-m0e-offline-v4-opus-review-c3c265524e71`: my replica (`ka_v4_review.py`), and the packet's own suites on a copy (`suites/`);
- `20261108T144357-m0e-offline-v4-opus-probes-76ac64699ee8`: the history of kernel rounding risk (`ka_risk_history.py`), and the sealed `check_decode_ka` body run on CPU (`ka_v4_runtime_record.py`);
- `20261108T144921-m0e-v4-opus-sessiondiff-repro2-b50ae0e848ff`: the runbook reproduction for finding 1.

Scripts and outputs are under `/home/yannic/.local/state/dev-job/jobs/<id>/artifacts/opus/` (the third session's under `artifacts/`).

## Verdict in one paragraph

The decode-ka construction is sound. I rebuilt it independently, and it is the same as the producer's bit for bit, in the tensors, the chosen inputs and the answers. Every one of the 288 tokens reacts to all 11 standard faults, in every family and at both widths. Each answer is one product per GEMM output, never saturated and never on the stock subnormal grid. All of LUT's subnormal bytes 0x01..0x07 are read with products whose errors show. The inputs up to 2^19 stay inside the kernel's real limits. Under the documented CUDA error bounds of `__expf`, `__fdividef` and `rsqrtf`, I found no token where a correct kernel could produce a different final BF16 answer. That holds given an exact `MUFU.RCP(1.0)`, the same assumption v2 and v3 already made. The suites, the sweep, the fail-first runs on v2/v3, the seals v1..v4 and the device proof all reproduce. **The one blocking finding is operational:** the packet's only written preparation step prepares and launches the **v3** packet.

## Blocking findings

### 1. The packet's only operator runbook still prepares and launches the v3 packet

**Where:**

- `box/operator/SESSION_DIFF.md:20`: `python3 -B serving/m0e_offline_20261108_v3/tools/prepare_operator.py h200/results/m0e_ops_<UTCSTAMP>`;
- also `:1` ("Offline v3 operator changes") and `:5` ("Runtime paths point only at this v3 packet").
- The file is byte-identical to `serving/m0e_offline_20261108_v3/box/operator/SESSION_DIFF.md` (`cmp`). It is sealed in MD5SUMS (`a6f96e15…`).
- In v1, v2 and v3 this line named each packet's own helper. v4 is the first version where it points backwards.
- REPORT.md and PREREG.md give no preparation command of their own, so this is the only written runbook. The correct helper, `tools/prepare_operator.py:13-14`, pins v4.

**Why it blocks.** An operator who follows the runbook prepares the v3 operator directory. Nothing mechanical refuses it:

- v3's `check_pins.sh` checks v3's own seals and prints `ALL_PINS_VERIFIED`;
- v3's `session.py` launches `serving/m0e_offline_20261108_v3/box/detached.sh`;
- the sync list contains no v4 file.

The one separate start that Yannic's GO allows would then run the packet Opus marked FIX FIRST. Its decode-ka is vacuous in SC6 (every answer ±8.0) and has no subnormal coverage, and its summary would still say decode-ka PASS. This packet is meant to run without another human look.

**Reproduction (MEASURED, on a copy, session `…repro2-b50ae0e848ff`).** I took line 20 verbatim. The only change was an absolute output path, because the relative one raises in `relative_to`; see note N-g. Result:

- `check_pins.sh` checks `7e3cc817… serving/m0e_offline_20261108_v3/PREREG.md`, `44fbf4db… PINS.md5` and `0c1d7bcb… MD5SUMS`;
- it prints `ALL_PINS_VERIFIED`, rc 0;
- the generated `session.py` launches `m0e_offline_20261108_v3/box/detached.sh`;
- `sync_files.txt` contains 0 paths under `m0e_offline_20261108_v4/`.

The evidence is in that session's `artifacts/output.log`. dev-job lists the session as "failed" only because my script's last `grep -c` found 0 matches and exited 1 under `set -e`, after the evidence above was printed.

**Smallest fix (no change to the sealed bytes).** DECISIONS.log is T3's, outside the seal by design. T3 records two things there:

1. `box/operator/SESSION_DIFF.md` is stale. The preparation command is `python3 -B serving/m0e_offline_20261108_v4/tools/prepare_operator.py "$PWD/h200/results/m0e_ops_<UTCSTAMP>"`.
2. Before `owner_go` is set, the operator checks the generated `check_pins.sh`. It must name `serving/m0e_offline_20261108_v4/` with PREREG `e69a21ad…`, PINS `a6b49790…` and MD5SUMS `b44ad8b5…`, and print `ALL_PINS_VERIFIED`.

With that entry, the rest of this review finds nothing else to fix. If a new version is ever sealed for another reason, also correct `SESSION_DIFF.md:1,5,20`.

## The requested checks

### 1. decode-ka rebuilt independently on CPU (MEASURED, `ka_v4_review.py` / `.json` / `.log`)

My own code covers the synthetic generator, the code layout, the endpoint writes in block 255, the input selection from PREREG's rule text, the scalar chain and the mutants. It does not use `ka_math.py` or the packet's tests.

**Construction against the producer:**

- the producer's tensors and inputs come from the sealed `qualify_offline.py` via AST, with its own `decode_magnitudes` run on CPU;
- layer tensors and norm gain are identical in all 3 families;
- my selected exponents equal the producer's on all 288 tokens;
- my chain equals the complete pinned `m0_box.ref_reference(..., float64, stock_first=True)` (md5 `65a867d7…`) **bit for bit on every element of all 6 cases**.

**Standard 11 faults, my implementation:** every count equals T in every case.

| family | T32: tokens reacting, min over the 11 faults | T64 | exponents (T64) | answer abs range | distinct answers (T32/T64) |
|---|---|---|---|---|---|
| lut | 32/32 | 64/64 | 2^9..2^19 | 3.42..7.94 | 26 / 43 |
| prmt | 32/32 | 64/64 | 2^8..2^19 | 6.28..7.94 | 24 / 43 |
| prmt_sc6 | 32/32 | 64/64 | 2^-2..2^7 | 6.41..7.94 | 22 / 41 |

**A broader set than the v3 review's 18, my implementation:**

- the gate global column, a gate/up global swap, both rows on column 1;
- gate/up/down next block, each on its own;
- the opposite-direction byte step (+1);
- gate and down sign flips;
- norm gain plus one BF16 step;
- gate/up rows swapped;
- down global ×0.5 and ×1.25;
- norm eps 1e-6 and 0;
- route weight ×2;
- gate-only and down-only wrong-expert scales;
- three subnormal decoder bugs: exponent 0 decoded as normal, subnormal flushed to zero, quantum 2^-10;
- SC6 top-bit misread on gate, up and down;
- all 7 single-bit flips of each role's scale byte;
- all 14 alternative FP4 codes per role.

Results:

- **Every fault in this set is seen by at least 3 tokens in every case**, so decode-ka's `diff == 0` would FAIL on each of them (except the subnormal bugs in PRMT/SC6, which read no subnormal byte by construction).
- **Every token reacts** to: all alternative FP4 codes, the gate/global column faults, both sign flips, ×0.5, both eps faults, route weight, and SC6 top bits.
- **Not every token reacts** (minimum over cases) to:
  - the +1 byte step: 26/32, 53/64;
  - a single-role next block: 30/32, 61/64;
  - down global ×1.25: 30/32, 61/64;
  - gate/up rows swapped: 28/32, 54/64;
  - scale bit 0 or bit 6 flips: 25/32, 54/64;
  - a single role's wrong-expert scale: 31/32, 63/64;
  - norm gain +1 step: 3/32, 10/64. This is not a decode fault.
  
  See note N-b.
- **Answers:** 0/288 zero, 0/288 at ±8 (none saturated).
- **Norm regime:** `z²/4096` is 0.22 to 57 times eps, so every answer is in the magnitude-sensitive knee.
- **Stock grid:** no accumulator is on it (all |acc| ≥ 2^-7). The smallest |acc| is 53,376 times the flush threshold 2^-15.

**One product per GEMM output:**

- every code row of every expert has exactly one nonzero nibble;
- x is one-hot;
- the pinned reference has exactly one nonzero element per row in all 6 cases.

**Subnormal bytes (LUT), with products whose errors show:**

| | gate | up | down | union |
|---|---|---|---|---|
| T32 | 1,2,3,4,5,7 | 6 | 1,3,7 | 1..7 |
| T64 | 1..7 | 4,5,6 | 1,3,6,7 | 1..7 |

These match REPORT.md exactly. In addition, every LUT token that reads a subnormal byte with a nonzero code (11 at T32, 17 at T64) reacts to all three subnormal decoder bugs. Errors in that decode branch would therefore show.

### 2. Inputs up to 2^19 against the kernel's real limits (code reading of `patch.diff`; MEASURED intermediates)

**The input path is BF16 with FP32 accumulation throughout:**

- input `const __nv_bfloat16*` (`:1252`);
- `FastMoe.forward` refuses non-BF16 input (`:4323-4326`);
- every MMA is `wgmma … .f32.bf16.bf16` or `mma … .f32.bf16.bf16` (`:1374-1455`, `:3140-3145`);
- there is no `__half` or FP16 anywhere in the device code (grep), so 65504 does not apply.

**Weights.** The dequantized weight is formed in BF16 by `__hmul2` (`:3126`): E2M1 × 2^-126 (`dq4`, `:3169`) times E4M3 × 2^64 (LUT `:872-879`; PRMT `:1486-1489`). Its products have at most 6 significant bits, so they are exact, and lie in [2^-72, 2^-50.6], all normal BF16.

**Kernel-unit range of the products:**

- x × w lies in [2^-74 (SC6, x = 0.25), 2^-31.6], normal FP32. With one product per output, the sum with zeros is exact.
- `d4 = acc × 2^-62` with the stock-first branch at `|d4| < 2^-69` (`:2116-2118`) is exact (`rintf`, RNE).
- The global scale returns through `gsc = gs × 2^62` (`:2386`, `:2410`); both are powers of two, so exact.

**Measured maxima in the v4 construction:**

- gate ≤ 360;
- |up| ≤ 336;
- |act| ≤ about 1.2e5;
- z² ≤ 2.3e-3;
- smallest GEMM2 kernel-unit product about 2^-84, still normal, so FTZ never touches a hot value.

`__expf(-gate)` with positive gates only underflows to 0, and `__fdividef`'s denominator lies in [1, 2].

INPUT_RANGE.md's bounds are correct and conservative (note N-e).

**A different rounding path on the GPU.** This is the real risk for a strict `diff == 0`. The kernel rounds SiLU (`__fdividef(gt, 1 + __expf(-gt)) * up`, `:2402`) and the norm (`topk_w * rsqrtf(ss/HD + 1e-8f)`, then `× z`, `:1090`) in FP32 with approximate functions. The reference does it in FP64 and rounds FP64 → FP32 → BF16. I modelled both sites per token as FP32 intervals from the documented CUDA maximum errors:

- `__expf`: 2 + ⌊1.173|x|⌋ ulp;
- `__fdividef`: 2 ulp;
- `rsqrtf`: 2 ulp.

Results (MEASURED, `ka_v4_review.json` `kernel_risk`, `ka_risk_history.log`):

- **Norm site:** no token is undecided. The smallest distance to a BF16 rounding boundary is 53 FP32 ulps; the error bound is about 3.5.
- **SiLU site:** one token (prmt T64, token 40) is undecided under the 2-ulp bound on the quotient.
  - gate = 16.5, up = -4.5, and gate × up = -74.25 is exactly a BF16 tie.
  - With `__fdividef` = `MUFU.RCP` + FMUL and RCP within ±2 ulp, the kernel gives -74.0, as the reference does.
  - **Even the other candidate (-74.5) leaves the final BF16 answer unchanged.** No false FAIL comes from it.
- **Exact ties:** five more tokens (lut64 t58; prmt64 t41, t46, t60; sc6-64 t32) are exact or near-exact SiLU ties at gates of 19.5 to 360. They match only if `__fdividef(g, 1.0f) == g`, i.e. `MUFU.RCP(1.0) = 1.0` exactly. That is CLAIMED standard and unverified on H200.
- **This is not new.** Under the same model, v3 SC6 had 8 and 13 such ties and v2 SC6 had 3 and 6. The largest-power selection did not add risk.

### 3. Does decode-ka still prove what DESIGN_m0e_selftest.md requires?

(`serving/m0e_20261105_v4/DESIGN_m0e_selftest.md:27`, `:127`, "a GPU misreading of a layout the inverse proves lossless")

- **Scale-family coverage: yes.**
  - Tensor-read-back endpoints are lut [1,63], prmt [8,63] and sc6 [64,126]; the producer now reads the tensors (`qualify_offline.py:130-133`), so v3's N-a is fixed.
  - Byte values read with sensitive products: LUT 1..63 including the subnormals; PRMT and SC6 the drawn hot bytes.
  - SC6's 6-bit top-bit misread is seen by every token, as are magnitude faults (v3 saw 0/96).
- **Distinct gate/up global scales: yes.** The up-global-column fault is seen by 32/32 and 64/64 tokens in every family, and so are the gate-column and swap variants.
- **Both builds: yes.** T32 runs the small build and T64 the main; `launch_path` and `library_names` are unchanged in `summary.py`.
- **Lost from v2/v3: only negative gates.** This is not a decode gap:
  - the FP4 sign bit is decoded by the same row-agnostic `dq4` for gate and up rows;
  - signed up and down codes exercise it, and a gate sign flip is seen by every token.
  
  What is lost is SiLU with a negative argument. That is arithmetic, not layout, and the Gaussian width, handoff and mutant checks cover it statistically. Bringing negative gates back would *add* false-FAIL risk: for a strongly negative gate, `__expf` overflows and the kernel gives 0 where the FP64 reference gives a tiny nonzero value. Leaving them out is right for a bit-exact test (N-c).
- **Blind spots (pre-existing, not standard faults):**
  - the down global scale equals the gate column (2^-9);
  - all experts share their global scales.
  
  See N-d.

### 4. Other behaviour in the diff

- **Runtime code:** `qualify_offline.py` changes only the decode-ka construction and record. `ka_math.py` is new, pinned (`PINS.md5:31`, `MD5SUMS:24`) and found by the import at runtime: `python3 $PK/qualify_offline.py` puts `$PK` on `sys.path`, and the repo is mounted read-only in the container.
- **Selection cost:** the selection runs on the GPU in FP64, about 384 chain evaluations per case. It is negligible against the unchanged 420 s cap (CLAIMED).
- **An impossible selection** raises, and the exception becomes INCOMPLETE (`qualify_offline.py:306-308`), never PASS.
- **Scorer (`summary.py:9,102-125`):**
  - the 11 fault counts must be present exactly and each equal T;
  - `replica_differing_elements == 0`;
  - exponents must be integers in -12..19;
  - subnormal lists in 1..7, sorted and unique;
  - a non-LUT subnormal claim is INCOMPLETE;
  - the LUT union must be 1..7.
  
  All the earlier comparators (`diff == 0`, `oracle_diff == 0`, `nz == t`, defines, names, endpoints) are unchanged. Nothing was loosened. The sweep only adds cases: 4 → 7 FAIL expectations, and none removed.
- **Session and launcher:** `session.py`, `detached.sh`, `run_offline.sh` and `prepare_operator.py` change only v3 → v4 paths and one comment (`xargs -r`, v3's N-c, explained).
- **Byte-identical to v3:**
  - `stop_plan.py`, `bounded.py`, `emergency_stop.py`, `fuse_fetch.sh`;
  - `remote_preflight.sh`, `host_memory.sh`, `idle_guard.sh`, `watchdog.py`;
  - `plan.py`, `real_items.py`, `fetch_plan.json`, `make_overlay.py`;
  - `patch.diff` (`6afbe2f6…`).
- **Deadlines:** unchanged: `BOX_HARD_END` 1380, `RECOVERY_END` 1500, `FUSE_AT` 1680, `CONFIRM_END` 1800; probe caps 600/360/180/420/240/180, each clipped to END.
- **Start and stop gates:**
  - exactly one `must('start')` (`session.py:252`);
  - price `v.is_finite() and 0 <= v < 3` USD per GPU hour (`:236`), so $3 or more is refused;
  - one hour since `.last_start_attempt` (`:222`);
  - `owner_go` and `numerics_only_confirmed` must both be true (`:231`);
  - HOLD_START is copied, verified and restored as in v3 (`:155-206`);
  - fetch comes before stop on both the cleanup and fuse paths (unchanged).
- **Runtime record:** see the next section.
- **The one stale file** is `SESSION_DIFF.md` (finding 1).

### 4b. The new record-building lines, executed (MEASURED, `ka_v4_runtime_record.py`)

The new lines of `check_decode_ka` (`qualify_offline.py:149-171`) run only on the box, and no packet fixture executes them. I ran the sealed function body on CPU ('cuda' → 'cpu', as the packet's own AST fixtures do). The kernel and the sglang imports were replaced by stubs: the output is the pinned reference, or a mutant of it; the module oracle is the pinned reference; the family flags come from the tensor bytes. The record went through `json.dumps(allow_nan=False)` into the sealed `summary.judge`:

| kernel stub | summary verdict | differing (6 cases) | nonzero | replica diff | LUT subnormal union | fault counts − T (min) |
|---|---|---|---|---|---|---|
| = pinned reference (correct kernel) | **PASS** | 0,0,0,0,0,0 | 32,64,32,64,32,64 | 0 | 1..7 | 0 |
| one hot element one BF16 step off | **FAIL** | 1 in each case | same | 0 | 1..7 | 0 |
| gate scale byte one step off (full pinned reference of the mutated layer) | **FAIL** | 32/64 in each case | same | 0 | 1..7 | 0 |
| up rows on the up global column | **FAIL** | 32/64 in each case | same | 0 | 1..7 | 0 |

- The exponent ranges are those of check 1.
- The tensor endpoints are [1,63], [8,63] and [64,126].
- The record serializes with `allow_nan=False`.

So the new runtime lines run, and they give PASS for a correct kernel and FAIL for a one-step error. This is CPU-only. The GPU path is the same code on CUDA tensors and is unexecuted.

### 5. Fixtures, seals, device proof (MEASURED, on a copy, `suites/`)

Driver: `suites/run_suites.sh`, logs in `suites/`. It ran 14:41:41 to 15:26:46Z.

**Seals.** v1, v2, v3 and v4 all verify: every PINS row from the repo root and every MD5SUMS row from inside the packet. The md5s of PREREG, PINS, MD5SUMS and patch equal each SEAL.json (`seal_md5.txt`):

- v4: `e69a21ad` / `a6b49790` / `b44ad8b5` / `6afbe2f6`;
- v3: `7e3cc817` / `44fbf4db` / `0c1d7bcb`;
- v2: `2d62e841` / `2464ac37` / `4597b66e`;
- v1: `26b66e11` / `dbeceabd` / `e60b26c6`.

The packet's `audit_packet.py --read-only` gives rc 0, with `ALL_PINS_VERIFIED`.

**Sensitivity, Sol's fixture rerun on the copy:**

- `sensitivity.py --full-mutants` on v4: rc 0, **6/6**, and all 66 full pinned-reference mutant cases react on T/T tokens, bit-equal to the scalar chain. Subnormal coverage 1..7.
- **Fail-first on v2:** rc 1, 0/6 pass, 44 zero tokens. SC6 x2 is seen by only 3 and 8 tokens, and subnormal coverage is {1,2,4,5,6,7}.
- **Fail-first on v3:** rc 1, 2/6 pass, SC6 x2 seen by 0 and 0 tokens, subnormal coverage empty.

These are exactly REPORT.md's numbers.

**`run_final_cpu.py` on the copy:** rc 0. Every run's exit equals its expectation.

- **Expected failures (4):**
  - v3 endpoint echo;
  - v3 SC6 full-reference x2: 0/32;
  - v2 LUT full-reference x2: 29/32;
  - v3 subnormal coverage.
- **v4 full-reference x2:** LUT 32/32 and SC6 32/32.
- **Unit tests 90/90:** 25 + 5 + 3 + 6 + 7 + 9 + 12 + 6 + 4 + 10 + 3.
- **Schema sweep:** 1362/1362.
- **Others:** `ka_index` 2/2, `ka_reference` 6/6 with 288 tokens and 0 zero.

**Device proof.** A fresh scratch tree (`git archive a55ab7d5` of the copy plus v4's `patch.diff`) gives **IDENTICAL**, CUDA SHA256 `2db4a3d2…ec527`. This proves identity of source and build inputs, not of SASS.

## Notes (not blocking)

- **N-a. The kernel's last bits are a hardware assumption, quantified above (check 2).**
  - No token's final answer is undecided under the documented bounds, given `MUFU.RCP(1.0) = 1.0`.
  - The record stores only *how many* elements differ, not *which*. If decode-ka FAILs with 1 or 2 differing elements, the record cannot tell this tie class from a decode defect.
  - Cheap and optional: record the differing (token, column) pairs. This is not needed for this run; a FAIL stays a FAIL.
- **N-b. The largest-power rule leaves tokens at the edge of sensitivity.** Faults outside the standard 11 (listed in check 1) are seen by at least 78 % of the tokens in every case (25/32 at worst), not all. They are still detected by the check. Per-token sensitivity is guaranteed only for the 11 named faults, and REPORT says so.
- **N-c. Negative gates.** They were dropped correctly for a bit-exact test (check 3). Negative SiLU stays covered only statistically, as REPORT says.
- **N-d. Two global-scale blind spots, pre-existing since v1:**
  - `down_proj_weight_scale_2 = 2^-9 = GS_GATE` (`qualify_offline.py:21,56-57`);
  - all 32 experts share their global scales.
  
  A kernel that applied the gate/up global scale to GEMM2 (`gsA` for `gsB`, `:2386`/`:2410`), or indexed global scales by the wrong expert, passes decode-ka, widths, handoffs and the synthetic mutants. These are not standard faults. A later version could set the down global scale to 2^-10 and vary scales per expert, but then the selection and sensitivity must be re-derived.
- **N-e. INPUT_RANGE.md is correct but loose.** Its sparse bounds (square < 2^102 and so on) hold. The measured maxima are many orders of magnitude lower (check 2). It also does not mention the `__expf`/`__fdividef`/`rsqrtf` rounding question; this review's interval model covers that.
- **N-f. Answers are compressed into [3.4, 7.94].** The answers sit in the knee of the per-route norm, so all lie in two BF16 binades. Sensitivity is proven per fault, so this is not a defect. It does mean the known answers check decode, not dynamic range.
- **N-g. The runbook command's relative output path raises** `ValueError` in `relative_to`, after `mkdir` and the file copies, leaving a half-prepared directory. This is pre-existing in v1..v3 and fail-safe: nothing launches. The fix in finding 1 uses `"$PWD/…"`.
- **Retained, unchanged code, as REPORT states:** N-d and N-e of the v3 review (cosmetic wording; the session stop path depends on writes to the ops directory), and N2, N3, N4 and N6. I did not re-measure them.
- **Preconditions, not defects:**
  - `owner_go`, `numerics_only_confirmed` and `earliest_utc` stay off or empty by default;
  - `DECISIONS.log` lies outside the seal;
  - the hour since the main job's start, the live price and RUN_TEMPLATE item 14 remain operator gates.

## Not verified

- Any H200 output, and whether the kernel reproduces the reference bits. My interval model uses documented CUDA maximum errors, not measured SASS behaviour, and `MUFU.RCP(1.0) = 1.0` is assumed.
- That torch-CUDA FP64 `exp`/`rsqrt` give the same selection and a replica difference of 0 on the GPU, as on CPU (CLAIMED: the same elementwise functions on both sides of that comparison).
- The real six builds, the judge image, Tensor Core subnormal handling of the BF16 `2^-127` E2M1 operand in `__hmul2` (shared with stock Marlin), memory peaks, the 20 GPU-min estimate (CLAIMED).
- Real weights, the global-scale items and the fetch; SSH/rsync, systemd timer firing, provider stop latency and physical billing end.
- My mutants emulate decode errors on the reference. They show what the bit comparison can see; they do not run the kernel.
