# R-S / Sol — round-3 delta review

Written **2026-11-03 04:16:12 UTC**, after `date -u`. Paths and line numbers are relative to `serving/m0_20261103/` unless stated otherwise.

| Scope | Verdict |
|---|---|
| Single-H200 box batch | **BLOCKED — B-R3-1 and B-R3-2.** The original round-2 mechanisms are repaired, but the requested empty-case rejection and mixed synchronized-failure witnesses are incomplete. |
| 8-GPU helper, for later use | **BLOCKED — H-R3-1 and H-R3-2.** The integrated client now catches the original worker/missing-request failures; the standalone comparator still accepts incomplete evidence, and the launcher does not enforce the no-pull boundary. |
| M0b module / patch | **UNCHANGED; out of this delta review.** Round-2 source verdict is not upgraded to native or serving qualification. |

**Evidence labels:** MEASURED(source/CPU) below means independently inspected source or executed CPU controls. MEASURED(retained) means an authenticated supplied receipt, not independently rerun hardware work. Configured thresholds, counts and caps are MEASURED(source); projected wall time and unexecuted GPU behavior are CLAIMED or UNKNOWN. Every new negative result below is a deliberately constructed CPU control, not an observed H200 failure.

No Git command, OKC command, Docker operation, compiler, GPU execution, VM/box action, install, network request, or child agent was used. The only repository write is this report. Scratch scripts and receipts are in `/tmp/rs_m0_r3_PnBQz4/`. CPU executions used the existing `.venv/bin/python -I -B`, with CUDA hidden for tensor fixtures and inert CUDA stand-ins. `-B` prevents imports from writing repository bytecode.

## Blockers

### B-R3-1 — the numerical verdict accepts an empty M0b result inventory

**MEASURED(source/CPU):** `box/m0_box.py:847-853` requires at least one M0b *prepare*, but does not require any corresponding measured case. `:881-889` skips the median gate when its group is empty and returns PASS if no other reason was appended. With one successful M0b prepare and `cases=[]`, the actual `numerics_verdict()` returns **`('PASS', [])`**. It also returns PASS when that prepare is accompanied only by an M0 control case. See `adversarial_cpu.log:1-2` in the scratch directory.

This fails the brief's explicit empty-case negative requirement: presence of a successful prepare cannot stand in for numerical observations. The current default producer constructs nonempty route lists (`:783-819`); this control establishes a missing admission guard, not that this producer currently drops cases during an ordinary GPU run. Neither the supplied fixtures nor the verdict authenticate case completeness for each prepare/configuration.

**Concrete fix:** derive the expected per-prepare case keys from the selected numerical plan and require exactly those M0b observations before any PASS. At minimum, fail empty M0b cases and fail any successful M0b prepare with no associated cases. Require the expected stock comparator for board/early/late cases and explicitly identify oracle-only layouts; validate the single decided tiny case by its expected identity. Add empty-list, control-only and missing-prepare-group negative controls. Keep a reduced/local plan explicitly distinct from full coverage.

### B-R3-2 — a mixed-soak failure confined to synchronized controls loses its raw witness

**MEASURED(source/CPU):** `box/m0_box.py:1029-1034` records a mixed synchronized failure only as `{slot, input, finite}`. It never calls `save_witness()` there. The only mixed witness writer, `:1056-1062`, covers later queued failures and saves the queued/first-synced pair, not the other synchronized observation. A second synced repetition can therefore be non-finite or disagree, then every queued replay can succeed; the failing tensor is discarded.

An inert CPU execution of the actual `soak_mixed()` injected a NaN only in the second synchronized observation of the first slot. **MEASURED(CPU): `pass=False`, queued `fail=0`, `synced_fail=[{'slot': 0, 'input': 0, 'finite': False}]`, `witnesses=[]`, and no `.pt` file.** See `adversarial_cpu.log:16`. The stage correctly FAILs; the defect is loss of the required diagnostic evidence, not a false PASS. It matters for a sporadic race that must not be silently retried merely to recover its observation.

**Concrete fix:** save both synchronized observations at the first failing mixed comparison, within the existing witness cap, before releasing either tensor. Include the input tensors `(x, ids, tw)`, layer/slot identity, T and mode. Include the input tensors in queued mixed witnesses too. Add a sync-only failure fixture that requires a saved, readable witness containing the actual injected non-finite/disagreeing observation.

### H-R3-1 — the standalone full-depth comparator can PASS empty or identically incomplete evidence

**MEASURED(source/CPU):** `box/full_depth_client.py:184-195` initializes success and treats the reference's keys as the entire inventory. There is no expected-plan validation. An empty reference and empty candidate execute no concurrency checks and reach **`COMPARE PASS`, rc=0** at `:215-216`. Two matching files containing only one short request likewise PASS, even with no long-context classes or other concurrency rungs. That fixture also supplied `completion_tokens=220` but `tokens=[]`; `:198` checks only the usage count, so the absent logprob-token evidence is accepted. See `adversarial_cpu.log:7-15`.

The integrated shell does retain `STATUS=1` if `run()` has already reported an incomplete collection (`box/full_depth_8gpu.sh:79-85`). Thus these comparator controls do **not** demonstrate a successful end-to-end shell run after a detected worker failure. They demonstrate that the independently usable `compare` subcommand cannot establish its advertised complete-request gate from retained files, including a reference that is itself incomplete.

**Concrete fix:** build the expected key set from the declared concurrency rungs, `plan(c)` and each class's turns; validate the reference and every candidate against it before comparing. Reject empty evidence, missing classes/rungs/turns, invalid TTFTs and a missing/non-220 logprob-token array in either arm. If partial comparison is useful, require an explicit partial mode that cannot print a full qualification PASS. Add empty-both, same-subset-both and missing-token-array controls.

### H-R3-2 — the later 8-GPU launcher does not enforce the no-network-pull boundary

**MEASURED(source):** `box/full_depth_8gpu.sh:29-33` checks arguments, hashes and GPU count, but never checks that the image is already local. Its `docker run` at `:62-65` lacks `--pull=never`. **CLAIMED(runtime consequence, not executed):** Docker's default missing-image behavior can fetch `lmsysorg/sglang:dev-muse-spark-open` before this helper starts the server. No such pull is authorized/documented in the box README's existing-image workflow (`box/README.md:110-115`). The single-GPU launcher correctly uses an image-presence check and `--pull=never` (`box/run_m0_qual.sh:48,124`).

**Concrete fix:** apply the same local-image preflight and `--pull=never` to the 8-GPU helper, before allocating results or touching a server. Validate that the model and draft arguments designate existing local directories as well. Keep any deliberate provisioning/download step separate and explicitly documented. No image operation was performed in this review.

## Round-2 closure and required delta checks

| Prior finding / requested check | Round-3 evidence and result |
|---|---|
| B-R2-1: FAIL exit and dependent timing | **Original defect closed.** `box/m0_box.py:84,1692` maps FAIL to nonzero. `box/run_m0_qual.sh:176-209,233-238` latches the first unsuccessful requested stage and writes skip markers for later stages. CPU execution of the actual extracted shell functions, with inert containers/loggers, stopped after numerics for both FAIL/rc=1 and FAIL/rc=0; neither timing nor nsys ran. `launcher_cpu.log:2-3`. |
| B-R2-1: summary and clock propagation | **Original defect closed for current stage producers.** `box/m0_box.py:1510-1532,1593-1641` checks requested-stage receipts, exit codes, skip markers, mandatory soak and P4. The supplied CPU fixtures reject failed/missing/skipped stages, incomplete soak, invalid timing clocks and insufficient non-timing clocks. A clean subset returns PARTIAL, not full PASS. The launcher always calls summary and propagates its exit (`box/run_m0_qual.sh:240-248`). The generic REPORT/schema caveat is recorded under residual risk 4. |
| Mandatory soak | **Implemented.** `box/m0_box.py:1136-1144` requires both registered configurations and all registered decode/verify T values with N >= 2,000, flush >= 512 MiB and SM90 before a non-local PASS. The summary checks the flag again at `:1523-1524`. Default arguments are the full matrix (`:1658-1662`). Local stub results retain their local label and do not establish completion. |
| B-R2-2: profiling graph ownership | **Closed.** `box/m0_box.py:1249-1255` retains each graph's full input tuple and output; references are released only after synchronization at `:1268-1269`. Its captured outputs are oracle-gated before profiling. The weak-reference fixture reports no released inputs on r3, but released input indices `[1, 2]` on r2. |
| B-R2-3: later synced NaN and NaN comparisons | **Original defects closed.** `box/m0_box.py:919-924` clones on the replay stream; `:935-953,965-985` validates every synced/queued observation and oracle finiteness. `finite_le`, `finite_ge` and `worst` at `:116-132` fail closed for the registered comparisons. CPU fixtures reject a later synced NaN, queued NaN and nonzero no-local control. The remaining mixed-witness defect is B-R3-2. |
| B-R2-4: tiny-activation exemption | **Closed under the explicit revised T3 decision.** `TINY_STOCK_GATE=False` at `box/m0_box.py:76`; the tiny case is still subject to oracle bounds (`:861-868`), and its stock divergence is recorded (`:747-748,820-825,1559-1562`). Route generation at `:683-685` keeps zero exact and the other two activation scales stock-gated. The CPU fixtures accept a tiny stock gap with a good oracle, reject a tiny oracle error, and reject the 2^-8 stock gap. This is not a demand to reverse the accepted decision. |
| Stock A/A order and bounds | **Implemented for generated, nonempty stock-compared cases.** Separate Marlin copies and repeated calls at `box/m0_box.py:689-709,798-807` precede M0b preparation at `:809-818`. Per-case batch/row/expert limits, bit-share rule and per-configuration median are enforced at `:869-888`; floors, multiplier and median constant match the brief (`:67-70`). Additional CPU controls reject NaN/Inf stock observations, zero-reference row disagreement, NaNs in derived A/A statistics and all tested non-finite candidate metrics. No division-by-zero exception or NaN-hidden median PASS was observed. Empty inventory remains B-R3-1. |
| Mixed two-layer soak and tail | **Different weights and T=400 implemented.** `base_weights()` caches by seed (`box/m0_box.py:263-275`); the second layer uses the board seed plus one, another global-scale seed, its own norm and offset (`:1124-1125`). Graph slots include T=400 at `:1001-1008`; `_run`'s unchanged chunking makes this a main chunk plus small-range tail. Queued witnesses exist (`:1060-1062`); synchronized witnesses remain missing as in B-R3-2. These are source observations, not measured native dispatch. |
| 8-GPU worker/missing-request/compare-return defects | **Original integrated paths closed.** `full_depth_client.py:113-157` collects worker exceptions and enforces the generated request count, completion count, logprob-token count and long first-prompt lengths. `:191-214` rejects a candidate missing a reference key, text disagreements and TTFT violations. The shell records client/comparator failures at `full_depth_8gpu.sh:79-85,110-116`. CPU fixtures exercise each original case. H-R3-1 concerns completeness of the reference/standalone comparison itself. |
| 8-GPU activation and long-context classes | **Scripted gates implemented; native behavior UNKNOWN.** `full_depth_client.py:40,59-74,146-148` creates the short, beyond-window and beyond-prefill-chunk classes and checks returned prompt-token counts. `:219-242` requires the expected fast-path count at every EP offset, rejects fallback lines and Tracebacks, and rejects fast-path lines in stock arms. The shell invokes that gate and checks shutdown at `full_depth_8gpu.sh:88-100`. CPU fixtures reject an incomplete rank, fallback and Traceback. |

### Independently rerun fixtures

**MEASURED(CPU):**

```text
CUDA_VISIBLE_DEVICES= .venv/bin/python -I -B serving/m0_20261103/tests/box_fixtures_cpu.py
  exit 0; BOX_FIXTURES r3: 48/48 OK
CUDA_VISIBLE_DEVICES= .venv/bin/python -I -B serving/m0_20261103/tests/box_fixtures_cpu.py --r2
  exit 1; BOX_FIXTURES r2 (expect BAD): 8/20 OK
```

The r2 negative run genuinely reproduces FAIL returning zero, released routing-input ownership and a later synced NaN passing. Some additional BAD rows reflect the absent round-3 summary wording/schema; they are not twelve independent hardware defects. The `--r2` branch intentionally does not run the newer numerical/helper fixtures (`tests/box_fixtures_cpu.py:383-385`). Full new logs are `fixtures_r3.log` and `fixtures_r2.log` in the scratch directory.

Additional reviewer receipts: `aa_cpu.py/.log`, `adversarial_cpu.py/.log`, `launcher_cpu.py/.log`, `integrity.py`, manifest checks and recursive delta output. The shell-function fixture executes source extracted from the real launcher but replaces all hardware/container operations; it is not a real launcher or Docker preflight run.

**MEASURED(retained):** `box/local_preflight_r3.log` records a clean local-stub run and an injected numerics failure that skips subsequent selected stages and returns nonzero. Its final status is LOCAL_PREFLIGHT OK. I authenticated this receipt through the manifest but did not repeat its GPU/container execution. The tiny-activation receipt at `tests/out/tiny_activation_probe.json:3-13` reports stock/oracle relative L2 1.0 with finite outputs and stock A/A equality at the selected tiny scale; this remains the supplied sm_120 observation, not H200 evidence. Its probe uses FP32 oracle accumulation (`tests/tiny_activation_probe.py:28`), preserving the M0b double-rounding boundaries.

## Box safety, scope and hashes

**MEASURED(source):** `box/run_m0_qual.sh:58-85,117-150` probes writable host/container results, allocates fresh results/tree/cache paths atomically, defaults containers to the host user and uses local images with no pulls. `box/m0_box.py:1676-1677` refuses a reused stage directory. The reviewed single-GPU scripts contain no VM actions, secret reads/exports, installs or explicit dependency downloads. I did not run their provisioning/probe paths.

The seven stage caps at `box/run_m0_qual.sh:212,232-238` sum to **MEASURED(source/calculated) 8,640 s = 144 min**; each container command has TERM then a kill-after grace (`:128`). This is the sum of stage caps, not a measured or hard whole-batch wall time. The write/build probe adds a configured 600 s, summary adds 300 s, and container starts, lock waits and termination grace are additional. The README's completion-time estimate is CLAIMED.

**MEASURED(CPU):** `diff -r` against `reviewed_r2/` found the expected script/README/manifest changes and new tests/receipts. The candidate overlays and patches did not change; the overlay-only recursive comparisons reported only pre-existing bytecode directories. Python AST and shell syntax checks passed for all changed Python/shell artifacts. All entries in the current and frozen manifests and box pins matched before and after this review, without drift (`integrity_start.log` and `integrity_end.log` compare identically):

| Artifact | Authenticated MD5 / inventory |
|---|---|
| Current `MD5SUMS_ALL` | `8b3d01f62a27f66ea6ac5c43efd53d82`; 101 entries |
| Frozen `reviewed_r2/MD5SUMS_R2` | `5a7276a6ea006ae26a27c4e626afe094`; 91 entries |
| `box/PINS.md5` | `3b9e36a5669a59981a1ee50d39e5e077`; 15 entries |
| `box/m0_box.py` | `729c018231cf82bfd00f89084342198a` |
| `box/run_m0_qual.sh` | `e01ff95d43124498c245076c0a14101b` |
| `box/local_preflight.sh` | `ce260bada847f2408ead848b37595f92` |
| `box/full_depth_8gpu.sh` | `476a1f21ea73bd2a97d8d105d9df0e5a` |
| `box/full_depth_client.py` | `f9bcf3c2fd901c1bb35b971b2e1d6b41` |
| `box/README.md` | `5e2acc302e05fc9aacf0e96dd2ceed43` — T3's announced decision-time correction included |
| M0b module / patch | `7af36a5da90cd6a4e7c3a1116cf182cd` / `6688354c97e3bca2e1c7dcb0437f6799` — unchanged |

## Residual risks — six

1. **Native qualification remains UNKNOWN.** No native WGS execution, H200 numerical result, race soak, timing, eight-rank startup or serving output agreement was performed by this reviewer. Green CPU/stub controls do not close those requirements.
2. **Synthetic coverage remains synthetic.** Real-weight shards, intermediate gate/up/down observations, actual norm-gain ranges, full-model memory/KV capacity and cold-to-healthy time are absent. The accepted tiny-case policy is implemented, but its retained stock defect is not an H200 observation and the README's real-input range argument is CLAIMED.
3. **The mixed test compares against the candidate's own synced baseline.** Distinct weights improve cross-layer reuse coverage, but a consistently wrong second-layer bank can agree with itself. No independent second-seed mixed-slot oracle is checked in `soak_mixed()`. Do not describe mixed-soak agreement as independent second-layer numerical correctness.
4. **Receipt-schema hardening remains advisable.** Both `run_m0_qual.sh:179` and `m0_box.py:1522` accept REPORT for correctness stages too, although the documented contract reserves it for timing/nsys. An injected numerics REPORT/rc=0 let the extracted chain reach timing, and a constructed summary returned QUALIFICATION PASS. Current correctness producers emit PASS/FAIL, so this is a defense-in-depth mismatch rather than an observed default-producer path. Use stage-specific verdict sets. Offline summary also accepts an empty nsys file at `m0_box.py:1525-1526`; the live launcher correctly requires it nonempty at `run_m0_qual.sh:180`. Align those checks.
5. **Timing remains descriptive until analyzed.** The batch retains raw replay timings and separate profiles but does not produce the standing per-operation waits/reasons, floors, time-moved analysis or lane diagrams. Kernel screening bounds do not establish full-model agreement or a serving speedup.
6. **Later full-node operation needs its own admission checks.** The helper was not executed here; its whole copied SGLang tree is not authenticated by the box pins, its fixed container name can collide with another run, and cached-prefix/acceptance behavior is only partially observed. It does not replace the official serve check or authorize node/VM work. The exact model and drafter must already be provisioned locally before a separately authorized launch.
