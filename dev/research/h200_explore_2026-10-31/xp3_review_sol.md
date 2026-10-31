# XP3 independent scoped review — Sol

Review date: 2026-10-31 UTC. Scope: sealed XP3 manifest **640eda2ee675151778fd60ceb99c7faa**, its pinned XP1/common/reference dependencies, `TASK.md`, `AGENTS.md`, `h200/spec/RUN_TEMPLATE.md`, and `dev/kb/h200_explore_2026-10-31.md`. No other review was used. No GPU, compiler, VM, SSH, queue, okc or git operation was performed. Only this review and isolated CPU scratch were written; sealed source was preserved.

## Two verdicts

1. **PROBE-ONLY: RUN-READY for one process-bounded, manually adjudicated build + availability + 64 MiB round-trip diagnostic, using the exact invocation below.** This is independent of XP1 timing acceptance. It builds only the driver helper, never loads the XP1 reader `.so`, never launches its kernels and cannot fall through into warm/measure/nsys. **The sealed probe's automatic STOP/INVALID contract is NOT clean:** error classification and cleanup reporting have defects described in findings 1 and 7. Retain raw `probe.json`/exit/logs and use the interpretation below; do not turn an arbitrary STOP into a hardware-support conclusion. These limitations do not justify holding this short, isolated diagnostic behind the timing repairs.
2. **FULL XP3 numerical/timing/scientific claims: NOT READY.** The timing calibration subtracts a real kernel; the nsys path drops graph-output storage; invalid data can produce scientific verdicts; the full runner does not enforce its advertised budget or complete profiling evidence. The unchanged reader and basic one-knob allocation comparison are reasonable for a synthetic diagnostic. No candidate, serving, real-weight-model or full-J2 qualification is required here, and none is being imposed.

These are independent review recommendations, not a replacement for root's release decision. No H200 availability, successful driver execution, compression engagement or speedup has been measured by this review.

## Exact narrowly released invocation

Run **inside the H200's existing okc_dev environment, at the repo root**, with the expected CUDA 13.0.88 compiler and PyTorch environment already available. This is an invocation of existing sealed code, not a change to the sealed bundle. It deliberately does **not** invoke `xp3_job.sh` or `xp3_build.py`: the latter also compiles 90 unused XP1 arms. The helper compiler arguments below match `xp3_build.py:15-16`.

Caps: compiler-version receipt 10 s; GPU/driver identity receipt 10 s; one helper build 360 s; one probe process 120 s: **500 s declared stage sum**, no retries, plus small CPU hash/file work. Each subprocess gets its own session; on timeout **or normal parent exit**, the supervisor kills remaining members of that process group and reaps the parent. This avoids depending on the target's unpinned `timeout` implementation. SIGTERM/SIGINT to the supervisor also unwind through this cleanup. As with any process supervisor, an externally SIGKILLed supervisor cannot run its cleanup; the enclosing batch should retain its normal process-tree containment.

Payload: at most two requested 64 MiB VMM allocations plus two 64 MiB torch byte buffers on the granted path, **256 MiB requested payload** plus driver granularity rounding, torch allocator/context overhead and tiny initialization. This is not a hard 256 MiB total-VRAM cap. VMM sizes are rounded as `ceil(64 MiB / recommended_granularity) * recommended_granularity`; raw rounded sizes are recorded. No CUDA graph timing or profiler is needed for this availability question.

```bash
python3 -B -I - <<'PY'
import datetime, hashlib, json, os, pathlib, signal, subprocess, sys, tempfile
root = pathlib.Path.cwd()
x = root / 'dev/research/h200_explore_2026-10-31/xp3_compression'
expected = '640eda2ee675151778fd60ceb99c7faa'

def check_pins():
    data = (x / 'MD5SUMS').read_bytes()
    if hashlib.md5(data).hexdigest() != expected:
        raise RuntimeError('XP3 manifest anchor mismatch')
    for line in data.decode().splitlines():
        want, name = line.split(maxsplit=1)
        p = (x / name).resolve()
        if hashlib.md5(p.read_bytes()).hexdigest() != want:
            raise RuntimeError('XP3 dependency mismatch: ' + name)

check_pins()
results = root / 'h200/results'
results.mkdir(parents=True, exist_ok=True)
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
out = pathlib.Path(tempfile.mkdtemp(prefix='xp3_probe_only_' + stamp + '_', dir=results))
(out / 'MD5SUMS.pinned').write_bytes((x / 'MD5SUMS').read_bytes())
(out / 'pins.before.txt').write_text(expected + ' all 18 entries MATCH\n')
print('XP3 PROBE-ONLY output:', out, flush=True)

def abort(sig, frame):
    raise SystemExit(128 + sig)
signal.signal(signal.SIGTERM, abort)
signal.signal(signal.SIGINT, abort)

def bounded(cmd, seconds, log):
    with (out / log).open('wb') as f:
        p = subprocess.Popen(cmd, cwd=root, start_new_session=True, stdout=f, stderr=subprocess.STDOUT,
                             env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        try:
            try:
                return p.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                return 124
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()

try:
    if bounded(['nvcc', '--version'], 10, 'nvcc_version.log') != 0:
        raise RuntimeError('compiler receipt failed')
    if 'V13.0.88' not in (out / 'nvcc_version.log').read_text():
        raise RuntimeError('expected CUDA compiler V13.0.88')
    if bounded(['nvidia-smi', '--query-gpu=name,uuid,driver_version', '--format=csv'],
               10, 'device_driver.csv') != 0:
        raise RuntimeError('device/driver identity receipt failed')
    cmd = ['nvcc', '-O3', '-std=c++17', '-gencode', 'arch=compute_90a,code=sm_90a',
           '--shared', '-Xcompiler', '-fPIC', '-ldl', '-o', str(out / 'xp3_vmm.so'), str(x / 'xp3_vmm.cu')]
    if bounded(cmd, 360, 'build_vmm.log') != 0:
        raise RuntimeError('helper build failed/timed out; stop, no retry')
    (out / 'helper_md5.txt').write_text(hashlib.md5((out / 'xp3_vmm.so').read_bytes()).hexdigest() + '\n')
    rc = bounded([sys.executable, '-B', '-I', str(x / 'xp3_run.py'), '--mode', 'probe',
                  '--so1', str(out / 'UNUSED_IN_PROBE_MODE'), '--so3', str(out / 'xp3_vmm.so'),
                  '--out', str(out)], 120, 'probe.log')
    (out / 'probe_exit.json').write_text(json.dumps({'raw_exit': rc, 'scope': 'PROBE_ONLY_MANUAL_ADJUDICATION'}))
    print('XP3 PROBE-ONLY raw_exit=', rc, '; inspect probe.json and probe.log; STOP is not automatically unsupported', flush=True)
    raise SystemExit(rc)
finally:
    check_pins()
    (out / 'pins.after.txt').write_text(expected + ' all 18 entries MATCH\n')
PY
```

`--so1` is parser-required but is **not opened in probe mode** (`xp3_run.py:310-316`); its deliberately absent pathname prevents ambiguity. Pinned XP1 Python modules are imported for definitions, without constructing `Rig` or calling CUDA; CPU import tests passed. All 18 manifest entries are verified anyway. The new result directory is unique and never reused. The inline supervisor's process-group cleanup was tested using a CPU child that ignores SIGTERM, both at timeout and when its parent exits early (see evidence).

Interpretation, after confirming the receipt and `probe.json.device` identify the intended H200:

- `GRANTED` is evidence of **eligibility granted to this allocation** only when `query_rc == 0`, both support attributes equal 1, ordinary allocation rc is 0 with granted type 0, compressible allocation rc is 0 with granted type 1, and `roundtrip_ok` is true. Source performs the positive compressed-property readback and round-trip checks before assigning GRANTED. It does not report successful cleanup, compression ratio, actual engagement or timing.
- A successful attribute query returning **0**, an explicit `CUDA_ERROR_NOT_SUPPORTED` at the applicable compressed capability/allocation/map boundary, or successful allocation returning type 0 can be an informative **STOP** for this driver/path. Preserve the exact boundary; unavailable compressed mapping is not a BF16-performance result.
- Negative attribute results are **query errors**, not attribute values. `CUDA_ERROR_INVALID_VALUE`, `NOT_INITIALIZED`, invalid device/context, missing symbols/library, OOM, copy/mismatch and unrecognized errors are **INVALID/infrastructure/inconclusive**, even if the sealed code prints STOP or returns 10. A truly unsupported VMM attribute remains informative even if the subsequent, unnecessary ordinary-allocation attempt makes the process exit 3.
- A timeout, signal, missing/incomplete JSON or unexplained nonzero exit is infrastructure/inconclusive. End here on **every** outcome, including GRANTED. No automatic warm/timing continuation or retry is released by this review.

## Findings (severity, boundary, proof, cheapest fix)

### 1. P1 — probe conflates API/init/OOM errors with unsupported; genuinely unsupported VMM can instead become INVALID

Locations: `xp3_run.py:105-120`, `xp3_vmm.cu:71-81`, `xp3_job.sh:29-34`; prereg Q1 also over-broadly calls failures STOP.

`xp3_query` encodes attribute-call errors as negative numbers, but Python treats every non-1 as unsupported. Every compressed allocation failure, including bad argument/init/OOM and errors at map/access/property-readback, is STOP. Conversely it attempts ordinary VMM allocation even after VMM=0; a natural failure there raises infrastructure INVALID instead of returning the established capability result.

**MEASURED CPU proof, actual `probe()` boundary:** injected compressed rc=2 (OOM), rc=1 (INVALID_VALUE), and rc=3 (NOT_INITIALIZED), each stage 2, all returned STOP. Attribute result -1 returned `STOP NOT_SUPPORTED`. VMM=0 with ordinary rc=801 raised RuntimeError instead of returning STOP. Evidence: `/tmp/xp3_review_sol_g1cALC/cpu_boundary_proofs.txt`.

Cheapest fix: classify each query's CUresult separately, stop before allocation on an explicitly unsupported VMM capability, allow-list actual unsupported/ungranted outcomes, and propagate bad API/context/init/OOM/readback errors as INVALID. Fix the prereg and reseal rather than editing this seal. **This blocks unattended status interpretation, not the manually adjudicated, bounded probe above.** No failing branch falsely reports GRANTED; the error is claiming why availability was not established.

### 2. P1 — the alleged empty-graph calibration subtracts real GPU work from every sample

Locations: pinned `common/xp_common.py:109-117`, used by `xp3_run.py:242-265`; physical floor/verdicts in `xp3_analyze.py:76-95`.

`measure_overhead()` captures `self._tmp.add_(1)`. This is a real device kernel, not an empty graph or a measurement of host replay cost alone. Its gross event time is subtracted from the reader's gross time. It therefore removes both any common launch gap **and the unrelated add kernel's device duration**. This can inflate compression ratios and falsely push legal ordinary reads below the physical byte floor. An illustrative arithmetic example (not hardware data): reader times 20 and 19.5 us give C/O=0.975; subtracting a 5 us calibration yields 14.5/15=0.9667, crossing the preregistered FASTER cutoff. The post-run calibration is stored but never checked or used to flag drift.

Cheapest fix: retain gross times and use a justified, separately measured replay-only component (or report raw ratios/device kernel times with the changed scientific definition sealed beforehand). Verify the event-to-kernel decomposition on both arms using nsys; do not subtract an unrelated kernel duration. Test the analyzer near the floor and threshold with additive overhead. Reusing the pinned timer does not require accepting its scientific validity. **Probe unaffected.**

### 3. P1 — nsys graphs retain raw output pointers after their tensor owners are released

Locations: `xp3_run.py:204-213`, `274-293`, specifically `282`.

`Env.graph()` allocates `part` before capture and returns `(graph, part)`. Clean timing correctly keeps the tuple (`246`); nsys stores only `[0]`. Its `part` tensors immediately lose their last Python owners. The graph's ctypes-launched kernel holds raw pointers; PyTorch cannot retain an external tensor merely from a pointer in an opaque C launch. Subsequent graph construction/allocations can recycle that storage, while earlier graphs still write to it. Sharing scratch sequentially by accident is not a valid allocation-lifetime guarantee.

**MEASURED CPU ownership proof:** ran the actual `do_nsys()` with ownership-tracking graph/output substitutes. The output owner was dead at **0/36 live-owner checks** (4 warm replays + 32 captured-range replays). This establishes lost ownership, not an observed GPU corruption. Evidence: `cpu_boundary_proofs.txt`.

Cheapest fix: retain the complete `(graph, part)` tuple for every profiled graph until the final synchronization, then destroy graphs before releasing output/VMM storage. **No reader graph exists in probe mode.**

### 4. P1 — the full job's 25-minute cap is false, and its timeout/cleanup descendant guarantee is unverified

Locations: `xp3_job.sh:20-26,27-55`; `XP3_PREREG.md` Cost/scope; KB Milestone 2 cap.

The declared sequential timeouts sum to **2,220 s = 37 minutes**, before kill grace, receipts, P4 and unbounded final analysis: 360+120+420+420+420+300+120+60. No outer 1,500 s deadline exists. `cleanup()` sends TERM only to `$CHILD` (the timeout process), does not await it, and has no process-group or unconditional descendant escalation of its own. The timeout executable/version is not pinned.

**MEASURED local CPU proof:** local `timeout` is **uutils coreutils 0.10.0**. Both `timeout -k 0.15s 0.15s parent` and `timeout --signal=KILL 0.3s parent` allowed a spawned SIGTERM-ignoring descendant to write its completion marker after the deadline. This is a local implementation result, **not a claim about the H200's timeout implementation**. It demonstrates why the executable name alone does not establish containment. Evidence: `more_cpu_proofs.txt`, `more_cpu_proofs_gnu.txt` (the latter filename is historical; its command also resolved to uutils, not GNU).

Cheapest fix: state an honest summed budget and give the release a tested process-tree deadline/reaping contract (an enclosing cgroup is suitable), including child exit before descendants. The narrow invocation uses explicit new-session/killpg containment instead; CPU tests confirmed no survivor at timeout or early parent exit. **Do not queue the sealed full job as a 25-minute job.**

### 5. P2 — missing/nonfinite/incomplete evidence can produce a scientific verdict rather than INVALID

Locations: `xp3_analyze.py:51-60,68-96,103-123`; `common/xp_common.py:120-127`.

There is no finite/positive timing gate, expected sample-count check, equal-length check before `zip`, exact nine-cell/schema check, or complete numerical-row/byte-check validation. `numerics_B*.json` with only `{"errors": []}` is accepted. NaN comparisons evade floor and A/A gates; `cls` maps a NaN interval to MIXED, then ordinary scientific-control precedence is applied. `xp1_so_md5` is only compared between blocks, not against the build receipt; the helper identity is not recorded in the raw blocks.

**MEASURED actual analyzer boundary:** all C cold samples NaN -> `NO_ENGAGEMENT`, invalid=[]; O1/O2 cold samples infinity -> `CONFOUNDED`, invalid=[]; one repetition per arm instead of 100 -> `COMP_NEUTRAL`, invalid=[]; complete omission of numerical rows/byte_checks -> `COMP_NEUTRAL`. These fixtures test rejection policy; they are not asserted to arise from a successful normal run. Evidence: `cpu_boundary_proofs.txt`.

Cheapest fix: validate the expected datasets/sizes/U/kinds, positive finite samples, fixed lengths/counts, bytes and block identities, all 54 numerical rows and all nine allocation/byte-readback rows; bind `.so` hashes to build receipts before deriving any controls/verdict. Bootstrap balanced AB/BA pairs as units if claiming order-cancelled confidence intervals; current resampling treats the 100 alternating-order ratios as IID. **No timing samples are used by the probe.**

### 6. P2 — BOTH-arm nsys exists in design but failures do not gate the evidence claim, and the report is incomplete

Locations: `xp3_job.sh:46-58`, `xp3_analyze.py:39-101`, `xp3_run.py:279-295`, `xp3_nsys_report.py:18-55`; pinned `xp1_nsys_report.py:27-41`.

Both O1 and C are profiled separately from clean timing, which is correct. However any missing profiler/profile/stats/report failure is merely appended as `nsys_status`; the script returns the analyzer's status. The analyzer never reads nsys. **MEASURED CPU shell-chain proof:** ran the actual sealed `xp3_job.sh` with isolated stand-ins for external tools/GPU-producing stages and fabricated passing analyzer inputs; nsys returned 7, yet the job ended `XP3 VERDICT COMP_NEUTRAL` and exit 0. This did not run a real compiler/GPU/nsys. Evidence: `shell_nsys_failure_v2_stdout.txt`, `more_cpu_proofs_gnu.txt`.

The report recognizes only reader identity/count. It calls the nearest previous non-reader operation a flush without validating its identity, stream or dependency. **MEASURED:** a fabricated trace containing 32 correct reader names each preceded by a DtoD copy, with **no flush kernels**, yielded `XP3 NSYS REPORT PASS cells=4`, exit 0. Evidence: `nsys_wrong_predecessor/` and `more_cpu_proofs_gnu.txt`.

Coverage is U4/pooler only, zeros + judge; it omits U8, the other two measured sizes and the random negative control. CSV parsing discards stream identity; output lacks per-operation wait-after/queue accounting and the requested measured lane diagram. No P4 log is collected for this profile pass. The standing template classifies the separate profiling/time-moved ledger as SHOULD-FIX rather than making a missing profile automatically invalidate otherwise valid clean timing; nevertheless **do not claim the complete XP3 per-operation/scientific evidence package is delivered** when it is absent or fails.

Cheapest fix: preserve both-arm profile completion/sequence status in the final evidence verdict, validate actual flush/reader stream chronology, retain output lifetimes, and produce per-op execution + waits before/after + floor + lane output for the relevant cells (or explicitly preregister reduced coverage). Keep profiled durations separate from the unprofiled estimator. **These repairs are not prerequisites for Q1.**

### 7. P2 — cleanup failures are discarded, and Python failure paths bypass explicit free

Locations: `xp3_vmm.cu:103-128`; `xp3_run.py:123-135,183-201,316-338`.

Normal native free order is reasonable: unmap -> free reservation -> release handle, using the rounded size. Native partial-allocation failures attempt rollback. But its three cleanup codes are bitwise-ORed, then Python ignores the result. Probe copies/torch.equal are outside try/finally. `Env()` is constructed before the enclosing finally, and current buffers are not registered until after copy/validation, so constructor failures also bypass explicit cleanup. No immediate allocation-type verification of the ordinary buffer occurs in the probe (full setup does check type 0).

**MEASURED CPU proof:** injected free rc=1 still yielded GRANTED; injected copy failure freed **neither** successful VMM allocation. Evidence: `cpu_boundary_proofs.txt`.

Cheapest fix: register ownership immediately, use try/finally for every successful allocation, synchronize/destroy graphs before unmapping, record individual cleanup results and surface cleanup failure as infrastructure. Verify ordinary granted=0 in probe. The narrow release is a single short-lived process with no exported handles, and makes **no successful explicit-reclamation claim**; it must not be embedded as a reusable in-process allocator on this evidence.

## Driver ABI and reader audit: what passed source review

- **ctypes ABI:** `xp3_run.py:57-63` matches the five `extern "C"` exports. Fixed 64-bit signed sizes and unsigned pointers/handles use c_longlong/c_ulonglong; status/dev/granted/stage are C int. The omitted restype defaults to c_int, which is correct for these exports (explicit declarations would improve clarity). `xp3_errname` receives a writable ctypes buffer; the fixed 64-byte caller size is safe. This is Linux LP64/System V scope, not a Windows ABI claim.
- **CUmemAllocationProp:** C++ uses the real `<cuda.h>` structure, not a hand-packed ctypes structure. Inspected the installed judge **13.0** header at `/home/yannic/.local/cuda13.0/venv/lib/python3.14/site-packages/nvidia/cu13/include/cuda.h:4278-4338` and its function typedefs, plus the installed 13.4 header as a cross-check. LP64 layout: type offset 0, requestedHandleTypes 4, location(type,id) 8, win32HandleMetaData 16, allocFlags 24 (compressionType byte 24, RDMA byte 25, usage uint16 at 26, reserved bytes 28-31); total size 32, alignment 8. CPU ctypes layout calculation agrees; **no C layout program was compiled**. `memset` correctly zeros handle types, metadata, RDMA/usage/reserved fields. Only compressionType differs in the ordinary vs compressed property factory.
- **Symbols:** unversioned VMM entrypoints match the v10020 typedefs in CUDA's `cudaTypedefs.h`; `cuMemcpyDtoD_v2` correctly uses 64-bit device pointers and size_t, avoiding the historical v1 byte-count ABI. CtxGetCurrent, CtxSynchronize, DeviceGetAttribute and GetErrorName have the expected signatures. Linux CUDAAPI has no distinct calling convention here. All required symbols are checked before use; absence yields infrastructure rather than GRANTED. Actual target exports/dlopen remain untested.
- **Context/device:** PyTorch initialization establishes a primary context before query; the helper verifies a non-null current context (`xp3_vmm.cu:68-69`). Driver calls use ordinal 0; the fresh CLI's torch default device is also 0. The helper does not call cuCtxGetDevice or enforce H200 identity; this is acceptable only for the specified fresh single-H200 invocation, not an arbitrary in-process caller that changed devices. Its receipt must identify the intended device. No cuInit call is needed after successful torch CUDA initialization.
- **Sizes/map/access/readback:** allocation uses queried recommended granularity, rounded size, matching reservation size/alignment, offset 0, unused flags 0, device READWRITE access. Native CUDA defines this granularity as usable for alignment/size/mapping. Fixed positive NMAX is far from signed overflow and 16-byte reader alignment is satisfied by VMM alignment. Code checks GetProps, and the Python positive path requires granted type **1**, not merely the requested flag. Both DtoD copies are checked and followed by context sync before byte equality. Unsupported/malformed granularity is not validated as a scalar separately, and recommended vs minimum/ordinary-vs-C actual page granularity can differ; the recorded values must remain part of any timing interpretation.
- **Unchanged reader:** manifest verifies XP1 kernel `2c8c26adde20b3c68225745ef7fa03ff` and driver `bb77f758823e7319d5311b72a1dc8a72`. U4/U8, N=0/MIX=0/TAG=0 are selected exactly. Native reader issues guarded 16-byte `ld.global.nc.L1::no_allocate.v4.s32` loads and XOR partials, without atomics, async-copy barriers or decoding changes. `Raw.data_ptr()` supplies the mapped pointer; `Rig.launch` passes the actual torch current stream through c_void_p to the native launch. Eager first launch and sync precede capture. Clean timing retains graph and output tensor together; per-allocation driver readback and graph checksums are sensible synthetic numerical checks. The reader is not BF16 arithmetic and needs no model-output/serving qualification for this question.
- **Controls/order:** three independent allocations per dataset, O1/O2 ordinary A/A, C compressed; 3 datasets x 3 size prefixes x 2 U values, independently captured graphs. Source warm process and B1/B2 are fresh processes, 100 reps, forward/reverse alternation with opposite block starts. Same data seeds/distribution, reader, grid, stream and copy path are maintained. All 64 MiB bytes are checked before timings. Requested compression is the causal knob, but different returned granularity/placement can be part of its effect; random negative control is helpful and does not prove a compression counter result.
- **Cold order/P4:** `Timer.time_graph` enqueues sum of a 256 MiB ordinary buffer on the current stream, then start event -> graph -> end event -> sync. Flush is outside the measured event interval, and replay/flush share stream order. Actual flush implementation/residency and torch/static-cudart graph interoperability still require the first H200 execution. P4 B1/B2 JSON must contain exactly VALID; missing/INSUFFICIENT logs invalidate analysis. Logger window includes allocation/reference/numerics and both cold/no-flush timings; it is a coarse whole-process clock observation, not a timestamp-resolved proof for every microsecond replay. Clock-lock readback is root's precondition, not checked by this script. No P4/clock timing gate is necessary for the narrow availability probe.
- **Verdicts/floor/warm limits:** cold A/A 1.5%, FASTER upper CI <0.97, SLOWER lower >1.03, neutral interval inside band, two-block class agreement and control precedence match the prereg on finite well-formed inputs. Ordinary cold medians are floor-checked, C is deliberately exempt; below-floor language is INFERRED, not a measured compression ratio. Calibration defects prevent trusting those numerical comparisons yet. No-flush series is stored separately and does not drive the cold verdict. It is correctly described in source as whatever cache state previous replays left: **not guaranteed warm residency**, especially while alternating three distinct buffers; a no-flush-only difference cannot establish physical DRAM savings. The 1,000-resample fixed-seed bootstrap is deterministic, not additional independent H200 blocks.

Authoritative references checked: [CUDA 13.0 VMM API](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__VA.html) documents allocation/mapping/granularity/access/release; [CUDA 13.0 allocation-property structure](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/structCUmemAllocationProp__v1.html) describes compression as a hint and requires querying the resulting handle properties. This supports the code's eligibility readback, **not** a claim that the H200 granted or engaged compression.

## CPU evidence and pin closure

**MEASURED CPU-only:** existing `test_xp3_local.py` suite: **9/9 passed** (2.030 s reported by unittest). These are analyzer fixtures, not VMM, C ABI, real graph launch or hardware validation. Contrary to the KB's broader wording, this sealed test file contains no nsys-parser test; my separate fabricated-trace tests exercised the actual reporter.

Scratch evidence (local, deliberately outside git):

- `/tmp/xp3_review_sol_g1cALC/cpu_boundary_proofs.py` / `.txt`: actual probe/error/cleanup boundaries, actual analyzer invalid-data cases, actual do_nsys output-owner loss, LP64 layout mirror.
- `/tmp/xp3_review_sol_g1cALC/more_cpu_proofs.py` / `.txt`: actual nsys report with false flush predecessor and local timeout descendant experiment. Its first shell fixture failed because system Python lacked numpy; this was corrected to the existing judge interpreter, not treated as XP3 evidence.
- `/tmp/xp3_review_sol_g1cALC/more_cpu_proofs_gnu.py` / `.txt` and `shell_nsys_failure_v2_stdout.txt`: corrected sealed-shell-chain fixture, nsys failure ignored, and repeat local timeout experiment. Despite the scratch filename, timeout was uutils; no GNU/VM result is asserted.
- `/tmp/xp3_review_sol_g1cALC/supervisor_cpu_check.py` / `.txt`: new-session + unconditional killpg cleanup; child ignored TERM and survived neither deadline nor parent-early-exit cases.

Manifest anchor **640eda2ee675151778fd60ceb99c7faa** and **all 18 entries matched before review and after the CPU proofs**. Final after-write verification is recorded below. Relevant pins include helper source `a5168322489754108762f2e840bd32a4`, driver `48382dcfaa490b437c376713beeb3ec0`, analysis `534a48d878477c70f2d4edb4a0d964d1`, common timer `fc38eb1bd17cc038482fc82d725ab2e6`, reference `3e3b3ec15f2c257f486a5a93fa32b182` and checks `18be787582ff36b990f73f556ec897b3`. Full hashes remain in the anchored manifest. No sealed implementation was changed or self-approved, and no measurement run was started.

Final closure, **2026-10-31 14:08:59 UTC** (live `date -u`): manifest anchor unchanged and all 18 pinned entries **OK** after the review file was written. The inline invocation was parsed with Python `ast.parse` successfully; it was **not executed**. No C compilation or GPU/driver operation was used to establish these review results.
