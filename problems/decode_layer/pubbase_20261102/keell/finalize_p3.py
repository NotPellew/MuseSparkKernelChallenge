"""Retain final resource accounting and append the requested v3 audit section."""
import pathlib,json,hashlib,subprocess,collections
r=pathlib.Path(__file__).resolve().parent
read=lambda n:json.loads((r/n).read_text())
p=r/'cand_keell_p3.py';md5=hashlib.md5(p.read_bytes()).hexdigest()
assert md5=='fd7092e0fd372d4fe40daba6927104f1'
s=read('P3_SOURCE_SCREEN.json');h=read('P3_HOST_LAUNCH_SCREEN.json');c=read('P3_SEMANTIC_SCREEN.json')
for j in (s,h,c):assert j['verdict']=='PASS' and j['candidate_md5']==md5
stock=read('cand_keell_p3.preflight.json');extra=read('extra_preflight_p3.json')
assert stock['verdict']=='WARN' and {f['kind'] for f in stock['flags']}=={'fence'}
assert extra['verdict']=='PASS' and extra['candidate_md5']==md5
adms=read('P3_STOCK_ADMISSIONS.json');oldadms=read('P3_STOCK_ADMISSIONS_before_dense_inline_fix.json')
oldextra=read('extra_preflight_p3_before_dense_inline_fix.json')
compiles=len(adms)+len(oldadms)+extra['compile_processes']+oldextra['compile_processes']
assert compiles==40
minimum=min([a['memavailable_kb'] for a in adms+oldadms]+[b['MemAvailable_kB'] for j in (extra,oldextra) for b in j['builds']])
utc=subprocess.check_output(['date','-u','+%Y-%m-%d %H:%M:%S UTC'],text=True).strip()
out=dict(recorded_utc=utc,candidate_md5=md5,source_bytes=p.stat().st_size,
 stock_preflight_verdict=stock['verdict'],stock_flags=dict(collections.Counter(f['kind'] for f in stock['flags'])),
 expanded_verdict=extra['verdict'],final_stock_nvcc=len(adms),final_expanded_nvcc=extra['compile_processes'],
 actual_nvcc_invocations_all_drafts=compiles,actual_failed_nvcc_invocations_all_drafts=sum(not b['ok'] for b in oldextra['builds']),
 actual_host_gpp_invocations=h['host_gpp_invocations'],actual_dev_gpurun_scopes=4,minimum_native_compiler_memavailable_kb=minimum,
 maximum_concurrent_native_compilers=1,MAX_JOBS=1,OKC_SKIP_STALE_LOCK_CLEANUP=1,memory_cap='8G',swap_cap=0,gpu_launches=0,
 ast=True,py_compile=True,source_delta_and_reproduction=True,host_mock_cases=len(h['cases']),boundary_and_dispatch_cases=len(c['rows']),
 actual_dynamic_smem_occupancy='UNMEASURED',cuda_runtime_combined_cooperative_pdl_acceptance='UNMEASURED',
 h200_numerical_correctness='UNMEASURED',queued_2000_replay_soak='NOT RUN',runtime_speed='UNMEASURED',tvm_host_abi_link='NOT TESTED',
 prior_sources_unchanged=s['prior_sources_unchanged'],
 retained_failures=['extra_preflight_p3_before_dense_inline_fix.json','extra_preflight_p3_before_dense_inline_fix.log','cpu_screen_p3_source_screen_false_positive.log'],
 limits='Source, device-only compilation and CPU mock/interpreter evidence; no independent review or device-execution qualification.')
(r/'VERIFICATION_P3.json').write_text(json.dumps(out,indent=2)+'\n')
section=f'''

## v3 fixes — `cand_keell_p3.py`

Written {utc}, after `date -u`. This section supersedes v2 readiness language: Kimi's `REVIEW_kimi_p2.md` correctly identified four active WGS blockers. **Implementation/local screens complete; independent review and native execution qualification remain outstanding.** P2 is preserved byte-for-byte at `9d218a411f2c55f4914443be2d1aa5a2`. P3 is **MEASURED artifact MD5 `{md5}`**, **{p.stat().st_size:,} bytes**, below the stock 1,000,000-byte limit.

Task-authored writes and compiler scratch are confined to this directory. No OKC, git, box, installation, child agent, or GPU-kernel execution occurred. Required `dev/gpurun` shared-lock operations are the only runner-managed changes outside it. `make_keell_p3.py` refuses a different p2 hash or an existing destination; `P3_CHANGES.json` and `cand_keell_p3.diff` enumerate the edits. `P3_SOURCE_SCREEN.json` proves both the generator and ordered change log reproduce final p3 exactly. The only Python AST changes are the four native source constants `ATT7_CUDA_SRC`, `MOE_CUDA_SRC`, `bfp_TMA_SRC`, `bfp_SK2_SRC`; Python arithmetic, precision boundaries, layout policy and dispatch are identical to p2.

### Every changed site and CLAIMED cost

All line numbers in this table refer to final p3. Runtime costs are **CLAIMED mechanisms, not measured microseconds**; no speedup is claimed.

| P3 site | Change and reason | CLAIMED cost |
|---|---|---|
| 2-4 | Header records v3 synchronization changes and retention of v2 boundaries. Attribution/license remain intact. | No device cost. |
| 5806, `wgs_xproducer` | Lane 0 executes `fence.proxy.async.global` after xA/xB acquire predicates and before every bulk copy. This covers both phases, including later stages of a previously acquired xA job. Generic acquire alone does not supply the proxy handoff. | One consumer proxy fence per x stage; latency UNKNOWN. |
| 5855, `wgs_gather` | Every xA-writing thread fences after its stores, before `CTA_SYNC` and lane-0 release publication. This is not a lane-0-only writer fence. | One writer proxy fence per gather participant; latency UNKNOWN. |
| 5930, `wgs_epi_tile<false>` | Every xB writer fences at the common epilogue exit. Direct-unit and split-finisher callers both use this function before their warpgroup barrier and `doneAs` publication (5951 / 6007). No fence is added to the PB=true FP32 y path. | Proxy fence per phase-A tile; no extra launch, latency UNKNOWN. |
| 6066-6069, `wgs_seg` | Replace lane-0-only weight-slot arrival with an all-lane full shared proxy fence, then `__syncwarp`, then lane-0 arrival. Orders every generic code/scale read before async slot refill. | Full proxy fence plus warp join per released weight stage; latency UNKNOWN. |
| 6589, B4FIN | Poll until `ld_acquire(cp) >= target`, removing the 4,000,000-poll fallthrough into y/partial reads. | Removes counter/limit work. Healthy-path time UNKNOWN; a missing publication now waits for an external watchdog, never returns unready output. |
| 6647, WGSFINSS | Same predicate-only readiness repair for the main finalizer. | Same as B4FIN. |
| 6890-6925, `okc_run` | Check both dynamic-smem attribute results and both occupancy queries with actual `NTL` and `okc_smem_bytes()`. Check current device matches x, query its SM count/cooperative support, bound positive grid by the selected variant's occupancy times SM count, always set the cooperative attribute, preserve optional PDL, and check `cudaLaunchKernelEx` status. No plain-launch fallback. Checks run on each host invocation, avoiding a process-wide/device-stale approval cache. | Additional host API work at prepare/capture/eager invocation, outside device graph replay. Cooperative scheduling/overlap effect UNKNOWN. |
| 1992-1994, attention L=1 WS stage release | Full shared proxy fence on every reader before existing warp join / empty-slot arrival. The arithmetic already consumes V/K fragments before release; this makes the proxy ordering explicit. | One extra shared proxy fence per WS tile; latency UNKNOWN. |
| 2333-2335, attention L=8 WS stage release | All-lane full shared proxy fence + warp join before lane-0 empty-slot arrival. WGMMA completion orders its async K reads but is not a substitute for ordering generic V conversion reads. | One fence and warp join per WS tile; latency UNKNOWN. |
| 3612-3627, attention host launch | Discovered the same grid-progress issue outside MoE: non-cluster attention grid-barrier instances had only a theoretical residency test and an ordinary launch. Select cooperative launch for `q.coop && !cl`, check support, selected-kernel smem attribute and actual occupancy/grid bound on the current device. Existing cluster paths keep cluster launch semantics. | Host checks outside graph replay; cooperative scheduling cost UNKNOWN. |
| 3635, 3649-3656, attention launch attributes/status | Grow the launch array to three entries, retain PDL, append cooperative when selected, and check the extended-launch result. Cluster/PDL launches also gain the error check. | Host bookkeeping; graph scheduling effect UNKNOWN. |
| 7604, `skinny_tma_kernel` | Every generic weight reader executes a full shared proxy fence before existing warp join and early empty-slot release, before weight decoding/MMA consumes the register values. | One shared proxy fence per stage; latency UNKNOWN. |
| 8400, `sk2_kernel` UPW=1 | Same repair for early generic LDS/LDSM x/weight release before decode/MMA. The inline instruction is deliberately self-contained: DE-QKV and fused-router builders do not include the helper used by the main dense builder. | One shared proxy fence per early stage release; inherited by DE/fused dense source generation. Latency UNKNOWN. |

These WGS edits are in the single active `MOE_CUDA_SRC`, used by both final `main` and `b4` dispatch keys. They therefore apply to **main/B4FIN x SC6/plain scale**, not just one copied specialization. Stock preflight covers main plain-PRMT; the expanded screen covers SC6 main, SC6 B4FIN, plain B4FIN, and explicit SC6OFF main/B4FIN. `P3_SOURCE_SCREEN.json` also checks the exact emitted WGS sources contain all four repairs. The non-PRMT state still uses the unchanged Marlin-only fallback; no second weight layout or legacy helper path is enabled.

### PDL plus cooperative answer

**Retain both attributes in one `cudaLaunchKernelEx` configuration.** With PDL enabled, MoE uses two entries: programmatic stream serialization allowed = 1, cooperative = 1. With PDL disabled it still has cooperative = 1. This matches the combined launch in `stack/stack10/cand_stack10.py:9148-9165`, and the reviewed sibling MoE source at `problems/moe_w4a16/pubbase_20261102/keell/cand_keell_p.py:3153-3166`.

NVIDIA documents [cooperative and programmatic serialization as launch attributes](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__TYPES.html), and [the extended driver launch semantics for both](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EXEC.html). Neither reference documents mutual exclusion. **SOURCE/API inference:** composition is supported; no PDL-disable trade-off is required here. CUDA 13.0.88 parses/compiles these launch instantiations, and the CPU test exercises attribute construction in the verbatim WGS host tail. **Not measured:** actual H200 driver acceptance/capture/execution of this combination.

[PDL overlap is opportunistic](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html). A resident cooperative grid may reduce or eliminate prologue overlap when upstream work occupies needed resources. Correctness does not depend on overlap: the existing `griddepcontrol.wait` remains, and a refused combined launch raises. There is no silent plain fallback or retry. All original MoE launch-dependent triggers and waits are retained.

### Attention/dense screen beyond the changed sites

- Attention's current-call cache writes are not fed back through TMA: producer cache reads stop at `cache_end = min(end, seq)` (1240,1384), and newly appended rows are patched from CTA-local `S.kn/S.vn`. Existing per-writer shared proxy fences cover Q/K staging and V transpose before async WGMMA readers (1350,1861,2301,2318). No additional active generic-global-to-TMA publication was found there.
- Dense's other release classes were distinguished from the two early releases above: SK2 UPW>1 and FP32 fused-router paths consume loaded fragments in synchronous MMA/FMA work before hand-back; escape correction paths consume owned x loads in FMAs, and skipped stages read no ring data; SS/RS-WGMMA previous-stage releases follow `wg_wait<1>` and explicit register dependencies (8005,8852,9226). WGMMA completion is used only for its own async-reader lifetimes, not as a generic LDS completion substitute.
- Active dense mbarrier waits loop on readiness (7357 and the sleep-loop helper). Attention's active bounded guard calls `spin_fail()` -> `__trap()` (252-254), rather than consuming unready data. Dormant rs128 zero polls likewise trap (15767,15851).
- **Dormant hazards are still visible:** attention's `OKC_SPINDBG=0` branch (2861) contains a diagnostic break; `_df_patch` (12700) has a bounded fallback in the legacy alternate MoE source. Neither is selected by final prepare/timed dispatch; they were not rehabilitated. Enabling those experiments requires another audit. This patch does not claim that every retained upstream experimental source is safe.

### MEASURED local verification and retained failures

- **AST + py_compile PASS**; CPU boundary/dispatch regression PASS ({len(c['rows'])} cases) in `P3_SEMANTIC_SCREEN.json`. As in v2, the interpreter uses a test-process-only BF16 RN conversion model because installed Triton's interpreter truncates that conversion. No installed package or candidate code is patched by that model; this is CPU evidence, not CUDA numerics.
- **Exact source delta/reproduction PASS**, `P3_SOURCE_SCREEN.json`: four native source constants only; all earlier candidates' hashes reasserted; five expanded emitted WGS variants checked.
- **WGS host-tail control PASS**, `P3_HOST_LAUNCH_SCREEN.json`: {len(h['cases'])} cases using verbatim p3 host-tail code and CPU CUDA mocks, testing small/large variant selection around M=64, PDL off/on, actual-smem query arguments, grid bounds, attribute/query failures, unsupported cooperation/device mismatch and launch refusal. One g++ build; **no CUDA API/device acceptance claim**.
- **Stock preflight vs `--base cand_keell_p2.py`: WARN**, `cand_keell_p3.preflight.json`, `preflight_p3.log`. All device translation units compile; **{len(stock['flags'])} flags, all `fence` count changes** from the required added fences. No new spill, occupancy-drop, instruction-growth, SETMAXREG-loss or LDS-after-arrive flags. The stock verdict is preserved, not relabelled PASS. Nine actual unique nvcc compilations in this final comparison.
- **Expanded compile PASS**, `extra_preflight_p3.json` / `.log`: all eleven device TUs, including SC6/plain/B4FIN/SC6OFF combinations, DE-QKV, fused FP32 router, standalone FP32 router, graft b1 and dormant b2/SL sources. Declaration-only TVM host shim retained: **TVM ABI/link not tested**. The p3 wrapper now exits nonzero on a compile FAIL; its inherited predecessor returned zero even when its JSON said FAIL.
- **Retained initial-draft compile failure:** MD5 `558751cce9b9d1fd1bafbc983a501a2e` compiled stock but failed DE-QKV/fused-router because the shared-fence helper was absent in those builders. Final p3 uses inline fences at both dense sites. All first-round JSON/logs, emitted sources and SASS are preserved with `_before_dense_inline_fix` names. That round consumed 9 stock + 11 expanded nvcc invocations, including two failed compiles. No candidate execution was retried.
- **Retained CPU-screen harness failure:** `cpu_screen_p3_source_screen_false_positive.log`. The first source screen searched indiscriminately for `4000000`, also matching a harmless `wgs_wait` diagnostic tag (`4000000 + seq`); `wgs_wait` discards that tag and waits on the predicate. The corrected screen checks the actual `n < 4000000` timeout expression. This failure occurred before any host compiler or arithmetic test; final candidate bytes did not change.
- **Resource accounting:** `VERIFICATION_P3.json`; four sequential `dev/gpurun` scopes (two compile scopes, two CPU-screen scopes), **{compiles} actual nvcc invocations** over both drafts, **one host g++ invocation**, zero GPU launches, maximum one native compiler at a time. Every native compiler admission checked `MemAvailable >= 10 GiB`; minimum **{minimum:,} KiB**. `MAX_JOBS=1`, `OKC_SKIP_STALE_LOCK_CLEANUP=1`, shared GPU lock, default 8G scope cap and no swap. Final native screens consumed 9 + 11 compilations. Source, logs and SASS remain local.

**Unresolved:** actual H200 occupancy/support and combined cooperative+PDL launch/capture acceptance, end-to-end numerical correctness (including SC6/plain and Marlin states, zero-local/skewed routes and split contributors), required 2,000 queued-versus-synced graph replays per scored shape, cold prepare/total judge duration, TVM host ABI/link, runtime delta and TP8/EP8 serving. The attention launch/slot changes must be included in the soak. No runtime measurements exist here, so there is no fabricated per-operation time ledger or lane diagram. This artifact awaits independent review of the exact MD5; it is not a check/submit/box authorization.
'''
audit=r/'AUDIT_sol.md';assert '## v3 fixes' not in audit.read_text()
with audit.open('a') as f:f.write(section)
print('Final audit and VERIFICATION_P3.json written',utc,md5)
