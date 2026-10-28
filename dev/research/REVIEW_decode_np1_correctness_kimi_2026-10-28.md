# Pre-submit correctness review — `cand_vj_np1_frozen.py`

Reviewer: Kimi, independent of the Opus implementation lane  
Date: 2026-10-28  
Candidate: `problems/decode_layer/rebase/cand_vj_np1_frozen.py`  
Expected/observed MD5: `eb7250df366ed351cb548c64618dfbe0`

## Verdict: CLEAN WITH NITS

**No blocker found for the exact H200/sm_90a judged artifact.** The file regenerates byte-for-byte, the upstream body is intact, all 47 documented hunks are present, the added WAR fences are correctly placed, cooperative launches have occupancy guards and checked cooperative-launch results, the frozen choices are measurement-derived and deterministic, and the scored/nearby dispatch has valid backend routes.

The nits are the non-hard prepare deadline, incomplete hardware coverage of cooperative modes 2/0 and the non-PRMT-scale MoE build, and a confusing no-backend selection edge case. The already-documented upstream attention role-split aligned barriers remain the largest residual correctness risk, but there is no failing H200 result for this artifact and extensive passing eager/graph/soak evidence is reported. I do not classify that upstream risk as a submission blocker for this fixed target; it still needs a structural fix before regarding the kernel as generally portable or upstream-quality.

No `okc` command was used. No candidate/source file was edited. No H200 job was queued. Local validation was static/in-memory plus compile-only for sm_90a; there was no local GPU execution.

## Evidence checked

- Read `problems/decode_layer/rebase/NOTES.md` review guide and open risks, problem-specific `TASK.md`, `AGENTS.md`, `reference.py`, and `dev/kb/infra.md`.
- Ran `review_hunks.py`: its 47-row output matches the review guide.
- Ran the generator's `build` and `build_h1b` in memory, applied the frozen-header replacement, and compared the result to the on-disk file: **byte-identical**, MD5 above.
- Compared `cand_vj_base.py` after its license marker to upstream from line 2: **byte-for-byte equal** (665,201 bytes). Upstream SHA256 is `154943490e311b707029894968813e5372434dcbfa65ede868b26449d748a77f`, matching `SHA256SUMS`.
- Parsed the candidate successfully with Python `ast`.
- Compared the embedded license after removing comment prefixes with `h200/vjeux_cmp/vjeux/LICENSE`: **exact match**.
- Programmatically checked `NP_MM_PICK`: all 36 entries equal judge log `51158996ef974d4f` pass 1 plus upstream `PIN_PICK`.
- Checked the exact judge artifacts for `bdc0c72164684603`: 13/13, 2.0694739x, and prepare log 94.8 s; every MoE sweep row and attention selected cooperative mode 1.
- Compiled every extension for sm_90a, including the non-PRMT MoE fallback, with:

  ```bash
  NP_FALLBACK=1 OKC_MEM=12G OKC_NOLOCK=1 dev/gpurun timeout 1800 \
    .venv-judge/bin/python problems/decode_layer/rebase/compile_sm90.py \
    problems/decode_layer/rebase/cand_vj_np1_frozen.py att moe bfp fallback
  ```

  Result: exit 0, `COMPILE OK cand_vj_np1_frozen.py` (attention, four normal MoE builds, fallback MoE, bf16_proj). No `setmaxnreg`-ignored warning. The fallback's `moe_fused<true>` uses 255 registers and 8 B spills; `<false>` uses 255 registers, 280 B stack, and 4 B spills. At 256 threads, 255 registers fits one CTA/SM (65,280 registers), so the cooperative one-CTA-per-SM launch is resource-feasible.

The H200 gate/soak/sanitizer/forced-deadline results quoted in `NOTES.md` were reviewed as supplied evidence, not rerun independently.

## Findings and residual risks

| ID | Severity | Location | Finding | Submission impact |
|---|---|---|---|---|
| N1 | Nit | `cand_vj_np1_frozen.py:13644-13704`, `13710-13775` | The 300 s mechanism is an admission policy, not a hard deadline. The clock starts after initial weight repacking, timed-out non-daemon build threads continue, and bf16/Marlin work, warm-up, attention self-test, and guard checks have no end deadline. | Exact judge prepare is 94.8 s, so not a blocker. A much slower node can still exceed 300 s. |
| N2 | Nit / coverage | `cand_vj_np1_frozen.py:5017-5055`, `8898-8914`, `13924-13972` | Cooperative modes 2 and 0 have not run on hardware. Mode 0 restores the original branches, whose launch results are not checked immediately (MoE PDL and plain branches; attention plain branch). The prepare sweep does synchronize afterward, so a selected mode-0 launch is still validated before capture. | No scored-path issue: judge and dev evidence selected mode 1 everywhere. Recommended coverage commands are below. |
| N3 | Nit / coverage | `cand_vj_np1_frozen.py:8953-8958`, `9177-9185`, `13941-14022` | The non-PRMT-scale build compiles but has no H200 numerical run. Default `reference.generate_weights` uses positive normal E4M3 scales clamped to [8,448], so this is not expected on ordinary held-out seeds. | Defense-in-depth gap, not a blocker for the reference weight domain. Recommended coverage command is below. |
| N4 | Nit | `cand_vj_np1_frozen.py:14231-14243` | If `ma_ok` is false and `bank` is None, the three fallback assignments cycle back to `agent`; the intended `no expert backend` error is bypassed and missing agent state is used instead. | Only affects the case where no valid expert backend exists at all; it cannot turn a working judge configuration incorrect. It should still be simplified to raise the intended error. |
| R1 | Residual upstream risk | `cand_vj_np1_frozen.py:2007`, `2206`, `4214` | Warp-specialized flat attention reaches aligned whole-CTA `__syncthreads` from role-specific code/PCs. This is formally outside the aligned-barrier contract and synccheck reports it. The attempted non-aligned substitutions exposed worse WGMMA-PC errors and were dropped. | Not introduced by NotPellew and no wrong output was found on H200. Not a blocker for this fixed judge target on the present evidence, but not a proof of portability; a role-paired named-barrier redesign remains warranted. |
| R2 | Accepted upstream behavior | e.g. `cand_vj_np1_frozen.py:6406`, `6711`, `7529`, `1791-1804` | FP32 atomic accumulation makes replay bitwise nondeterministic and can flip near-tie routes. This is fresh computation, not cached/replayed output. | The task explicitly tolerates near-tie routing differences and relative-L2 output error. Reported replay checks pass; not gaming and not a blocker. |
| R3 | Validation limit | `problems/decode_layer/rebase/NOTES.md:168-171` | Racecheck does not model the TMA/mbarrier protocols. | Protocol inspection, added fences, synccheck/memcheck, and graph soaks are the available evidence; no additional blocker identified. |

## Hunk-by-hunk correctness assessment

### K1 — non-aligned WS_JOIN: pass

`cand_vj_np1_frozen.py:5615-5618` changes only barrier 2 from aligned `bar.sync` to non-aligned `barrier.sync`, retaining the `NTL` count and memory clobber. Compute warps and the helper warp arrive from different PCs, so the non-aligned form is the appropriate contract. The count remains a multiple of 32. No count, role, or arithmetic change was introduced.

### K2 — proxy fences and page-index fence: pass

Each insertion is after the last generic/ldmatrix read and before the CTA/warp release that permits the async refill. Every reading thread executes a fence; lane-0-only releases are preceded by `__syncwarp` where required.

| Site | Evidence and assessment |
|---|---|
| Attention page-index ring | `cand_vj_np1_frozen.py:2133-2194`: all producer threads finish `load_pages_t`, execute `fence_proxy_async`, then arrive at the producer named barrier before reuse. Correct WAR ordering. |
| MoE skinny rings | `6361-6371`, `6663-6675`: all compute threads fence after code/scale reads and before `CTA_SYNC`; refill follows the barrier. |
| MoE fat ring | `7241-7272`: fence follows both generic and WGMMA-path consumption before the CTA release/refill. |
| MoE WSB | `7465-7476`: every compute thread fences before the CTA barrier; thread 0 refills only afterward. |
| MoE per-warp WS release | `7479-7486`: all lanes fence, `__syncwarp`, then lane 0 arrives empty. |
| MoE WGS weights | `8139-8153`: all code/scale values are in registers, every lane fences and synchronizes, then lane 0 releases. The subsequent WGMMA reads the separate x stage, not the released weight slot. |
| sk2 escape correction | `10383-10398`: fence follows the last x load before empty arrival. Non-owned/router stages perform no ring reads and need no WAR fence. |
| sk2 UPW=1 / UPW>1 | `10436-10480`, `10501-10517`: all weight and x fragments are loaded before the fence/release. |
| sk2 fused router | `10528-10550`: all hi/lo and x fragments are loaded before the fence/release. |

The fences add ordering only; no counter, barrier phase, or arithmetic was changed. I found no new race or deadlock in these hunks.

### K3/K4 — cooperative launch, PDL, occupancy, extension names: pass with N2

- Attention computes occupancy for the actual flat/cooperative kernel and rechecks the selected ONE/SPEC instance (`cand_vj_np1_frozen.py:4959-5015`). Oversized grids clear `q.coop` and select the plain implementation before launch. Cooperative launch is restricted to `q.coop && !cl` (`5017`), so cluster grids are not mislabeled.
- Attention can carry cluster, PDL, and cooperative attributes in the enlarged three-element array and checks `cudaLaunchKernelEx` (`5027-5053`). Mode 2 suppresses PDL before attribute construction (`5018`). Although `p.pdlf` was assigned earlier (`4926`), the production build has `OKC_PDLKV=0` (`492-494`), so that stale field is unused; unconditional `griddepcontrol.wait` is explicitly a no-op for a plain launch (`1282-1287`).
- MoE launches exactly the host-supplied grid (the caller passes `state["nsm"]`, `14268`) with the cooperative attribute and checks the immediate launch result (`8872-8896`). Cooperative launch validates whole-grid residency; the eager sweep exercises both template instances and all builds before MoE graph capture.
- Cooperative modes 1/2 have checked launches. Mode 0 is the legacy path and inherits its unchecked immediate launch branches, mitigated during selection by `torch.cuda.synchronize` in the sweep.
- The `np1_` extension names at `5199`, `8990`, and `11654` prevent accidental reuse of unhardened builds. The alternate `_build/_module` attention stub is unreachable and has no call site.

### B1/B6 — frozen picks and environment hygiene: pass

`NP_TUNE=False` makes decode choices deterministic. The 36 `NP_MM_PICK` entries exactly match the judge's measured pass-1 table with upstream `PIN_PICK` applied. MoE, gluev2, and Marlin configurations also match the recorded tuner output. The bf16 choices are the measured sk2 winners, filtered through the self-test disabled set at `13754-13757`; a missing/disabled route falls back through `bfp__static_choice` to torch (`12300-12314`). These are legitimate timing-derived backend choices, not input- or judge-identity-dependent behavior. `bfp__SK2_DELAY=0` removes the environment-dependent delay (`9228`). Diagnostic flags remain off.

### B2 — nearby-shape bucketing: pass

`_bucket(T)` chooses the next tuned token count and caps at 256 (`12652-12660`). Dense and qkv picks now consult that bucket (`12671-12680`, `14127-14136`). A bfp pick above 32 becomes cuBLAS (`12673-12681`, `14129-14134`), and the pooler/router bfp branch is likewise capped (`14222`). MoE picks use the same bucket and chunk launches at 384 tokens (`14231`, `14261-14269`). No untuned T can select bf16_proj's untested gq/wide route through these branches.

### B3 — deadlines and backend fallbacks: pass with N1

- Attention/MoE build failures or lateness disable their components (`13686-13725`). Attention falls back to FA3, or to the existing Triton attention if FA3 is unavailable (`14143-14184`).
- bf16_proj preparation catches failure and leaves `st["bfp"] = None` (`12434-12442`). Dense then takes cuBLAS or Triton (`12667-12691`); qkv and pooler/router have equivalent guards (`14129-14136`, `14218-14227`).
- The Marlin bank is built whenever agent MoE is unavailable, regardless of the bank admission deadline (`13729-13734`). Agent and Marlin availability are rechecked at dispatch (`14231-14243`), subject to N4 in the impossible-both case.
- The supplied forced-all-deadlines-zero gate is evidence for the FA3 + Marlin + cuBLAS/Triton route. It does not establish cooperative mode 2/0 or non-PRMT numerical coverage.

### P1/B4/B5 — prepare self-checks: pass with coverage caveats

The MoE sweep covers tiny/tiny2/mid boundaries and both main template instances (`13941-13972`). The numerical MoE check covers build transitions, PDL vs non-PDL, and 384-token chunking through T=512, comparing against Marlin (`13986-14024`). A bad build is disabled only for its token range (`14238-14239`). The fused pooler/router check covers tuned and untuned small T and downgrades failing buckets to separate projections (`14027-14053`). Warm-up runs every tuned post-attention route before capture (`14056-14069`).

These checks do not prove every arbitrary input distribution, and MoE-check exceptions are not converted into per-build fallback as numerical mismatches are. They passed on the exact judge artifact and are adequate for the declared reference domain.

## Rules and precision review

- **No cross-call output caching/replay.** Persistent objects are weights, inverse-frequency constants, extensions, and reusable workspaces. Attention workspaces are documented and implemented as zeroed between calls (`5244-5254`, `1786-1804`); MoE uses double-buffered norm statistics and resets counters/flags around its grid barrier (`8531-8549`, `8609-8644`). These are scratch-generation protocols, not preserved outputs.
- **No work outside the timed call that computes an input answer.** Prepare performs weight repacking, synthetic-input compilation/timing/self-checks, and warm-up only. No `data` is available to prepare. Every kernel call allocates/fills fresh outputs from the current inputs.
- **CUDA-graph legality.** The `kernel_fn` path has no `.item()`, `.cpu()`, tensor printing, or CUDA synchronize. Host branches are on shapes/config/backend state, not tensor values. Launch-mode host setters affect capture-time attributes, which are then fixed in the graph.
- **Precision.** NotPellew does not change upstream arithmetic or storage precision: BF16 weights remain BF16 or the exact 12-bit-plus-escape representation, NVFP4 remains NVFP4, KV and permitted queries remain FP8, and router FP32 uses BF16 hi+lo with FP32 accumulation. FP32 atomics affect ordering, not the permitted storage precisions.
- **No harness/timing tampering.** No reference import, frame inspection, timing patch, loaded-module edit, network, or explicit process creation was found. `load_inline` is used for prepare-time extension builds. The remaining environment write selects CUDA architecture for compilation; the debug delay is pinned off.
- **Diagnostics.** `_TUNE_LOG=False`, `bfp_GEMM_DIAG=False`, `bfp_DIAG_LAYERS=()`, `FORCE_*` are None, and production CUDA diagnostic/no-compute switches remain at their defaults. No `_diag` output-discard path is active.

## Robustness on reference, held-out, and nearby shapes

- Scored and tested q_len 1/8 shapes use custom attention only after `_supported7` and `_att_fits7`; unsupported q_len, batch, page, or oversized-index configurations go to FA3 (`13856-13860`, `14098-14106`, `14123-14146`). If FA3 itself is unavailable, the existing Triton split-KV path remains.
- Nearby token counts inherit valid bucket choices. Above T=32 the dense routes are cuBLAS even when the frozen table says bfp. Above T=256 they inherit the 256 choices, also cuBLAS for the relevant projections.
- MoE handles all build boundaries and arbitrary larger T by 384-token chunks; the numerical self-check explicitly exercises 385 and 512.
- Page 16/64, kv_scale variants, long contexts, outliers, and >384-token cases are included in the supplied gate. Nothing in the hardening introduces a special case for judge seeds, exact scored inputs, or captured outputs.
- The prepare limit is the only material operational caveat (N1). It is not a hard 300 s guarantee, but the exact judge measurement has large headroom.

## Apache-2.0 compliance

Section 4(a)/(b) is satisfied: the file has prominent upstream attribution and a NotPellew change notice at `cand_vj_np1_frozen.py:1-8`, followed by the complete Apache-2.0 text at `10-210`. The embedded text exactly matches the upstream LICENSE. The upstream body begins after the marker at `212` and is byte-identical from upstream line 2. The local provenance record identifies commit `3fa2f6b8c529a1107581dda54cfbb0b818223437` and no NOTICE file. No additional third-party module was adopted in this candidate.

## Optional H200 coverage commands (not run)

These are only needed to close N2/N3 before relying on those defensive paths; they are not required for the verdict on the judged mode-1/normal-scale artifact. They create lab copies, leaving the frozen candidate unchanged.

### Cooperative modes 2 and 0, eager plus graph

```bash
python3 - <<'PY'
from pathlib import Path
root = Path('problems/decode_layer/rebase')
src = (root / 'cand_vj_np1_frozen.py').read_text()
assert src.count('for mode in (1, 2, 0):') == 2
for mode in (2, 0):
    (root / f'lab/v_coop{mode}.py').write_text(
        src.replace('for mode in (1, 2, 0):', f'for mode in ({mode},):'))
PY
bash h200/devbox_ensure.sh && bash h200/remote_dev.sh sync --host okc-h200p problems/decode_layer/rebase
bash h200/remote_dev.sh queue okc-h200p -- python3 problems/decode_layer/rebase/gate_vj.py problems/decode_layer/rebase/lab/v_coop2.py tests,extra
bash h200/remote_dev.sh queue okc-h200p -- python3 problems/decode_layer/rebase/gate_vj.py problems/decode_layer/rebase/lab/v_coop0.py tests,extra
```

### Non-PRMT scale bytes, including tiny2 suppression and MAIN_FALLBACK

```bash
python3 - <<'PY'
from pathlib import Path
root = Path('problems/decode_layer/rebase')
src = (root / 'gate_vj.py').read_text()
old = '    weights = reference.generate_weights(reference.WEIGHTS_SEED)\n'
new = old + ('    weights["w13_sf"].view(torch.uint8).reshape(-1)[0] = 0\n'
             '    weights["w2_sf"].view(torch.uint8).reshape(-1)[0] = 0\n')
assert src.count(old) == 1
(root / 'gate_nonprmt.py').write_text(src.replace(old, new))
PY
bash h200/devbox_ensure.sh && bash h200/remote_dev.sh sync --host okc-h200p problems/decode_layer/rebase
bash h200/remote_dev.sh queue okc-h200p -- python3 problems/decode_layer/rebase/gate_nonprmt.py problems/decode_layer/rebase/cand_vj_np1_frozen.py tests,extra
```

The second gate forces `_MA_SFX=()`, checks against the same mutated reference weights, and covers the main fallback plus T>384 chunking (the extra set includes T=512).
