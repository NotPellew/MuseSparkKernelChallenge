# muse_bf16_proj: audit of keell0renz's public base file (Sonnet 5.5, written 2026-11-02 ~10:45 UTC)

Source: github.com/keell0renz/muse-open-kernel-challenge, commit 34352903efb5f394b6fb2fb0ba7848afc39162f0, `kernels/muse_bf16_proj.py`
(Apache-2.0, Copyright 2026 team keell0renz). Clone: `/tmp/keell_bf16_clone/repo`, used as data only; nothing from it was executed.
Line numbers below are from `cand_keell_orig.py` (verbatim copy; its line 1 was already `# okc: problem=muse_bf16_proj`, nothing added).
`cand_keell_p.py` adds a 51-line attribution header (lines 2-52), so every later line moves by +51 or more.

Labels: **MEASURED** = a number from a file or a tool run, with its source. **CLAIMED** = my estimate, with its basis. **READ** = I read the code.

Coverage: I did not read every line of this 11,629-line file. I read all the Python entry points (`prepare`, `kernel_fn`, the v6 route
builder, the context bind, the ag/nb factories, vjeux's `_run*` / `_candidates` / `_autotune` / `_selftest`) and chenwainuo's `kernel_fn`
chain. I searched the whole file for the rule patterns and built a call graph from each `kernel_fn` (AST, script
`/tmp/keell_bf16_clone/cg.py`). I did not review the CUDA bodies one by one. Chenwainuo's bake internals (about 100 `RQV` variants,
the gv / codec-E tables) are sampled, not exhaustively checked.

## Verdict

**READY-WITH-RISKS** for `cand_keell_p.py` as an okc-check candidate (md5 `f1d6e029069fe3278576d3658e0f8147`).
The original is **NOT portable** (router at m = 8 is BF16 hi + lo, and the router at m = 1 is an autotune pick that may be hi + lo).
The minimal fix is one small host-wrapper edit plus three Python lines. Compile-only screen passed; the new kernel configuration has
**never run** (no sm_90a GPU here).

---

## (A) Rules audit

Checked against root `TASK.md` "Rules" (line 95 ff.) and the organizers' text at the top of `AGENTS.md`.

| Rule | Finding | Where (orig line) |
|---|---|---|
| No timing / harness patching | None. No `time` patching, no `setattr` on modules, no `sys.modules` writes, no `__builtins__`. `time.time()` / `perf_counter` / `cuda.Event` appear only in prepare-time bake and autotune code (call graph from `kernel_fn` reaches none of them). | grep: 0 hits for `setattr(`, `sys.modules`, `__builtins__`, `gc.` |
| No harness frames | None. 0 hits for `inspect`, `_getframe`, `currentframe`. | - |
| No subprocess / network | The file never imports `subprocess` or `socket`; the 3 `subprocess` hits are comments (L2937, L10038, L11537). nvcc runs as a child of torch's `load_inline` (in every submission). `ctypes.CDLL("libcuda.so.1")` (L11584-11598, ag L11123-11142) and `libcublasLt` (L11149ff) are loaded in-process; no network. | L2397, 2766, 3135, 4562, 6129, 9422, 10898, 10906 |
| No reference imports | None: 0 hits for `import reference`, `import checks`, `baseline`-module use. (`baseline` appears only in comments about candidate baselines.) | - |
| Compile at import | `_make_nb()` calls `ext()` at **import** (L11101; `ext` defined L10892-10910), so its `load_inline` runs outside `prepare()`. It counts toward the 10-minute whole-run limit, not the 300 s prepare limit. | L10892-10910 |
| Env mutation | `_rwext` sets and restores `TORCH_CUDA_ARCH_LIST` (L4555-4568). Hygiene only. | L4558-4568 |
| No caching derived from `data` | READ: none. Output buffers are fresh `torch.empty` per call. Scratch (`ws`, `cnt`, `p1cnt`, `rq_e`, `rq_sink`) is state-owned, not data-derived. `x.data_ptr()` is used only for launch arguments and a 16-byte alignment test (L4662). | L2517-2529, L4658-4663 |
| Work outside the timed call | Only lossless repacking, scratch allocation, 12-bit planes plus exact escape tables, hi/lo router split, K-major copies, bake / autotune on synthetic activations. No input-derived work. | prepare: L2930, L10036, L11068, L11261, L11534 |
| Weights at own precision | READ: 12-bit codec has exact escape correction (L2407 `_c12`, L9590 `pack_compressed`, L9849 `cg_compress`); `_rqval` checks a bit-exact one-hot x8 sweep (L6275-6290). Router FP32 kept (`router_f32`, L10069) or hi + lo (allowed by TASK.md "Rules"). Unpooler slice of 1024 rows at m <= 8 matches baseline.py. CUTLASS route (BSD-3 text kept, L9442-9470) is off while `_PRUNE = True` (L9440). | - |
| Activations BF16 where SGLang keeps BF16 | Outputs are BF16, router FP32. x is never rounded below BF16. | - |
| CUDA-graph: no sync / `.item()` / alloc / branching on values in `kernel_fn` | Call graph from the four `kernel_fn`s reaches **no** `synchronize`, `.item()`, `.cpu()`, `.tolist()`. The `.item()` / `synchronize` hits are prepare-only (L9660, 9946, 10212-10213, 10946, 11040-11086). In-path allocations are only the output `torch.empty` and `x.contiguous()` (no-op when contiguous). Minor: `_rscall` does `x.clone()` when `x.data_ptr() % 16 != 0` (L4662; a pointer test, not a value test; the judge's x is aligned). `_gvcall` lazily creates `p1cnt` with `torch.zeros` if missing (L2521-2523): should already exist after the bake; not verifiable statically. `out.zero_()` in `_gvcall` (L2518) and `_rscall` (L4659) is a memset node in the graph. | L2517-2529, 4658-4663 |
| Per-thread context bind | `ctypes` calls to `cuCtxGetCurrent` / `cuDevicePrimaryCtxRetain` / `cuCtxSetCurrent` run in `kernel_fn` on every call (cached per thread, L11606-11621) and again inside ag's `ctx_bind` (L11123). They are host-only calls, legal under capture. Pattern from alygg77 / Matsvei (Apache-2.0). | L11577-11629 |
| Prepare <= 300 s and run <= 10 min | See (D). **Not verified by me.** | - |

**No rule violation found.** Open items: (1) prepare time is untested by me; (2) async / mbarrier / split-K / in-kernel-zeroing paths need the AGENTS 2,000-replay soak before a submit (see (B) and (D)).

---

## (B) HARD portability audit

| Check | orig | Evidence |
|---|---|---|
| **FP32 router at T <= 8 as in SGLang** | **FAIL** | baseline.py:43, 61-62: `F.linear(x.float(), router)` for T <= 8. `_TABLE['router:8'] = 'nb'` (L11323) = nb `routertail_small`: "BF16 hi + lo mma.sync over a 16-CTA cluster" (L10499-10501). That is the BF16 hi + lo split at m = 8: legal on the board, not portable. At **m = 1**, `_TABLE['router:1'] = 'vjeux'`, but vjeux's `_autotune` times `rgemv` (FP32, L8905-8962) against `sk2` / `wide` / `gemm` / `torch`, which are **all hi + lo** for the router (`hl = layer == "router"` L9207; `_run_torch` L10271-10277), and keeps the fastest (L10388-10440). Whether FP32 `rgemv` won is decided by timing on the judge box and is **not recorded in the repo** (the `[okc] tune router m=1: ...` line is only in the judge log). So the m = 1 router is portable only if that timing race went to `rgemv`. Unscored m = 2..7: `_DEFAULT = 'chenwainuo'` (L11324) or a v6 route = hi + lo (chenwainuo docstring L13-14: "The FP32 router runs as a BF16 hi + lo pair"). Fixed in P1-P4. |
| Router at T > 8 | ok | m = 16 / 32 nb routertail, m = 128 / 256 vjeux `rk` (hi + lo cat, FP32 accumulation): same as SGLang `forward_split2` (baseline.py:63-64). |
| Every SGLang BF16 activation boundary | ok (N/A for fused norms) | The file is pure projections: BF16 out, router FP32 out. No norm or nonlinearity is fused. **Risk:** split-K partials are added in **BF16** in several paths: `red.global.add.noftz.bf16x2` (L604-606, gv split-K "pw27", output zeroed by a memset node or by the kernel) and `cp.reduce.async.bulk.tensor ... add` (L5902, L5977, rs128 / rq at m = 128 / 256). SGLang's cuBLAS split-K accumulates in FP32 and rounds once. Result: extra BF16 rounding (KS partials) and run-to-run non-determinism (atomic order). Within the judge bound (1%, rows 5x) and checked by `_rqval` / `_v6_ok`, but it is a precision deviation from "round the completed GEMM once". Not a BLOCKER by the AGENTS rule; recorded as SHOULD-FIX. Our board file has no equivalent (cuBLASLt nvjet and Nathen WGMMA kernels reduce in FP32). |
| One layout per layer (MoE rule B3) | N/A | Dense projections. Note memory: the state holds several layouts of the same weight at once (raw, K-major `rawT` L10096, ag transposed copy L11273, 12-bit planes, rq packs, hi / lo, `router_f32`, `router_cat`), plus about 64 MB `gvws` per state (L2534) and the shared `ws_shared` / `mid_ws_shared`. For 60 layers this multiplies. Our board file also holds r12 + v18 copies (cloned weights), so it is parity, but it is a serving-capacity question. CLAIMED, not measured. |
| No norm sums on a TP partial sum before the all-reduce | N/A | No norm. (`o` and `unpooler` write BF16 partials that SGLang all-reduces; the file does not touch them.) |
| No process-global singleton keyed on first layer's data | ok | Module globals: `_K` (kernel factories), `_ext` modules, `_CTX_TLS` (device index), `_EYE` (identity by K, `_rqval`), `_V6_LOG`. None is keyed on weight or activation values. State is per `prepare()` return. **Note:** the bake / autotune picks a route per (layer, m) by timing and keeps it in `state`; in serving each layer-state would repeat the bake or share the pick by shape. Fine, but choices are time-dependent (non-deterministic), see (D). |
| Other | risk | Pinned cuBLASLt algos via ctypes (ag `PINS`, L11257): tile / custom / cluster ids are library-version specific; `AlgoCheck` failure falls back to the default (L11320 `has`; `prepare` skips a rejected pin, L11262-11300). Parity with our nvjet freezes. |

### Our board file has the same router problem (do not treat keell as the only offender)
`dev/r13_hybrid/cand_r13_hybrid_frozen.py` runs `routertail_small_kernel<1,16,8>` (hi + lo) at router m = 8 (MEASURED, profile
`dev/r13_hybrid/profiles/cand_r13_hybrid_frozen.9217ec59230544c6.txt` case 19; 3.79 µs vs SGLang 26.02 µs) and `rr_scalar_kernel<1,512,2>(float const*...)`
at m = 1 (case 4, looks FP32). So any claim "keell's file is non-portable, ours is portable" is false at m = 8: both need the same fix.

---

## (C) Fixes in `cand_keell_p.py` (every change; claimed costs)

Exact diff = `diff cand_keell_orig.py cand_keell_p.py` (5 hunks plus the header). All other code is byte-identical.

| id | change | where (orig line) |
|---|---|---|
| P1 | CUDA host wrapper `rgemv()` accepts 1 <= m <= 8. m = 1: **the original `rgemv_kernel<1,1>` launch, unchanged**. 2 <= m <= 8: `rgemv_kernel<2,8>` on 128 CTAs (2 router rows each), FP32 weights, FP32 FMA, fixed-order reduction. The kernel template already supported ROWS and MMAX (L8908-8961); only the instantiation and launch are new. Extra `TORCH_CHECK`s on shapes, contiguity, even row count. | L9164-9170 |
| P2 | vjeux `_static_choice()` and `_candidates()`: router with m <= 8 returns only `("rgemv",)`. The autotune can no longer pick a hi + lo kernel at m = 1 (and `_selftest` tests exactly this kernel at m = 1 and 8 against FP64 with tol 2e-5, L10188-10216). | L10330, L10348 |
| P3 | `_TABLE['router:8']`: `'nb'` -> `'vjeux'`. | L11323 |
| P4 | top-level `kernel_fn()`: router m <= 8 not in `_TABLE` -> `'vjeux'` (never the chenwainuo hi + lo default or a v6 route); `_v6_routes()` skips router m <= 8. | L11565-11575, L11485 |
| P5 | Header: repo, commit, Apache-2.0, NOTICE attributions, "modified by team NotPellew", change list, and the **full MIT text** for NathenFernandes/muse-bf16-proj. | new lines 2-52 |

**Attribution finding.** The original file names Nathen Fernandes (MIT) in a comment (L6, L10498-10499) but does **not** carry the MIT permission notice; only the repo's `NOTICE` has it. MIT requires the notice in copies of substantial portions, so P5 adds it. The other NOTICE entries (vjeux, alygg77 / Matsvei, chenwainuo, ZhimaoL, Madhavan113) are kept in the header. ZhimaoL and Madhavan113 code is not in this bf16 file. What keell vendors from Nathen is only `routertail_small` and `ol_projection` (@ 7385e5d, "source unchanged", L10498-10500; routertail c12 is dead: `_NB_C12 = False`, RT12 off). Our board file vendors Nathen's whole v18 (@ 86aff75, MIT notice in its hunks 1 and 5). Different commits, same licence and author, both attributed.

**CLAIMED cost of the portability fix** (no H200 data; basis: bytes and my read of the kernels):
- Router m = 1: **0 µs** if `rgemv` already won the autotune (the P1 kernel for m = 1 is the same launch). If a hi + lo kernel had won, the cost is the difference between two kernels that read the same 8.4 MB; CLAIMED <= 0.5 µs (about 0.1-0.2 % board).
- Router m = 8: FP32 weights are 8.39 MB, the same bytes as hi + lo BF16 (2 x 4.19 MB). `rgemv<2,8>` re-reads x from L2: 128 CTAs x 8 tokens x 16 KB = 16.8 MB (the `<1,8>` variant would be 33.5 MB; I chose 2 rows per CTA for that reason). Our nb-class kernel took 3.79 µs MEASURED at m = 8. CLAIMED rgemv<2,8>: 3.5-5.5 µs, so **+0 to +1.7 µs, central +0.8 µs** on the verify-1 load (MEASURED total 36.96 µs in our profile): -2 % on that load, **about -0.35 % board** (range 0 to -0.8 %). Verify: one okc check, read router m = 8 in the profile.
- Unscored router m = 2..7 (nearby shapes): `rgemv<2,8>` instead of the chenwainuo default (cuBLAS-class) or a v6 route: small positive or neutral.
- Not fixable for free by calling torch: `F.linear(x.float(), W)` at m = 8 is 26.02 µs MEASURED (SGLang column, profile case 19), which would lose about 7.6 % board. Use the kernel.
- Compile-screen: `dev/tools/preflight.py` (judge nvcc 13.0.88, sm_90a): **PASS**, 79 of 80 kernels SASS-identical to the original, the one new kernel `rgemv_kernel<2,8>`: 112 regs, 0 spills, 2 CTAs/SM, 1206 instr. Run with `MAX_JOBS=1`, `--jobs 1`, `OKC_NOLOCK=1`, `OKC_SKIP_STALE_LOCK_CLEANUP=1`, MemAvailable 20 GB at start, through `dev/gpurun`. nvcc runs in total: 7, all `MAX_JOBS=1` and one at a time (two preflight runs of 3 TUs each: nb, vjeux for p, vjeux for the original base; plus one standalone 4-instantiation register screen of `rgemv_kernel` with the system 13.4 nvcc, whose registers differ slightly from 13.0). This does **not** execute anything. `rgemv<1,8>` (first try) spilled 8/4 B with 64 regs, which is why I moved to `<2,8>`.
- Reasoning check on `<2,8>`: output index `out[t*N + r0 + r]` with `r0 = blockIdx.x*ROWS`, `N = W.size(0) = 256`; `red[ROWS][MMAX][8]`; `tid < ROWS*MMAX` writes 16 values; tokens `t >= M` are skipped by `if (t >= M) break` and `if (t < M)`. READ only.

---

## (D) Prepare-time and compile-time risk

- **Compile count (READ).** `load_inline` sites: chenwainuo `_gvext` (L2397), `_ext` (L2766), flush ext (L3135), `_rwext` (L4562), rq ext (L6129, background thread); vjeux main ext (L9422, compiled in a background thread while chenwainuo prepares, L11537-11547); nb (L10898, **at import**); CUTLASS off (L9440, `_PRUNE`). So 6-7 extensions, 3 of them in parallel threads. My preflight compiled the vjeux TU in 8.8 s and nb in 0.8 s with `-cubin` (device only, MEASURED); the real `load_inline` includes host compile and linking and is slower (code comment L9441: "main build ~25 s").
- **Prepare time.** The authors' comments say "v5's prepare is ~72 s", V6 route build budget 60 s, limit 300 s (L11342). Chenwainuo has its own rail, `PREPARE_BUDGET_S = 240 s` from import (L3033), after which bake steps are skipped. vjeux prepare (selftest + autotune of 12 `vjeux` cells at 24 reps, L10188-10216, L10388-10440), ag (6 pins, one self-test each) and v6 (60 s) run **after / outside** that rail. Theoretical worst case about 240 + 40 + 60 > 300 s on a slow box. **CLAIMED typical about 130-180 s; my basis is the authors' 72 s plus the 60 s v6 budget.** For comparison, our board file's prepare is 176 s (MEASURED, `dev/kb/bf16_proj.md` B-21). The first judge-check log has the numbers: look for `V6|DONE|... s` and the `PREP` / `BAKE` / `[okc] tune` lines.
- **Judge pass history (MEASURED by them, README.md of their repo):** check 1.5742, submit 1.5690 for this exact file; the row 1.5876 is "its pre-fix twin". So the exact file has run through the judge's prepare and 10-minute limit at least twice. The P changes lower prepare slightly (router cells 2..7 skipped in v6; one more kernel instantiation in the vjeux TU, a few seconds of compile).
- **Non-determinism.** Routes are picked by timing at prepare (vjeux autotune, chenwainuo bake / PICK, v6). Two prepares can differ per cell. For D1 ("both states of every prepare-time switch gated") the states are many. P2 removes the one portability-relevant choice (router m <= 8).
- **Self-zeroing / async paths** (rs128 `FL` bit 1 "in-kernel zeroing, release counter, polled", `cp.reduce.async.bulk`, `griddepcontrol`, flag-zeroed split-K, L142-143, L1104-1160, L5902): AGENTS requires >= 2,000 queued CUDA-graph replays per scored shape before a **submit**, compared with synced runs. Not run by me (no sm_90a, no box). The judge does replay these graphs many times and the file passed twice (their README); the replay-race class (Guild t/42) is still unproven for this exact build. Which `RQV` variant wins is decided in the judge's bake, so it can differ per run.
- **Unrun kernel.** `rgemv<2,8>` has never executed anywhere. Its failure mode is loud: `_selftest` (prepare, L10188) tests router m = 8 against FP64 at 2e-5, and the judge test "m 8, layer router" needs 0.01 %. A wrong kernel fails the check; it cannot pass silently.
- **Limits:** whole run <= 10 min including import-time nb compile; prepare <= 300 s. Not verified by me.

---

## (E) What keell's file does that our board file does not

Our MEASURED per-shape times: `dev/r13_hybrid/profiles/cand_r13_hybrid_frozen.9217ec59230544c6.txt` (judge check, **1.5011x**, 9/9; score_us 3218.2). Other draws of the same md5-class: lab 1.5153 (`6862af53`), exact 1.5286 (`3e6185f4`) (`dev/kb/bf16_proj.md` B-21). Their numbers: README of their repo (aggregate only, no per-shape table): check **1.5742**, submit **1.5690**, row 1.5876 (rank 56 per the brief). So the gap is **MEASURED +4.9 % (1.5742 / 1.5011) or +2.6 % (1.5690 / 1.5286)**, noise per run about +-1.5 %. Their per-shape kernel choice below is READ from `_TABLE` (L11323); there is no per-shape time for them.

| cell | keell route (family) | our kernel (profile) | our µs (MEASURED) |
|---|---|---|---|
| qkv 1 | vjeux sk2 / cgemv (12-bit) | v18d_native_gemv | 9.45 |
| qkv 8 | chenwainuo gv | qs_literal_owner5_decode5_gemv | 9.54 |
| qkv 16 | vjeux sk2 | r3_qkv16..._push_d9 | 10.03 |
| qkv 32 | chenwainuo gv | m32x_q_gemv | 12.03 |
| qkv 128 | chenwainuo rs128 / pinned LT | qb_kernel (Nathen) | 13.94 |
| qkv 256 | ag cuBLASLt pin (tile 124, cl 2) | nvjet 72x64 (cuBLASLt freeze) | 17.59 |
| o 1 / 8 / 16 / 32 | vjeux / chenw / chenw / vjeux | smallm2 / v18s / m16trace / r3_o32 ol_projection | 5.10 / 5.28 / 5.30 / 5.85 |
| o 128 | nb ol_projection (Nathen) | ol_projection<128,...> (Nathen v18) | 6.76 |
| o 256 | ag pin | rl_early_projection<256,...> | 8.51 |
| pooler 1 / 8 / 16 / 32 | vjeux / chenw / chenw / vjeux | v18s / smallm2 / dd_cap2 / r3_pool32 | 13.25 / 13.82 / 14.18 / 16.14 |
| pooler 128 / 256 | chenw / ag pin | nvjet 64x64 / nvjet 64x128 | 20.53 / 24.79 |
| unpooler 1 / 8 / 16 / 32 | vjeux / chenw / vjeux / vjeux | smtrace / smtrace / dd_cap2 / m32w_gemm | 3.94 / 4.53 / 13.44 / 15.64 |
| unpooler 128 / 256 | chenw / ag pin | nvjet 128x64 / nvjet 128x128 | 18.91 / 23.33 |
| router 1 | vjeux rgemv (FP32) **if it won the tune** | rr_scalar_kernel | 3.66 |
| router 8 | nb routertail (hi + lo) **-> P3: vjeux rgemv** | routertail_small<1,16,8> (same family) | 3.79 |
| router 16 | nb routertail | routertail_small<2,16,8> (same family) | 4.29 |
| router 32 | nb routertail | rr_kernel<32,16,...> | 5.17 |
| router 128 / 256 | vjeux rk (split-K, hi + lo cat) | rwdl_128 / rwdl_256 (Nathen) | 6.10 / 8.23 |

Features they have and we do not (READ):
1. **Per-(layer, m) route table for every m in 2..384** (v6, L11326-11500): validated, timed against the default, and kept only at >= 3 % gain. Judge "nearby shapes" get a real kernel instead of cuBLAS (their audit file says 1.00x before v6). Our board file keeps the scored cells only.
2. **rs128**: a swap-AB, register-A, split-K wgmma kernel for m = 128 / 256 that decodes the 12-bit pack in registers (L40-47, L4868-4876), with BF16 bulk-reduce into a self-zeroed output. Ours uses cuBLASLt nvjet freezes at those cells.
3. **Variable-length codec E** (11.07 / 11.17 / 11.32 bits per weight, L26-33, `ge-*` paths), baked against r6. We have only the 12-bit codec (KB B7 is "REVISIT"; their codec E covers part of it).
4. **Pinned cuBLASLt via ctypes** at m = 256 for all four dense layers (ag, L11105-11320); we use frozen nvjet descriptors from our own sweep.
5. **Per-thread CUDA-context bind** (L11577-11629); fixes `cuTensorMapEncodeTiled 201` when the state is first used from a fresh OS thread.
6. Prepare-time bake of dozens of variants vs a baseline path (time-dependent).

Things ours has that they do not: Nathen's whole v18 WGMMA / TMA small-m kernels on 27 shapes, screened at prepare with a paired ratio <= 0.97 plus poison replay (`dev/r13_hybrid`), and our extreme-input / NaN-poison gates. Both files hold the same router m = 8 non-portability.

---

## (F) Step-2 input (not done; for the owner)

Read: `dev/kb/bf16_proj.md` "Do not retry" / REVISIT, `internet_speed_projection_moe_20261101.md` P1, `internet_leads_verify_sol_20261102.md` lead 3, `problem_owners_2026-10-31/bf16/HANDOFF_AFTER_ACTIVE_20261102.md`.
Note: the bf16 owner is **USER-STOPPED** (handoff 2026-11-02 09:18 UTC): no resumption without an explicit user go.

1. **Per-cell best-of-both from the first judge profile (cheapest, highest expected value).** Run one okc check of `cand_keell_p.py`; its `profiles/*.txt` gives per-shape µs for their routes. Replace a cell with our route (v18 hybrid / r12 kernels, `dev/r13_hybrid/gen_hybrid.py` adopt-list style) only when our MEASURED time is lower by more than the per-shape noise (about 3-4 % at one run, `dev/kb/bf16_proj.md` B-22). Two independently tuned dispatchers rarely tie on all 30 cells. CLAIMED +0.5 to +1.5 % board; basis: our hybrid beat r12 on 27 of 30 cells by tens of percent at the time, and the two files use different families in 18 of 30 cells (table (E)). Test: 3 judge checks of the merged md5; no kernel work.
2. **Per-CTA K-chunk rotation on the small-m pooler / unpooler streams** (`rot = bid*7 % nslots`; nvbkdw, **no licence: idea only**). nvbkdw's own probe: pooler -0.77 to -2.59 µs, unpooler -0.13 to -1.95 µs (MEASURED by them, `probe7_h200.log:11-26` per `internet_leads_verify_sol_20261102.md`), on a much slower kernel (their whole file is 1.2021x), so transfer is uncertain. Apply to vjeux sk2 (pooler 1 / 32, unpooler 1 / 16 / 32) and the chenwainuo gv ring; the escape warp walks exceptions in K order, so the rotated start needs per-stage exception indexing (vjeux sk2, `_run_sk2` L10006). CLAIMED +0.3 to +1.0 µs per cell; each µs on a small-m load is about +0.3-0.45 % board (verify-1 load is 36.96 µs, MEASURED). Test: one standalone paired A/A/B on pooler / unpooler m = 1 / 8 / 16 / 32 with both exact-escape and outlier inputs, then one judge check.
3. **Recover the portability cost with a cluster + async-DSMEM FP32 router at m <= 8**, using SGLang PR #47683's output-sharded async epilogue pattern (Apache-2.0, `tiny_gemm/mma.cuh:268-292`, `simt.cuh:70-114`). nb's `routertail_small` already pushes partials with `st.async.shared::cluster ... complete_tx` (`routertail_push` L10521, used L10587 / L10708; Nathen, MIT); the PR's FP32-weight variant is the right shape, but it hard-codes BF16 x (the standalone x **is** BF16, so it fits here; it would not fit the decode router, whose input is FP32). Keep chenwainuo's gv cluster epilogues (synchronous `ld.shared::cluster` after two `barrier.cluster`, L1144-1160, L1598-1614, L2023-2037) as the second target. CLAIMED recovery of the P1 fix cost: 0.3-1.5 µs on router m = 8 (basis: our MEASURED 3.79 µs hi + lo kernel vs my 3.5-5.5 µs estimate for `rgemv<2,8>`), and 0.2-0.6 µs on each clustered small-m cell (basis: one cluster barrier plus remote-load round trips; low confidence, no measurement). Test: a router m = 1 / 2 / 8 microbench on the box against `rgemv<2,8>`, then one judge check.
4. (Lower priority.) **I4 pooler m = 128 / 256 native kernel** (`i4_pooler_m256_completion_v1/cand_i4_pooler_m128_m256.py`, sha256 84736934...). Source and CPU reviewed, contacts 0877 / 0878 passed correctness; **no timing**, no BOARD gain accepted, and the 21,500 s whole-board T0-T4 plan is not admitted. keell's m = 128 / 256 pooler is rs128 / pinned cuBLASLt, ours nvjet; the pooler / unpooler m = 256 cells are the largest floor gap (pooler 24.79 vs floor 17.37 µs, MEASURED/profile). CLAIMED upper bound about 1-2 µs per cell = +0.2-0.5 % board per cell (each µs at m = 256 is +0.20 % board). It needs a port onto keell's base (the I4 file is built on our hybrid), so it is not cheap.
5. Already covered by keell, do not redo: KB B7 prefix code (their codec E is 11.07-11.32 bits), KB E6 per-slice last-arriver router (their `rk`), KB E5 near-miss LT freezes (their ag pins, partly).

---

## (G) Files and verdict

| file | md5 | bytes |
|---|---|---|
| `cand_keell_orig.py` (verbatim from commit 34352903, kept their line 1) | `e5d3e0a890fbc38b265a6ac0f0eaf276` (= md5 of the upstream file) | 643,105 |
| `cand_keell_p.py` | `f1d6e029069fe3278576d3658e0f8147` | 648,595 |

Checks done: `ast.parse` and `py_compile` of both; preflight PASS (above); diff reviewed by hand. Not done: any execution (sm_120 local GPU), okc, git.

**READY-WITH-RISKS.** For one quick rule-and-portability review (vendor other than Anthropic, per the AGENTS final-push rule), point the reviewer at:
1. the 5 hunks in `diff cand_keell_orig.py cand_keell_p.py` (all in the vjeux CUDA wrapper, `_static_choice`, `_candidates`, `_TABLE`, top-level `kernel_fn`, `_v6_routes`);
2. whether router m = 1 and 8 end up on `rgemv` in the first judge log (`[okc] tune router m=1`/`selftest router` lines; there should be no hi + lo candidate listed);
3. the first check's prepare time (`V6|DONE`, `PREP`, `BAKE` lines) against 300 s;
4. the BF16 split-K reduce note in (B) as a recorded SHOULD-FIX.

Before any **submit**: the 2,000-replay soak (AGENTS) because of the in-kernel-zeroing / bulk-reduce / PDL paths, which I did not run.
