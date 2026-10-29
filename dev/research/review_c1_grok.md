# Review: MoE push c1 (correctness + legality)

**Verdict: CLEAN**

Candidate `problems/moe_w4a16/unitready/cand_push_c1.py` md5 `91fa031cd38df0f70cf08521eb81f47c`.
Base `problems/moe_w4a16/rebase/cand_vj_hard5.py` md5 `b5569bc70a0da5ef1d3fef82457d7996`.
Read-only. No compile, no GPU, no okc. Source conclusions are CLAIMED. SASS hashes and the preflight `inflight_at_arrive` / `lds_after_arrive` columns are MEASURED from the json already on disk. This review did not re-disassemble SASS and did not re-open smoke 0533 or A/B 0534.

No finding has a concrete failure scenario. Notes at the end are coverage and performance, not correctness or legality defects.

## 1. Diff vs hard5

Unified diff is 23 hunks. Every functional CUDA change sits in `#if OKC_UR` / `#else` / hard5 / `#endif`. `OKC_UR` defaults to 0 (`cand_push_c1.py:544-546`), and only `TINY_DEFINES` appends `-DOKC_UR=1` (`:4396`). TINY2, MID, WGS, and fallback therefore compile the hard5 side.

| hunk (c1) | what |
|---|---|
| `:542-546` | `UR_J0(J) = (J+1)>>1` and `#ifndef OKC_UR` → 0 |
| `:631-635` | `wsr[8]` under `OKC_UR`, else `wsr[4]` (inside `OKC_WS`) |
| `:2318-2500` | two-segment `skinny_ring_ws`, refill `N` from all four ranges, WSBL tail `v` via `n0` |
| `:2537-2574` | `ur_unit`, one `ws_issue`, `ur_credit` |
| `:2586-2654` | helper walks the four ranges and credits at each A-segment end |
| `:3422-3427` | `run_phase` passes the two A or two B ranges |
| `:3499-3501` | FAST1 + `OKC_SPLIT` preissue uses `UR_J0` (not compiled into TINY: TINY has no `OKC_SPLIT`) |
| `:3555-3562` | F1EARLY preissue uses `UR_J0(__popc(m))` |
| `:3648-3654` | thread 0 writes the eight `wsr` bounds |
| `:4403` | `MID_MAX_M` 16 → 15 |
| `:4430` | extension name `okc_moe_w4a16_c1_` |

Also in the diff, and not correctness findings: the file header comment, and `OKC_DEBUG` stamps inside the UR consumer (`:2368-2377`). `OKC_DEBUG` defaults to 0 (`:306-307`) and is absent from the preflight cflags, so those stamps are not in the cubin.

MEASURED, `cand_push_c1.preflight.json` vs `problems/moe_w4a16/push/sweep/results/hard5.preflight.json` (both `moe_fused<false>` and `<true>`):

| build | sass_hash | war (`inflight_at_arrive`) | `lds_after_arrive` |
|---|---|---|---|
| TINY | c1 `19cf26d2195cc141`, hard5 `3c614d8e017c` (changed) | 9 → 2 | 3 → 3 |
| TINY2 | both `b0eeaef7baf69203` | 9 → 9 | 3 → 3 |
| MID | both `ed1eb1c5ad89a98c` | 10 → 10 | 3 → 3 |
| WGS | both `05a1cd987af4bba0` | 3 → 3 | 64 → 64 |
| fallback | both `f2b3703ace67eb21` / `ec9cc3039b8fad03` | 21 → 21, 19 → 19 | 0 → 0 |

Preflight verdict PASS, flags empty, 0 spills. TINY regs 141 → 142, instr 5430 → 5232. The TINY hash equals ungated TG's TINY hash in `cand_ur_tg.preflight.json`. No other device-code delta.

## 2. TG memory ordering

TG is compiled only into the M ≤ 4 build. G0 is the first `UR_J0(J) = ceil(J/2)` skinny jobs; G1 is the rest. Thread 0 partitions each group's A units and B units with the same `muldiv_g` hard5 uses (`:670-676`, `:3648-3654`). Phase order per CTA is A(G0), A(G1), B(G0), B(G1).

Publication is hard5's pattern, moved from "end of all A" to "end of each A segment":

- Helper epilogue for a phase-A unit stores every token of that 16-row block (`:2635-2643`; `tt = lane & 3` covers tokens 0..7, and `SK_T` is 8). WSBL's own epilogue is phase B only (`:2490-2491`), and `Nh` drops only a B tail (`:2593`), so every A store this CTA owns has executed before the credit.
- At `q == nA0 - 1` or (`q == nA - 1` and `nA1 > 0`) every lane runs `__threadfence()` then `__syncwarp()`, then lane 0 calls `ur_credit` (`:2647-2653`). `q` is warp-uniform, so no lane skips the fence. The inner `if` credits G0 on the first match and G1 on the second. `nA0 == nA` implies `nA1 == 0`, so G1 is not also credited. An empty segment has `nA* == 0`, the matching `q` is never `-1`, and that CTA does not credit it.
- `ur_credit` (`:2568-2573`) adds, per job, only the overlap of `[s0, s1)` with that job's `[job*RB_A, (job+1)*RB_A)`. `RB_A` is 512 (`:582-589`). G0's unit space is `[0, J0*RB_A)` and G1's is the next jobs, so a G0 credit cannot touch a G1 job.
- The consumer, on phase B and on a job change, is lane 0 `ld.acquire.gpu` of `doneA[j]` until it is ≥ `RB_A`, then `__syncwarp()`, then `load_x_regs` (`:2373-2379`, `:721-724`, `:1072-1078`). The threshold is the whole job's A-unit count. `__ldcg` of `p.inter` runs only after that acquire.

CLAIMED: there is no path where B(G0) reads `inter` rows a CTA has not finished writing.

- A job's A units are wholly in one group. B(G0) waits for `RB_A`, which is the sum of every owner's overlap. Crediting at the end of the CTA's whole G0 segment is later than a per-unit credit, not earlier. The fence covers stores of earlier units in the segment, not only the last one.
- J = 1 makes G1 empty (`J0 = 1`). Credit happens once, at the end of A. That is hard5's timing.
- J = 0 produces empty ranges, no credit, and no B wait.
- A CTA with an empty A(G0) share and a non-empty B(G0) share does not credit G0; it waits. The owners of those A units credit them. That is a wait, not a race.
- `RB_A` (512) and `RB_B` (256) differ, so a CTA's A range and B range are different muldiv splits. The consumer still keys off the job id (`v >> RB_*_LOG`, `:2551-2552`) and the full `RB_A` count.

WAR (generic smem load still in flight at an mbarrier arrive that a TMA refill overwrites). Definition is `inflight_at_arrive` in `dev/tools/preflight.py:251-283`: same-basic-block lower bound; cleared by a dest-reg read, a `MEMBAR`, or a block boundary. `lds_after_arrive` (`:197-228`) is a different check.

MEASURED: TINY `inflight_at_arrive` is 2, down from hard5's 9. The other four builds are hash-identical to hard5, so their war columns did not move (WGS stays 3; that residual is not a c1 change). `lds_after_arrive` is unchanged on every build.

The two remaining TINY hits are the producer `expect_tx` class, not a new consumer empty-arrive. `ws_issue` (`:2553-2560`) reads `S.jE[j]`, then `mbarrier.arrive.expect_tx` of `UNIT_BYTES` on `S.bars+sl`, then TMA into `ring+sl*UNIT_BYTES`. The arrived barrier's payload is the ring slot; the in-flight LDS is the job table, which routing does not write again. That is the same shape as hard5 `ring_issue` (`:1040-1047`). DESIGN.md:62 records the window on this cubin: `SYNCS.ARRIVE.TRANS64` of `S.bars` at `0x44e0` with an in-flight LDS of `S.jE` at `0x4bd8`. The window applies here because c1 TINY's `sass_hash` equals `cand_ur_tg.preflight.json` TINY (`19cf26d2195cc141`). Merging the two `ring_issue<PB>` sites into one `ws_issue` is why the count fell (SYNCS.ARRIVE 14 → 9). No consumer release of a TMA stage was added. The WSB path still has `NP_READ_PROXY_FENCE()` plus `CTA_SYNC` before the refill (`:2455-2456`). On CUDA &lt; 13.4 that macro is an empty compiler barrier (`:560-563`); it is not a new hole and it is not a fix.

## 3. Dispatch at bs 9..16 and per-expert M = 15/16/17

`kernel_fn` selects on the batch `M = x.shape[0]` (`:4649-4665`), one build:

| batch M | build |
|---|---|
| ≤ 4 | TINY, `OKC_UR=1` |
| 5..8 | TINY2 (hard5 WS). `TINY2_DEFINES` has no `-DOKC_WGS=1`, so the `sfx` guard does not skip it |
| 9..15 | MID (`OKC_SPLIT`, hard5) |
| ≥ 16 | `_main_defines`: WGS when `sfx` is set, else `MAIN_FALLBACK` (`:4570-4573`) |

The `if` / `elif` / `else` chain is exclusive. M = 15 is MID. M = 16 and M = 17 are the main build. Nothing falls through, and nothing matches two branches. `else` also covers M &gt; 63. `OKC_BIGM` is 64 (`:413-414`), so M = 16 launches `moe_fused<false>` (`:3993`).

Per-expert token count is a different axis. One expert has at most M tokens when top-k ids are distinct. Job formation (`:825-848`), `SK_T = 8`, `FT_T = 64`:

- MID (`OKC_SPLIT`): no fat jobs; `nsj = ceil(tot/8)` skinny jobs of ≤ 8. An expert of 15 tokens on a bs-15 call is two skinny jobs. `nF` is 0, so the TINY trap (`:3400`, `:3441`) does not fire. MID SASS is hard5's.
- WGS and fallback (no split): `tot > 8` is one fat job of `jC = tot` while `tot ≤ 64`. An expert of 9..16 tokens is one fat job, `ntt = (jC+7)>>3` = 2. An expert of 17 is one fat job of 17, `ntt = 3`. Both shapes already run on hard5 whenever a bs ≥ 17 routing produces them. What c1 adds is the smallest WGS batch, `p.M == 16`.
- `wgs_phase` switches on `ntt` (`:3313-3326`). `OKC_FT_T` is 64, so cases 1..8 are compiled. `ntt = 1` (1..8 tokens) and `ntt = 2` (9..16) are both live. `wgs_cost` indexes `((cnt+7)>>3) - 1` into an 8-entry table whose entries are 1..255 (`:2762-2767`). `cnt = 0` is not a job. No minimum-token reject.
- Split-into-64 fires only for `tot > 64`. At batch 16 with distinct routes, `tot ≤ 16`, so it does not fire. The chunk loop is the same one hard5 uses at larger batches.
- `OKC_WGMIN` is 9 (`:355-356`). `is_nat` requires `BIG && OKC_WGMIN <= 8` (`:2078`), so a 9..16 token job stays off the natural layout. M = 16 is not the BIG template anyway.
- Jobs at bs 16, 32 local experts, top-8: at most one job per touched expert, so ≤ 32. Device `JMAX` is `32 + EMAX/FT_T + 8` = 88 (`:591`). The scratch `doneA` allocation is larger still (`:4642`).

WGS assumptions that matter at this edge hold. There is no gap and no overlap.

## 4. Legality (TASK.md rules, AGENTS.md)

`problems/moe_w4a16/TASK.md:72-78` and `AGENTS.md:28`: CUDA-graph `kernel_fn` does no host sync and does not allocate or branch on input values (shapes and config are allowed); fresh inputs are not cached; weights stay at their precision; work stays inside the timed call.

The diff adds device code under `OKC_UR` and one shape threshold. It does not add a static device buffer, a prepare-time routing cache, a host sync, a second precision, or work outside `kernel_fn`. `doneA` / `ss` scratch is still allocated in `prepare` and zeroed in-kernel after the grid barrier (`:3738-3746`); the next graph replay observes that zero because the kernel has completed. TG does not change the zeroing.

`out = torch.empty` and the unaligned `.to()` / `.contiguous()` of ids and weights (`:4652-4656`) are pre-existing hard5, already on the judge path. They are not a c1 regression.

## 5. Box seeds vs the judge's fresh inputs

Dispatch depends on batch M, which the judge sets per shape. TG depends on J, the number of touched local experts, which depends on routing.

- J = 1 (typical at bs 1: one token, top-8 of 256, 32 local) makes G1 empty. Results match hard5's protocol. The overlap that TG exists for is J ≥ 2. Both are covered by the credit argument above. A bs-1 speedup that came from J ≥ 2 on the box seed can shrink on a judge routing that is usually J = 1. That is performance, not a wrong result. `_gen_input` (`:4674-4689`) uses the task's distribution plus the busiest-GPU relabel; the judge draws fresh seeds of that same distribution.
- The correctness-sensitive new combination is WGS (or the PRMT-off fallback) at batch 16. The fat job of 9..16 tokens, `ntt = 2`, is already on hard5's WGS at bs ≥ 17 under skewed routing. `ntt = 1` is the ordinary 1-token job. Ungated-TG smoke 0517 (HANDOFF) kept bs 16 on MID, so it did not exercise this dispatch. KB row M-PUSH-C1 says smoke 0533 was OK; this review did not open that log and does not claim it ran a 16-token expert on WGS.
- Shapes c1 actually changes: scored bs 1 (TG) and bs 16 (WGS instead of MID), plus extra-test bs 4 (TG). bs 8, 32, 33, 128, 256, 257 are the hard5 builds (hash-identical).

## Notes (not findings)

- Residual TINY war = 2 is the producer `expect_tx` of `S.bars` against an LDS of `S.jE`, on a cubin whose hash matches the DESIGN.md window. It is not a consumer release of a TMA stage.
- WGS war = 3 and `lds_after_arrive` = 64 are byte-identical to hard5. Not introduced by c1.
- If `sfx` is empty, M = 16 takes `MAIN_FALLBACK`, the kernel hard5 already ran for M ≥ 17. Contest weights that set `sfx` take WGS. Neither cubin changed.
