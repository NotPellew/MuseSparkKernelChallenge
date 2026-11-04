# Sol short delta review: p3_sow6_v6

Reviewed 2026-11-02 23:33:23 UTC, after `date -u`.

**Verdict: CLEAN (OK to check). Blockers: none found.**

This is the requested G3 source/CPU delta review against `cand_keell_p3_sow6.py`, not submit approval or runtime qualification. Read the shared brief, applicable TASK/AGENTS rules, generator, builder's `smallt_onelayout_20261102/NOTES.md` decode-port entry, prior `REVIEW_sol_wgs_armA.md`, and parent review. All target line references below refer to `cand_keell_p3_sow6_v6.py`.

Hashes independently verified at intake and closure:

- Target: `1a515ea08172ee359d8262b37ea71a0f`.
- Parent: `68f7db0ff4729299fe171d0c05437820`.
- Generator `make_p3_sow6_v6.py`: `8bd42d79fdea116eae9240d282dcdf36`.
- Previously reviewed MoE Arm A: `feadf4d131e9fd2d72dc5813c1e927a2`.

## 1. Same executable patch, complete publication, once-only accounting

**MEASURED CPU:** the two generator replacement pairs match the MoE-board Arm A after removing comments and whitespace. They are not literally identical prose: the macro's generator name and explanatory comments differ. The executable macro guard, default value, early-flush statement and off-state branch are identical. `wgs_flush` itself is byte-identical to the reviewed MoE-board implementation. The segment body also matches executable text after accounting for the board's inherited generic-LUT alternative, absent from the decode PRMT-only source.

At `:6206`, the early flush runs only for a whole phase-A unit. Split units return at `:6196`, retaining their deferred partial-count/reduction path. WGMMA is drained at `:6184`; all NTT epilogues finish at `:6200`. Each phase-A writer stores BF16 xB (`:5956`) and executes its proxy fence (`:5995`) before the unchanged 128-thread warpgroup barrier (`:6003`) and GPU-scope release (`:6014`). Phase B still acquires eight contributors before its proxy fence and bulk xB read (`:5870-5876`): two phase-A units, four warpgroups each. The patch publishes complete data, with unchanged precision and layout.

Any previous pending item flushes in this segment's unconditional first stage at commit group four (`:6175`, `:6181`). The new kind-1 flush clears `pd.kind` (`:6015`); the following segment and terminal flush (`:6241`) cannot publish it twice. Uniform PB/slot/unit/NTT control preserves all 128 participants on private named barriers 3–6. No new wait depends on a successor kernel or phase B.

## 2. B4FIN readiness remains phase-B completion

The active dispatch builds b4 with `OKC_B4FIN=1` and `OKC_WGSPT=1` at T=4..32 (`:16542-16546`); both main and b4 consume the same `MOE_CUDA_SRC` through `_ma_ext` (`:7057`).

B4FIN's additional `sspart` stores are exclusively inside the phase-B epilogue (`:5960`, `:5978-5993`). The new `if (!PB) { ... }` keeps the original phase-B `else pd = WgsPend{4, ...}` attachment (`:6211`). Whole phase-B units still publish their expert counter through kind 4 only after their complete epilogue and the warpgroup barrier (`:6003-6008`); split finishers retain their own post-epilogue barrier/release (`:6062-6066`).

The B4FIN final pass acquires **MF_CE**, not doneAs, until all 64 warpgroup/unit contributions per job are counted, then executes `CTA_SYNC()` before either ybuf or sspart reads (`:6656-6680`). Earlier phase-A doneAs publication therefore cannot prematurely enable finalization. Generation selection, alternate-parity zeroing, scratch ownership, PDL triggers and finalization math are unchanged.

## 3. Exact delta and compiler evidence

**MEASURED CPU:** applying the generator's literal exact-once replacements and four provenance-comment lines in memory reproduces the target bytes. Reversing precisely those edits restores every parent byte. AST comparison finds only `MOE_CUDA_SRC` changed; all Python dispatch/build/prepare code, SOW, attention, dense/glue sources and other content remain identical. No new rule or serving-portability change was found.

**Existing compiler evidence, independently checked; no compiler rerun:** comparing parent/target stock preflight records confirms identical kernel keys and **86/88** matching SASS hashes (attention 20, dense 66); only the two main WGS instantiations differ. That stock count excludes b4 and SOW. Separate main/b4 DAI=0 receipts report parent identity, which I also checked against the retained parent SASS instruction hashes.

For both main and b4, I independently recomputed each dump filename from the current parent/target CUDA source, implicit headers and recorded flags, then matched parsed instruction hashes to the receipts. Evidence directories: `/tmp/v6_sass/compile_main_keell_p3_sow6_v6/` and `/tmp/v6_sass/compile_b4_keell_p3_sow6_v6/`.

In each false/true instantiation, release RED sites change **46 -> 45**, GPU membars **73 -> 72**, CTA membars **105 -> 104**, total MEMBAR **179 -> 177**. Every surviving release RED retains `MEMBAR.ALL.CTA; MEMBAR.ALL.GPU; ERRBAR; CGAERRBAR` immediately before it, with matching predicates and no direct control target bypassing the GPU fence. The nine integer ADD atomics also retain that preceding fence sequence. Together with the unchanged flush primitive and once-only source accounting, this supports site merging; no unfenced surviving publication was found. Current source/receipt instruction hashes are main parent/off `0b7595173b55d849`, main on `d0a9ca96fd82651d`, b4 parent/off `cd3b03fbe3def46f`, b4 on `c5c6afbd17dc5fff`.

## Residual risks

- No H200 execution, numerical acceptance, runtime completion, cold prepare duration or performance was established by this review. Compiler receipts are retained builder evidence, not new reviewer builds.
- The required 2,000 queued-versus-synced graph replays per scored shape remain a pre-submit gate. G3 permits an off-board check before that soak.
- Separate main/b4 SASS inspection covers SC6+PRMT. Other prepare-time format states retain the same source protocol but were not separately compiled here.
- Broader parent scratch/parity, collective integration and multi-layer serving contracts remain inherited; this short delta review does not requalify them. Earlier release can change contention or store-drain cost; speedup is unknown.

Only this report was written. No okc, git, box, installs, compiler runs, GPU execution or child agents.
