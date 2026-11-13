# Design decision: closing v2c's +12.3 GiB weight-memory gap (v2d)

Written 2026-11-13 00:23 UTC (`date -u`) by the design sub-agent (Fable 5.2) for T3. Decision only: nothing built, no
GPU, no VM, no okc, git read-only. Sources read: `RESEARCH.md` in this folder, the v2c patch
(`serving/m0e_v2c_20261111/patch.diff`, md5 75f5bab8 re-checked), the scored-run JSON, the stage-3 box records, and my
own depth-1 fetch of SGLang 297e54fd (dev-job session `20261113T000438-memory-gap-v2c-design-fable-4965c92de74f`,
finished).

Labels: **MEASURED** = a number from a file. **SOURCE-READ** = code I read. **CLAIMED** = my inference. `P:n` = line n of
the v2c patch. Stock paths are under `python/sglang/` at 297e54fd. SGLang prints "GB" but divides by 2^30, so all
memory figures are GiB.

## 1. Root cause: H1 is right, with two corrections

**Verdict: H1 (allocator stranding by the down bank) is the cause. Confidence about 95 % (CLAIMED).**

How it happens, in plain terms. PyTorch keeps freed GPU memory in a cache of blocks. A new tensor takes the smallest
cached block that is big enough and splits it. `torch.cuda.empty_cache()` can only give back a block that is whole and
free; the unused rest of a split block stays reserved for as long as anything lives in that block. SGLang measures
"weight" as the drop in the device's free memory across the load, after an `empty_cache`
(`srt/model_executor/model_runner.py:1272, 1364-1365`; `srt/utils/common.py:447, 456`), and sizes the KV pool from the
same free-memory reading (`srt/model_executor/model_runner_components/kv_pool_runtime.py:69-77, 142-143`). So stranded
cache memory counts as weight and is taken from the KV pool. (All SOURCE-READ.)

What v2c does (SOURCE-READ):
- Layer L-1's hook ends by deleting its checkpoint tensors (P:2945-2946). Their blocks go to the cache: 512, 256, 64 and
  32 MiB. No `empty_cache` follows.
- Layer L allocates its down bank, 280 MiB, after packing its first expert (P:2118-2120). The largest temporary before
  that point is 256 MiB (the int64 nibbles, P:2011-2013; the FP64 dequant blocks, P:2799-2804). So the only cached block
  that fits 280 MiB is the 512 MiB one. The bank takes it; 232 MiB is stranded.
- The gate/up bank (560 MiB) fits no cached block and gets a new one of its own. Stock's Marlin repack makes tensors of
  the same sizes as the ones it frees (`srt/layers/quantization/marlin_utils_fp4.py:528-576`), so stock never strands.

Corrections to `RESEARCH.md`:
1. **59 layers strand, not 60.** At the first layer there is no freed 512 MiB block yet.
2. **H2 is the scratch, and it is 99 MiB, once per GPU.** The scratch (68.0 + 89.0 MiB, P:2323-2331) is allocated
   inside the first self-test launch (P:2434). The only cached block that fits 68 MiB then is the 256 MiB packing
   temporary; both scratch tensors land in it and pin its last 99 MiB.

| quantity | value | label |
|---|---|---|
| unexplained gap: 12.31 GiB measured growth + 1.25 GiB expected saving | 13.56 GiB | MEASURED inputs (scored-run JSON `result.launch_settings.derived`) |
| H1: 59 x 232 MiB | 13.37 GiB | CLAIMED |
| H2: scratch in the 256 MiB block | 0.10 GiB | CLAIMED |
| predicted total | 13.46 GiB (99.3 % of the gap) | CLAIMED |
| live leak per layer | none: `allocated_end` is 198,240,256 B after every one of 20 items | MEASURED `h200/results/m0e_20261111T232344Z/raw_results/20_part_b/run/items/*.json` |
| later allocations that reused the "weight" | about 2.8 GiB (weight +12.31, KV -9.13, graphs -0.40) | MEASURED inputs; only free cache blocks can be reused, live tensors cannot |

Why stage 3 never saw it: the probe prepares one layer per item and calls `empty_cache` between items
(`serving/m0e_v2c_20261111/box/m0e_probe.py:469`). The effect needs two layers in a row in one process. The paused
memory job (`serving/m0e_20261112_ev1/box/ev1_mem.py`, phases P1-P2e) loads all 60 layers in one process and would have
shown it.

**What would refute H1:** a real-allocator replay of the v2c hook over several layers that does not leave about
232 MiB per layer reserved but unallocated.

## 2. The confirm step: do it, as the first step of the build

Recommendation: no separate round. The builder's first deliverable is a fail-first replay on the local GPU
(`dev/gpurun`, about 2 minutes, no cost). It uses the real PyTorch allocator and the real v2c hook, with the kernel
stubbed (the kernel does not matter for allocation, so sm_120 is fine):
- 4 layers of synthetic checkpoint tensors at the real shapes, all created up front, as after `load_weights`;
- each layer through the real `_process_weights_for_marlin` and the real `admission._prepare`, with stubs for
  `check_layer`, `build.load_kernel`, `selftest._check_norm_semantics` and `runner.run` (it returns the reference);
- then `empty_cache`, and read `memory_allocated`, `memory_reserved`, `memory_stats()["inactive_split_bytes.all.current"]`
  and `mem_get_info`.

Expected on v2c's tree: reserved minus allocated = 3 x 232 + 99 = 795 MiB (accept 700-850). Expected on v2d: under
64 MiB. **Stop rule:** if v2c shows less than 500 MiB, H1 is not reproduced; the builder stops and reports before any
patch is frozen or any box time is asked for.

Reasoning alone is not enough to freeze a patch (the team rule after M0d), and waiting for the box costs a day. The
local replay is the cheapest real measurement, and it becomes v2d's regression test.

## 3. The fix: (a), hardened in three places

**Chosen: empty the allocator cache before the long-lived allocations and again after the checkpoint tensors are
freed, and allocate everything long-lived before any temporary.** Host Python only, about 25 changed lines in 3 files.
Bank bytes, `verify_banks`, the CUDA sources and the launch are untouched.

What (a) as written in `RESEARCH.md` leaves open, and what I add:
1. **The trailing `empty_cache` is required, not optional.** Without it, our freed 512/256/64/32 MiB blocks and our
   temporaries stay cached while the next modules' hooks run (attention linears between two MoE layers; the stock
   Marlin repack of a rejected layer). Any tensor they keep can be carved out of one of our blocks and pin the rest.
2. **It must also run when a layer is rejected.** A rejected layer leaves freed 560 and 280 MiB bank blocks; stock's
   512 MiB tensor would then take the 560 MiB block and strand 48 MiB (CLAIMED from the best-fit rule).
3. **The scratch is allocated with the banks**, before any temporary (closes H2).

| option | verdict | reason |
|---|---|---|
| (a) hardened (chosen) | yes | Depends on two allocator facts only: `empty_cache` returns whole free blocks, and a request of 10 MiB or more that finds no cached block gets a block of its own size. With expandable segments it is a harmless no-op. `torch.cuda.empty_cache()` inside a quantization hook is an in-tree idiom (`srt/layers/quantization/mxfp4_flashinfer_trtllm_moe.py:343`, `quark_int4fp8_moe.py:366, 371`, `unquant.py:866, 870`). Load time: two calls per layer against 0.52 s per layer of admission (MEASURED, stage-3 items). Same code on every rank. |
| trailing `empty_cache` only (one line) | no | Works today only because our temporaries (256 MiB at most) happen to be smaller than the banks (280 MiB), and it leaves the scratch's 99 MiB. A byte change costs the same requalification either way, so ship the robust form. |
| (b) reuse the originals' storage | no | Each bank is larger than each original tensor (560 > 512, 280 > 256) and must be one contiguous tensor. It would need a new bank layout, so a kernel change. |
| (c) all banks up front, or a private pool | no | Up front: 49 GiB allocated while 51 GiB of originals are still live. A private `MemPool`: placement is guaranteed, but the trailing `empty_cache` is still needed, and weights in a private pool are unusual in SGLang (it uses `MemPool` for graph and KV storage). More code for no gain. |
| (d) free all originals first | no | The banks are built from the originals on the device; this needs a round trip through host memory. |
| `max_split_size_mb` or expandable segments by env | no | A launch environment change with process-wide effects; not part of a patch. |

Why it is lossless and leaves the kernel's inputs alone: the same packers write the same bytes into the banks; only the
moment of `torch.empty` moves. `verify_banks` still proves every checkpoint byte (unchanged code). The banks' and the
scratch's addresses change, nothing else.

## 4. Does it recover c=16?

**Probably yes for the TTFT rule; it is worth about +1.7 % of score from c=16 alone (CLAIMED).**

- The cache-hit rate was 0.92 at every load, equal to the expected value (MEASURED, JSON `rungs[*].cache_hit`,
  `expected_cache_hit`). So nothing was re-prefilled at c=16: the extra later-turn TTFT is evicted prefixes coming back
  from the host tier, as `RESEARCH.md` guessed.
- Our later-turn TTFT p90 without KV pressure is 0.20 s (c=1) and 0.221 s (c=4) (MEASURED). The c=16 limit is 0.34 s
  (2 x stock's 0.17 s). There is room, but not a lot: stock's own c=1 and c=4 TTFT are not in our data, so I cannot
  say whether our short-prefill path (3 launches of up to 384 tokens for about 970 tokens) is slower than stock's.
- With the fix the pool should be about stock's plus 1.25 to 1.65 GiB, about 1.98-2.01 M tokens (CLAIMED), against
  1.28-1.37 M needed at c=16.

**The score arithmetic (new finding).** The run's 1.0988 is the geometric mean of all four ratios, 1.178, 1.1251,
1.0278, 1.0701 (MEASURED; without c=16 it would be 1.1235). The c=16 ratio of 1.028 is not our measured c=16 speed. The
excluded point was replaced by an interpolation between our c=4 and c=32 points at stock's per-user speed (my
reconstruction gives 12,751 against the reported 12,752.5 tok/s/GPU; CLAIMED). Our measured c=16 point was 13,637.5
against stock's 12,407.6 tok/s/GPU, a ratio of 1.099 (MEASURED, JSON `rungs[2]`, `frontier.points[2]`), even with the
pool thrashing. If c=16 counts at 1.099 the score is 1.117. If c=32 also rises to 1.10 with pool parity, 1.125.

**What one check at c=16 tells us** (`okc serve check --users 16`):
- `launch_settings.derived`: `memory_usage.weight` build at or below stock (expected about 68.6 against 69.85), and
  `token_capacity` at or above stock. This is the direct proof of the fix.
- `frontier.excluded` empty and `rungs[0].ttft_later_p90_s` at or below 2 x stock's.
- If capacity is at parity and the TTFT is still above the limit, a second cause exists and it is in the prefill path:
  then the 384-token launch shape is the next work item. If it passes between 0.25 and 0.34 s, the same item is the
  next lever, without urgency.
- The still-queued v2c check (job f3f3a12fe49e4565) is a free second "before" reading at c=16. Keep it.

## 5. v2d spec for the builder (base: v2c 75f5bab8; three files)

1. **`muse_spark_wgs/packing.py`, `_fill_bank` and `build_banks` (P:2116-2143): allocate, then fill.**
   - Add the per-expert size as a function of the codes tensor and `sc6`: `rows * code_bytes + rows * (code_bytes // 8)
     * scale_bytes // 1024` with `scale_bytes` 768 (SC6) or 1024. `verify_banks` keeps its own copy (P:2261-2268) and
     is not edited.
   - `build_banks` allocates `wa` and `wb` with `torch.empty` as its first two allocations, before `_gate_up_rows` and
     before any `_wgs_copy`.
   - `_fill_bank(bank, pack, on_expert)` fills the given bank for experts 0..31 and keeps
     `assert part.numel() == per` for every expert, expert 0 included. `on_expert` is still called before experts
     1..31 only.
   - Sizes to pin in the test: SC6 587,202,560 and 293,601,280 B; without SC6 603,979,776 and 301,989,888 B.
2. **`muse_spark_wgs/admission.py`, `_prepare` (between P:182 and P:183): long-lived first, on an emptied cache.**
   ```python
   # What this layer keeps on the device (its banks; once per device, the scratch) is allocated first, on an
   # emptied allocator cache. Carved out of a larger cached block (the previous layer's freed gate/up codes fit
   # the down bank), an allocation pins the rest of that block: empty_cache() cannot return it, and SGLang
   # sizes the KV pool from the device's free memory.
   torch.cuda.empty_cache()
   runner.shared_state(layer.gate_up_proj.device)
   banks = packing.build_banks(layer, sc6=sc6, on_expert=lambda: check("repack"))
   ```
   The scale checks (P:167-168) and the kernel build stay before it: `sc6` sets the bank size.
3. **`muse_spark/muse_spark_nvfp4_moe.py`, `_process_weights_for_marlin` (P:2935-2947): one `empty_cache` for both
   outcomes.** After `_prepare_fast_moe` returns: on the fast path delete the checkpoint tensors as now, then call
   `torch.cuda.empty_cache()`, then `return None`; on a rejected layer call the same `torch.cuda.empty_cache()` before
   the stock repack continues. It is not called when `_fast_moe_may_run()` is false.
4. **Nothing else changes.** No edit in `csrc/`, `build.py`, `runner.py`, `selftest.py`, `verify_banks`, `environ.py`.
   Comments explain the allocator reason and do not mention the challenge.
5. **Packet:** `serving/m0e_v2d_20261113/` in v2c's layout: patch, md5, REPORT, the updated `PR_DESCRIPTION.md` (v2c's
   is stale; add a memory paragraph with the measured numbers once they exist).

## 6. Tests: each fails on v2c's tree and passes on v2d's

| id | where | what it checks | on v2c |
|---|---|---|---|
| M1 | CPU, `fixtures_cpu.py` next to B5 | With recorders on `torch.empty` (1 MiB or more) and `packing._wgs_copy`: the first two events of `build_banks` are the two bank allocations at the pinned sizes, for SC6 and without. The banks' bytes equal the v2c packer's for the same seed (md5 of both banks). | fails: `_wgs_copy` comes first |
| M2 | CPU, the `fixtures_faults` rig | The all-pass path runs `load, empty_cache, scratch, banks, verify, ...` in that order (recorders on `torch.cuda.empty_cache` and `runner.shared_state`). | fails: no `empty_cache` |
| M3 | CPU, `fixtures_hook` (`load_hook`'s fake `torch.cuda` gets an `empty_cache` recorder) | Fast layer: called once, after all six checkpoint parameters are gone. Rejected layer: called once, before the stock repack. Switch off, not SM90, no CUDA, ROCm: never called. | fails: never called |
| M4 | local GPU, `dev/gpurun` | The replay of section 2: reserved minus allocated under 64 MiB after 4 layers; allocated delta equals the tensor arithmetic (4 x -24 MiB + 157 MiB). | fails: about 795 MiB |

- Negative controls, in the style of `tools/negative_controls_v2c.sh`: drop the leading call (M2 must fail), drop the
  trailing call (M3 must fail), restore pack-before-allocate (M1 must fail).
- The whole v2c suite stays green: 13 of 13, device proof IDENTICAL 17/17 (CUDA b3a158ce, tag 738f2613), compiled
  input identical to v2c, `check_patch.py` CLEAN, lint.

## 7. What the next H200 job must measure

- **Stages 2b and 3 for the v2d md5:** v23's sealed job with the pins changed, nothing else.
- **A memory part, three arms, each a fresh process in the judge image:** stock, v2c (positive control), v2d. The same
  real rank-0 layers in layer order through `process_weights_after_loading`, at least 12 consecutive layers, all 60 if
  the fetch fits the cap. `ev1_mem.py` phases P0-P2e already do this; drop its graph phases.
  - At P0, P1, P2 and P2e (after `empty_cache`): `memory_allocated`, `memory_reserved`,
    `memory_stats()["inactive_split_bytes.all.current"]`, `mem_get_info` free, NVML used.
  - SGLang's own number: free at P0 minus free at P2e, both after `empty_cache`.
  - Per-layer hook seconds, `torch.__version__` and `PYTORCH_CUDA_ALLOC_CONF`.
- **Written down before the run:**
  - v2c: reserved minus allocated at P2e = (N-1) x 232 MiB + 99 MiB within 10 % (13.46 GiB for N = 60). If v2c does
    not show it, the measurement is INCOMPLETE, not a pass.
  - v2d: SGLang's number at most stock's + 0.25 GiB (expected stock - N x 24 MiB + 157 MiB); reserved minus allocated
    at most stock's + 0.25 GiB.
  - Load time: v2d's hook seconds per layer at most 1.15 x v2c's.
- The measurement is a plain report with these three lines, not a new fail-closed scorer. The memory scorer of
  ev1-ev3 took three review rounds and then never ran; the raw readings alone would have caught this bug.

## 8. Plan and the scored slot (2026-11-13 UTC, resets 00:00 UTC on 11-14)

1. Now: builder on v2d (replay first; stop rule in section 2). In parallel: the v23 job re-pinned plus the memory part.
2. Then: two reviews from different vendors, stage 1, one H200 start (stages 2b and 3 plus the memory part; needs
   Yannic's GO for the new md5, under $3/GPU-h).
3. Stage 4: one `okc serve check --users 16` of v2d as soon as stage 3 passes.
4. **Scored slot: v2d, if stages 1-3 and both reviews are done by about 22:00 UTC. Otherwise leave it unused. Not v2c
   again.**
   - A second v2c run is a re-roll with no information: its c=16 exclusion follows from the pool size (1.20 M tokens
     against 1.28 M needed), not from noise.
   - The board keeps the best run (`llms.txt:127`: on a withdrawal "your next-best run takes its row"), so a weak v2d
     run cannot lower 1.0988.

**Decisions for Yannic, through T3 (yes/no each):**
- GO for one H200 start for the v2d md5 once it is sealed and reviewed.
- Whether v2d's scored run may be submitted once stages 1-3 and both reviews pass, with the stage-4 check submitted at
  the same time instead of awaited. My recommendation: yes. On 11-12 the check waited more than 6.7 hours in the queue
  and the scored run 2.4 hours (MEASURED, `dev/research/T3_TASKS.md:1699-1707`); the scored run reads all four loads,
  the check one. It is a waiver of stage 4 for one named md5, as on 11-12.

## 9. Not verified

- The judge image's PyTorch version and allocator environment (the image is not on this machine). 297e54fd pins
  `torch==2.14.1` (`python/pyproject.toml:6`); the organizers' launch env sets two unrelated variables; the size of the
  gap itself says expandable segments are off (CLAIMED).
- The allocator rules are quoted from `RESEARCH.md`'s reading of PyTorch 2.9; I did not re-read the C++.
- How much the modules between two MoE layers allocate into our cached blocks in the real server. It can only move
  the prediction by small amounts, and the trailing `empty_cache` removes the question.
- Stock's later-turn TTFT at c=1, 4 and 32, and so our margin under the 2x rule at those loads after the fix.
- The c=32 gain after the fix (one rep in the scored run).
- This run's fast and SC6 layer counts: the judge cut those lines from the startup log.
