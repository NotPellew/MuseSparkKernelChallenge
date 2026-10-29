# fence-stress — adversarial WAR proxy-fence test

**Question.** Consumer threads read a shared-memory stage with generic loads (`ld.shared` / `ldmatrix`), then
arrive on an `mbarrier` that tells the producer "the stage is free". The producer waits on that barrier and issues a
TMA (`cp.async.bulk` global→shared) that **overwrites the same stage**. Does the consumer need
`fence.proxy.async.shared::cta` between its reads and the arrive?

If it does and it is missing, a consumer's *earlier* read returns the **new** (TMA-written) data instead of the old.
That is the only observable failure, so the test hunts exactly it.

Spec background and the reason the question is open: `dev/kb/infra.md` §"Proxy-fence rules", §"Fence lowering",
`dev/research/FENCE_READING_GUIDE_for_Yannic.md`.

## How it maximises the chance of seeing the race

1. **Producer reactive to the cycle.** One producer thread is *already blocked* on the empty barrier, spinning with
   `mbarrier.test_wait` (not `try_wait`, which can sleep). It issues the overwrite TMA within tens of cycles of the
   last consumer arrival. A `try_wait` variant (`pw1`) runs as an extra.
2. **Deep, unresolved read queue at the arrive.** Each consumer issues `BATCH` × `LDS.128` (or `ldmatrix.x4`) at
   addresses where all 32 lanes of a warp hit the *same* 4 banks (lane stride 128 B) → every instruction is a
   32-way conflict, so `BATCH` instructions put `BATCH×32` bank wavefronts per warp into the LSU queue.
   All loads use distinct addresses, otherwise ptxas CSEs them away (it did, in the first version: 8 source loads
   became 4 `LDS` — the SASS gate reports the *achieved* depth, not the source `BATCH`).
3. **Arrive immediately, consume later.** The arrive is issued with all `BATCH×4` loaded words still live and
   unconsumed; the comparison against the old pattern happens only *afterwards*. Getting ptxas to keep this shape
   needed two tricks, both checked in SASS (`sass_check.py`):
   * the comparison is control-dependent on the value `mbarrier.arrive` returns (a gate that is always true at run
     time, `astate == 0xdeadbeefdeadbeef`, but opaque to ptxas). Without it ptxas hoists the comparison ALU between
     the loads, the warp stalls on load 0 before issuing load 1, and only ~1 load is in flight at the arrive;
   * the cold classification path stays fully unrolled in `k,j` so the 32 loaded words stay SSA instead of being
     spilled to local memory in the hot path.
4. **Every refill is distinguishable.** The TMA source cycles through 256 patterns of 16 KiB (4 MiB, L2-resident);
   pattern *p* encodes *p* in every 32-bit word (`pat_word(off,p) = p*φ ^ (off/4)*γ`). A mismatching word is
   classified by searching the 256 patterns: distance `d>0` = data from a **later** iteration (= the TMA overwrite),
   distance `d<0` = data from an earlier iteration (ring-protocol bug), no match = torn write / harness bug. Those
   three are counted separately (`n_new`, `n_stale`, `n_unk`), and the first 4096 hits are logged with
   `{cta, tid, iteration, byte offset, got, exp, distance}`.

## Shape of the ring (same as our real rings)

`h200/spec/fence-variants/pipeline_probe.cu`, `problems/prefill_layer/rebase/cand_vj_base.py` (`rel_sync`,
`mbar_arrive`, `bulk_g2s`) and `problems/moe_w4a16/rebase/cand_vj_base.py` (weight ring, `MOE_ALLLANE_RELEASE`):
one producer thread, TMA bulk g2s of 16 KiB per stage, `full`/`empty` mbarrier pair per stage, all consumer lanes
arrive on `empty` (the shipped `MOE_ALLLANE_RELEASE=1` form), phase parity per ring wrap.

Per iteration: `wait full[s]` → `BATCH` reads → **fence** → `arrive empty[s]` → compare the registers.
The `consume` variants drop the fence and instead make the arrive's operand depend on every loaded word.

## Variants

| axis | values |
|---|---|
| `FENCE` | `0` none · `1` `fence.proxy.async.shared::cta` (what we ship) · `2` PTX 9.4 read-only `sync_restrict…read.cluster` (lowers to **nothing** on nvcc 13.4 sm_90a and on the judge's 13.0) · `3` one `bar.warp.sync` instead of the fence (cycle-sensitivity control) · `4` *consume*: no fence, but the arrive address depends on one destination register of every load through a runtime-zero mask, so the arrive cannot issue until all loads have returned · `5` `fence.acq_rel.cta` (MEMBAR only, no proxy part) |
| `READER` | `lds.asm` volatile `ld.shared.v4.b32` · `ldmatrix` `ldmatrix.sync.aligned.m8n8.x4.shared.b16` · `lds.cpp` plain `*reinterpret_cast<const uint4*>` (what the real rings use) |
| `CLOBBER` | `1` arrive asm with `::: "memory"` · `0` without |
| `NWG` | 1, 2, 4 consumer warpgroups (+1 producer warp) |
| `BATCH` | 2, 8, 16 loads/thread/iteration |
| `CONF` | 128 (32-way bank conflict), 32 (8-way), 16 (conflict-free) |
| `NS` | 2, 4, 8 ring stages |
| `PWAIT` | `0` `test_wait` spin · `1` `try_wait` (our rings) |
| `POSCTRL` | deliberately wrong order: `wait full` → **arrive** → delay → read → compare. Must report refill data; proves the detector is alive. |

`./stress --list` prints the full list with indices.

## Running

```bash
bash run.sh                      # build sm_90a + SASS gate + full matrix (JSON in out/)
bash run.sh --compile-only       # build + SASS gate only (CPU lane)
ARCH=sm_120 bash run.sh --quick  # a dev GPU (99 KB smem: the NS=8 variants are skipped, NS≤4 ones run)
./stress --only 12 --target-ms 300 --reps 1 --graph-reps 1    # one variant
```

Each variant is calibrated to ≈`--target-ms` per launch (throughput varies 5× across variants), then run eagerly and
under CUDA-graph replay (capture includes the counter resets, exactly like our real graph workloads). Reported per
variant: iterations/CTA, ms, Gword/s, and `n_new` / `n_unk` / `n_stale` for both launch modes.

Grid = one CTA per SM (132 on H200). 16 KiB × NS stages + barriers of dynamic shared memory.

## Result on H200 (2026-10-28, jobs `0393-nw-notpellew-fence-stres`, `0437`)

H200, sm_90, 132 SMs, SM clock locked at 1980 MHz, nvcc 13.0. Two full passes, eager and under CUDA-graph replay;
0.3–2.4×10^12 checked words per cell.

* **No fence, 32-way-conflicted reads: DIRTY in every cell** — `lds.asm`, `ldmatrix`, `lds.cpp`, clobber 0/1,
  BATCH 2/8/16, NS 2/4/8, `try_wait`, 1/2/4 warpgroups. Every logged record is `dist = ring depth`: the read
  returned the refill that the producer issued *after* the release.
* **`fence.proxy.async.shared::cta`: 0** in all 16 cells (0.3–0.9×10^12 words each).
* **consume-before-arrive, no fence: 0** in all 12 cells (round 2), 1.3–2.1×10^12 words each.
* **`fence.acq_rel.cta` (MEMBAR only): 0** in 3/3.
* **Read-only PTX fence: DIRTY** — it lowers to a NOP on both 13.0 and 13.4. **`bar.warp.sync`: DIRTY** too.
* **Conflict-free stride 16: 0** (~10^13 words); 8-way stride 32 is dirty at ~5.5×10^6 / 2.2×10^12. The depth of the
  read queue at the release is what decides, not the fence alone.
* POSCTRL: 97–99.99 % of words read refill data, so the detector is alive.

Per-variant table, SASS evidence and the caveats: `dev/research/FENCE_STRESS_2026-10-28.md`.

## Two gates that decide whether a number means anything

1. **SASS gate** (`sass_check.py`): per instantiation it reports whether `MEMBAR.ALL.CTA` + `FENCE.VIEW.ASYNC.S`
   is present, how many `LDS`/`LDSM` instructions sit between the last barrier wait and the `ARRIVE` (the achieved
   in-flight depth), how many `ARRIVE`s there are, and — critically — **how many `LDS` appear after the `ARRIVE`**.
   The comparison emits no loads, so any load after the arrive means ptxas moved the reads behind the release and
   that variant is *invalid* for the question. In this tree the only variants with loads after the arrive are the
   `POSCTRL` ones (deliberately), and the `-clob0` C++ variants are inspected to show whether the missing `"memory"`
   clobber lets the same thing happen by accident.
2. **`POSCTRL` positive controls** (plain LDS and ldmatrix): they must report refill data at distance = ring depth.
   If they report nothing, the pattern/attribution machinery is broken and every zero elsewhere is meaningless.

## What a zero means

A zero mismatch count means: *on this GPU, this driver, this toolchain, with this instruction mix and these
schedules, and with this many checked reads, no read was observed to return refill data.* It is empirical evidence
of safety for the tested configuration, **not a proof** that the hardware orders generic reads before a subsequent
async-proxy write. It also does not cover: other stage sizes, other load shapes, other architectures or drivers,
other utilizations, or a different instruction schedule. The H200 matrix shows that dependence directly: the same
no-fence kernel is zero at stride 16 and dirty at stride 32 and 128 with the SASS load/arrive window unchanged.
On the sm_120 dev GPU the picture differs again (a bare `bar.warp.sync` does not help there, and the read-only
fence's `NOP`, which carries a scoreboard control word, was clean once) — which is why results are reported per
variant with the achieved SASS shape, never aggregated into one verdict.

## Files

* `stress.cu` — kernel + variant table + driver (JSON out).
* `sass_check.py` — SASS gate (fence present? loads still before the arrive?).
* `run.sh` — build + SASS gate + run + verdict.
* `h200_run.sh`, `h200_run2.sh` — the two VM-side drivers (round 1: full matrix; round 2: `consume` / `fence.acq_rel`).
* `out/` — created by `run.sh`: `stress.cubin`, `sass.txt`, `results*.json|txt`.
