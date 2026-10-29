# MoE push idea 4: per-shape config screen

Owner: Grok, 2026-10-29. No `okc check`. No submit. `cand_vj_hard5.py` was not modified (md5 `b5569bc70a0da5ef1d3fef82457d7996` before and after generation).

## Base

`problems/moe_w4a16/rebase/cand_vj_hard5.py`. Judge 2.3197×. Shapes this lane cares about:

| bs | build | host defines that differ from the other small builds |
|---|---|---|
| 8 | TINY2 (`TINY2_MAX_M=8`) | `WSBLK=1`, `CPF=0`, `FAST1=2`, host `OKC_NS=3` |
| 16 | MID (`MID_MAX_M=16`) | `SPLIT=1`, `WSBLK=2`, `CPF=0`, `FAST1=2`, host `OKC_NS=3` |
| 32 | WGS (`MAIN_DEFINES`) | `NW=16`, `WGS=1`, `FAST1=0`, `WGSGS=2`, `GATHB=8`, `WGSNX=3`, weight ring `WGS_NS=3` |

The hot path for bs8 and bs16 is `skinny_ring_ws` (`OKC_WS=1`, `OKC_TINY=1`). `OKC_SKSC2` / `OKC_FTSC2` sit on the non-WS skinny and fat dequants. MID traps if a fat unit appears, and SPLIT keeps every job at ≤8 tokens, so that +0.8% comment does not apply to this MID. `OKC_FNST` is passed and never read. `OKC_CPF` is voided on the WS path.

## Grid

`make_sweep.py` writes one copy per variant. The `v216h5` load_inline prefix is unchanged, so an untouched module keeps hard5's cache key. Fences were counted through generation (`NP_READ_PROXY_FENCE`, `NP_GLOBAL_PROXY_FENCE`, `fence.proxy.async` match hard5).

Queued (preflight PASS, war unchanged):

| variant | bucket | knob | why it is untried |
|---|---|---|---|
| `cand_sw_t2_ns2.py` | bs8 | `OKC_NS=2` | Host forces 3. NS 4 and 5 lost at every T≤16 (M-RINGNS). 2 is the shallower side. |
| `cand_sw_t2_f1.py` | bs8 | `OKC_FAST1=1` | FAST1=3 is a REAL LOSS. 2 is current. 1 still satisfies the WS `FAST1` requirement. |
| `cand_sw_mid_ns2.py` | bs16 | `OKC_NS=2` | Same shallower ring, on the MID build (SPLIT, WSBLK=2). |
| `cand_sw_mid_blk1.py` | bs16 | `OKC_WSBLK=1` | bs8 won with WSBLK=1. MID copied bs1's WSBLK=2. Split jobs are ≤8 tokens. |

Generated, not queued:

| variant | knob | gate |
|---|---|---|
| `cand_sw_wgs_gs1.py` | `OKC_WGSGS=1` | preflight PASS (96 regs, 0 spills, fences unchanged, instr 23568→23631). war on `moe_fused` 3→24. |
| `cand_sw_wgs_gb16.py` | `OKC_GATHB=16` | WARN, new spill 0→516/404. war 3→6. |
| `cand_sw_wgs_nx2.py` | `OKC_WGSNX=2` | preflight PASS (instr 23568→23783, 0 spills). war 3→4. |
| `cand_sw_wgs_re0.py` | `OKC_WGSREORD=0` | preflight PASS (instr 23568→23409, 0 spills). war 3→4. |

`MANIFEST.json` has `"screen": false` on those four. `screen.py` skips them.

Left out on purpose: NS 4/5 on the small builds (M-RINGNS), WGS NS=4 and `MID_MAX_M=15` (idea 1, `push/cand_mp1.py`), FAST1=3, the constant-lane rejects, WSBLK=3 (hangs), GATHB=0 (slower), WGSGS=4 (C7512 on N=16..32), and the do-not-retry list in `dev/kb/moe_w4a16.md`.

## Preflight (local nvcc 13.0.88, `--jobs 3`, base hard5)

`run_preflight.sh` plus one-off runs for `wgs_nx2` and `wgs_re0`. Logs: `results/*.preflight.txt`. War compare: `war_diff.py` against `results/hard5.preflight.json` (a copy, so no json was written beside the submitted file).

| variant | verdict | changed kernel | spills | war vs hard5 |
|---|---|---|---|---|
| mid_ns2 | PASS | moe_mid instr 5444→5445 | 0/0 | equal |
| mid_blk1 | PASS | moe_mid sass bytes differ, counts match | 0/0 | equal |
| t2_ns2 | PASS | moe_tiny2 instr 5481→5482 | 0/0 | equal |
| t2_f1 | PASS | moe_tiny2 instr 5481→5473 | 0/0 | equal |
| wgs_gs1 | PASS, war gate fail | moe_main_wgs | 0/0 | 3→24 |
| wgs_gb16 | WARN | moe_main_wgs | 516/404 | 3→6 |
| wgs_nx2 | PASS, war gate fail | moe_main_wgs | 0/0 | 3→4 |
| wgs_re0 | PASS, war gate fail | moe_main_wgs | 0/0 | 3→4 |

Hard5 alone: TINY/TINY2 141 regs, MID 144, WGS 96, scored kernels 0 spills. Fallback (not the PRMT path) still spills; it is not a scored build. No scored kernel grew a fence count.

## Box

The spot price is over the cap, so the VM was not started. `localwarm.sh` on the four queued files returned `SWEEP_WARM_OK` (4 modules each, judge image, 03:09–03:11Z) and printed `box not RUNNING; built locally only`. Nothing was pushed. The box job compiles there; unchanged modules keep the `v216h5` cache key.

One next-window line, shapes bs8/bs16/bs32 only, 8 paired reps, `reference.check_implementation` on both sides:

`grok-moe-sw-screen|20m|x|problems/moe_w4a16/push/sweep|python3 problems/moe_w4a16/push/sweep/screen.py`

Output, once the job has run: `results/screen.json`. Ratio is B/A (under 1 means the variant is faster). That file is a screen, not an abstat verdict.

## After the screen

No ranking yet. When `results/screen.json` exists, take the lowest B/A on each bucket among rows with `check_b` true, and only promote a variant whose off-target ratios in that same file are not above 1. For each promoted file, one proper A/B, 6 blocks:

```
AB_A_PATH=problems/moe_w4a16/rebase/cand_vj_hard5.py \
AB_B_PATH=problems/moe_w4a16/push/sweep/<cand>.py \
python3 dev/tools/vj_ab.py run moe --blocks 6
```

bs32 has no queued variant. Every WGS define tried here either spilled or raised `inflight_at_arrive` on `moe_fused`. A bs32 config still has to clear that war gate before it joins this screen.
