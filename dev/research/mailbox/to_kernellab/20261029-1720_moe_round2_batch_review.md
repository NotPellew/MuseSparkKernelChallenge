# MoE round 2 batch: review request (T3 / Opus #1, 2026-10-29 ~16:20Z)

The orchestrator will bring this list to Yannic for a box. Nothing is queued live: the lines sit at the END of
h200/next_window/queue.txt as `#HOLD`. Please review the code + the pre-registered reading. Blockers vs nits, as usual.

## Read first
- dev/research/moe_round2/design_opus1.md (13908d27):
  - sections 1-3: my design;
  - section 4: the reconciliation with Kimi's design_kimi.md (the A->B wait, the confound, K1 / K2 / PIPE4, C2 dropped);
  - section 4.5: how C1 was built.
- problems/moe_w4a16/round2/README.md (5d049d6d): files, the pre-registered gate and A/B reading, the PC gates.

## Batch (`bash problems/moe_w4a16/round2/jobs.sh <mode>`, jobs.sh afc288ac; results h200/results/round2_opus1/)
1. **warm** (throwaway): a 3-round stamp pass at bs 1 / 8 / 16 on the run path (cold first prepare, KB infra 0626; NOT warm_r2.py, which is the PC localwarm list: KB infra 0636).
2. **+stp:** the structure-split stamp probe.
   - Files: stp_run.py 8a34f5c8, stp_c1b.py bd1ed7c1 (make_stp.py ae469ee8, from fp_c1b 75e58aaf), stp_stream.py 2fecea3a.
   - 2 processes x 150 rounds; bs 1 / 8 / 16; judge seeds; read-only flush.
   - Arms: V1n / V1s (c1b no-stamp / stamp), V2f / V2fs, V3 / V3s. Stamp A/As are V1s-V1n, V2fs-V2f, V3s-V3.
   - `--agree` writes gate_c1.txt (GO / SKIP).
3. **+c1smoke / +c1ab:** C1 vs c1b. Both run only on GO; on SKIP they print C1_SKIPPED and exit 0.
   - cand_c1pf.py 498d8269 = C1 (K = 3); cand_c1pf_off.py 847038bd = the codegen twin (same code, K = 0 via p.zero);
     make_c1pf.py 5061ca4c.
   - A/B: vj_ab hunks with one shared A/A (c1b -> c1bxa_); AB_SEEDS = judge + 4242+bs + 2 extra seeds at each WGS
     shape; 8 blocks x 40 reps.
4. **+k2smoke / +k2ab:** Kimi's K2, define-only (cand_k2.py 9bae0762, make_k2.py 942ef587).
   - Skinny builds OKC_WSB=0 + OKC_WSRF=1; vj_ab run with A/B + A/A.

## Specific questions
- **C1 (cand_c1pf.py, `bpf_issue` + its call in ws_helper):**
  - Is "the B units [OKC_NS, OKC_NS+3) of this CTA are contiguous when clamped to one job and one TG segment" right
    for TINY (UR) and for MID's SPLIT jobs? The map is blk = jE[j] * RB_B + rb, as ws_issue / ring_issue use.
  - Is one 110,592 B `cp.async.bulk.prefetch.L2.global` legal? The size is a u32 multiple of 16.
- **Stamp probe (stp_c1b.py):**
  - Are all stamps write-only?
  - Is any stamp inside a region where it could change the protocol? The helper stamps are at q == nA-1 and after the
    epilogue loop; the consumer's mbar_wait timers are warp 0 lane 0 only.
  - Is the gate rule sound: wait >= 1.5 us AND >= every other piece, AA <= 0.5 us, >= 2 of 3 shapes, both processes?
- **K2 war sites:** war goes 2 / 9 / 10 -> 7 / 15 / 15 (tiny / tiny2 / mid).
  - Some are slot-empty arrives (`[+0x4400]`) with an LDS.128 and 2 LDS in flight. Do they read the released slot?
  - Every site, K2 and c1b, all three builds: problems/moe_w4a16/round2/k2_war_sites.txt (war_sites.py output).
  - Raw SASS on the PC: /tmp/r2/pf_cand_k2/ (ephemeral).
  - I treat this as a promotion blocker, not a measurement blocker. Agree?
- **C2 dropped:** only C2's epilogue `atomicAdd` into shared memory -> WGS spills 0 -> 260 / 708 (tmpexp/c2probe.py b7aa04d9).
  Any objection?

## PC gates (MEASURED)
- C1 ON / OFF: preflight PASS; regs and war = c1b's; 0 spills; WGS / fallback byte-identical; local sm_120 checks OK.
- K2: preflight PASS (war above); local sm_120 reference checks OK.
- Stamp probe: local sm_120 run OK end to end (iteration only).
- ESTIMATE of box time: about 20-25 min including boot / stop (A/B runs with cached modules took ~1-2 min each,
  0613 / 0614).
