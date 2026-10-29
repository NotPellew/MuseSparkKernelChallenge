# Full-attention desk study for decode_layer

Scope: desk study only; no GPU box, `okc`, or git mutation. Board file reviewed: `problems/decode_layer/np2rr_v2b/cand_v2bw4.py`; current candidate: `problems/decode_layer/stack/cand_stack8d.py`. The scoring target used here is the brief's **2.1229 → 2.155–2.16** (DERIVED requirement: **+1.512% / +1.748%**).

## Executive decision

- Decode already runs the newer vjeux `attn_kernel` family, not the attention board's WV9 family. The old W1 WV9 role-budget lead therefore does **not** transfer. The newer full-q8/load-path findings do transfer mechanistically, but decode uses different q8 build flags, so reproduce that configuration first.
- Porting the attention board's WV9 route is technically possible but is a measured regression, not a candidate: the paired rebase comparison found vjeux faster on every attention shape (**×1.07–1.47**, MEASURED `problems/decode_layer/rebase/NOTES.md:427-430`).
- Eliminating the entire measured curve gap on all four requested full shapes is worth only **+1.162% decode** (DERIVED from the table below), below the **+1.512–1.748%** target. Thus this lane cannot close the top-50 gap alone under the measured curve model.
- Best decode-% per build-day: probe the q8 build-flag mismatch first. A production LDG gather is the largest remaining load-side research lever but is high-risk and much smaller in decode units than the raw bandwidth gap suggests. A new tail scheduler/reduction tree remains open but low-value. WV9 is a no-build.

## 1. Exact kernel and variant at each full shape

The launch rule for full layers with more than one request returns `flat=1`, `n_splits=264`, and `nc=1` on the 132-SM H200 (DERIVED from MEASURED `problems/decode_layer/stack/cand_stack8d.py:5323-5331`). The launcher selects `attn_kernel<L,true>` (`:5010-5014`), with q8 cooperative finalization enabled when all 264 CTAs are resident (`:14748-14757`). The current judge profile confirms the instantiated templates:

| shape | q_len | current decode kernel and plan | current stack8d profile |
|---|---:|---|---:|
| decode-16 full | 1 | `attn_kernel<1,true,0>`; flat, 264 CTAs, `nc=1`, non-cooperative finalize, even W0 split (DERIVED plan; MEASURED template `problems/decode_layer/stack/profiles/cand_stack8d.7b0386c2ece04d7a.txt:63`) | **88.5 µs** (MEASURED same file `:63`) |
| decode-32 full | 1 | same template and plan (DERIVED plan; MEASURED template same file `:93`) | **171.6 µs** (MEASURED same file `:93`) |
| verify-16 full | 8 | `attn_kernel<8,true,0>`; flat, 264 CTAs = two/SM, `nc=1`, cooperative grid finalize, W0 share 1135/2048 (DERIVED plan; MEASURED W0 `cand_stack8d.py:5317` and template profile `:149`) | **104.7 µs** (MEASURED same file `:149`) |
| verify-32 full | 8 | same template and plan (DERIVED plan; MEASURED template same file `:175`) | **190.1 µs** (MEASURED same file `:175`) |

The board and current candidate have byte-identical `ATT7_CUDA_SRC` (DERIVED by parsing and hashing both strings; sources at `np2rr_v2b/cand_v2bw4.py:349` and `stack/cand_stack8d.py:349`). Their `_plan7` rule is also the same apart from line drift. Therefore the roofline measurements on np2b describe the same attention implementation used by both files.

### Relation to the attention lane

**Not WV9.** The attention board F-d route for full verify is `_pre_kernel_r` + `wv9_kernel<128,4,2,1,15136>` + `merge_tu<8>` (MEASURED `problems/attention_decode/cand_r12_frozen_d.py:3369`; the W1 lab pins that route at `r13/w1/cand_w1_lab.py:7794-7799`). Decode instead uses one `attn_kernel<8,true,0>` launch. W1's loader/transposer/consumer role budget and `merge_tu` lead are for a different kernel.

**Same vjeux device math as the newer full-q8 studies, with a build-configuration caveat.** A source comparison of decode's `ATT7_CUDA_SRC` with `attention_decode/rebase/cand_vj_hard3.py`'s `CUDA_SRC` finds the same device implementation; decode adds its cooperative-launch hardening (DERIVED from `stack/cand_stack8d.py:349` and `rebase/cand_vj_hard3.py:266`). However:

- decode compiles `QDIRECT=0, PK2=0, W0ENABLE=1` (MEASURED `stack/cand_stack8d.py:5233-5235`);
- hard3's defaults are `PK2=1` and `W0ENABLE=0` (MEASURED `attention_decode/rebase/cand_vj_hard3.py:489-490,622-625`), with no overriding flag in its normal build (`:5131-5142`);
- the full-q8 lab's base arm uses those hard3 defaults; W0 is a separate opt-in arm (MEASURED `attention_decode/fullq8/phase0.py:24-39`).

`QDIRECT` does not affect the flat producer path, but `PK2` and W0 do affect verify-16/32. Consequently the full-q8/load-path mechanisms are relevant, while their absolute ceilings need a same-configuration decode check. The load-path report itself says q1 needs a separate layout audit (MEASURED `dev/research/ATTN_FULLQ8_LOADPATH_2026-10-28.md:10`).

W2 and A-SP-B1/A-SP-PREM are sliding-path items and do not open a full-verify lever. A-SP-RTREE is explicitly a full-q8 idea, but was only desk-estimated and not built (MEASURED status `dev/kb/attention_decode.md:205-210`; detail `problems/attention_decode/single_phase/HANDOFF.md:41-61`).

## 2. Curve floor, measured time, gap, and decode-score value

The floor is the measured size-dependent single-stream curve, not the 4.8 TB/s task roof. `t_curve` linearly interpolates the measured eight-CTA/SM read-kernel points (MEASURED implementation `problems/decode_layer/rebase/lab/roofline.py:140-153`; curve summary `ROOFLINE_np2b.md:24-29`). Relevant measured anchors include 256 MB / 59.120 µs, 347 MB / 79.264 µs, 660 MB / 149.504 µs, and 1024 MB / 230.048 µs (`rebase/lab/results/fusion/bw_probe.json:215-240`).

For each row: **bytes and time are MEASURED; floor, gap, rate, and closure values are DERIVED.** The rate is `100 × (16/372) / stack8b_span`; closure uses the exact log form `100 × (16/372) × ln(span / (span − x·gap))`. Stack8b spans and the equivalent rounded `%/µs` conversions are MEASURED in `stack/NEXT_LEVERS.md:7-18`.

| shape | DRAM MB | time µs | curve floor µs | gap µs | decode %/µs | +25% gap closure | +50% | +100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| decode-16 full | 335.72 (`ROOFLINE_np2b.md:276`) | 88.34 (same) | 76.77 | 11.57 | 0.01876 | 0.0546% | 0.1099% | 0.2227% |
| decode-32 full | 671.82 (`:305`) | 169.53 (same) | 152.12 | 17.41 | 0.01339 | 0.0587% | 0.1182% | 0.2397% |
| verify-16 full | 337.84 (`:362`) | 103.34 (same) | 77.24 | 26.10 | 0.01283 | 0.0846% | 0.1708% | 0.3487% |
| verify-32 full | 667.05 (`:390`) | 188.74 (same) | 151.06 | 37.68 | 0.00893 | 0.0850% | 0.1716% | 0.3504% |
| **total** | — | — | — | — | — | **0.2828%** | **0.5705%** | **1.1615%** |

These are upper bounds on recovering the whole gap, not candidate predictions. Decode-32 full is already near the large-kernel stream curve (**3.96 TB/s**, MEASURED `ROOFLINE_np2b.md:305`), while verify-16/32 are at **3.27 / 3.53 TB/s** (MEASURED `:362,390`). The current stack8d profile's **88.5 / 171.6 / 104.7 / 190.1 µs** is a close cross-check on the np2b times (MEASURED citations in §1).

### Score-claim reconciliation

The verify-16 and verify-32 full curve ceilings sum to only **+0.699% decode** (DERIVED from the table). A **+0.4%** gain requires closing **57%** of that sum; **+0.8%** requires **114%** (DERIVED). The reported “best +1.0% at v16 / +1.4% at v32” therefore cannot be decode-score percentages under the stated curve/LOADONLY model; they may belong to another scoring denominator. Even perfect closure of all four requested shapes leaves a **0.35–0.59 percentage-point** shortfall to the top-50 target (DERIVED).

## 3. What limits full verify q8

The newer measurements separate four non-additive mechanisms:

1. **Producer/load path dominates.** On the full-q8 lab, base/load-only times are **99.46 / 92.37 µs at b16** and **181.30 / 173.44 µs at b32** (MEASURED `problems/attention_decode/fullq8/HANDOFF.md:50-65`). The later deep dive measures exposed consumer work of only **6.240 / 6.672 µs** (MEASURED `dev/research/ATTN_FULLQ8_LOADPATH_2026-10-28.md:252-266`). This refutes treating all consumer work as the main gap.
2. **The real paged pattern, not bulk DRAM, sets the load ceiling.** Split-grid LDG reaches **4.053 TB/s**, independently **4.074 TB/s** by NCU; sorting is neutral, while physical contiguity explains most of the remaining gap to bulk copies (MEASURED same report `:144-150`). There is no material cold-L2 overfetch and producer issue is not saturated (`:120-142`). Thus 4.45 TB/s is not a valid production expectation for this gather.
3. **Merge/finalize and scheduler imbalance remain.** Total merge/finalize costs **8.176 / 8.304 µs**; the slowest-CTA tails are **8.032 / 10.016 µs**, but final output work is only **1.071 / 1.346 µs** (MEASURED same report `:252-273`). Most of the tail is waiting for the slowest stream, not reduction arithmetic.
4. **Prologue is secondary.** At b32, partition plus segment-list construction is **2.688 µs**, actual Q staging **0.768 µs**, and reduction issue about **0.70 µs** (MEASURED same report `:268-273`).

Already closed: deeper page-index prefetch, W0 re-tuning, PV defer, explicit ping-pong, five/six stages, larger grids, swaphalf, SEGK, yield, last-CTA finalize, extra workspace copies, and dynamic spilling builds (MEASURED summaries `fullq8/HANDOFF.md:91-108` and `ATTN_FULLQ8_LOADPATH_2026-10-28.md:275-324`). A new proposal must be materially different, not another knob sweep.

## 4. Should the attention board WV9 kernel be ported?

**No.** It is interface-compatible rather than mathematically blocked: `_run_wv9` shows the required pre-kernel, workspace, main kernel, and merge sequence (MEASURED `problems/attention_decode/r13/w1/cand_w1_lab.py:7223-7255`). But it would be a three-node replacement for `_decode_attention7`, not a variant switch in the current one-node call.

Evidence against spending a build-day:

- The direct paired rebase experiment already rejected F-d: vjeux won every one of the 12 shapes by **×1.07–1.47** (MEASURED `problems/decode_layer/rebase/NOTES.md:427-430`).
- F-d's own board profile reports verify-16 GPU busy **106.1 µs** = main **99.3**, merge **9.8**, pre **1.8**, with overlap; verify-32 **195.4 µs** = main **190.2**, merge **8.8**, pre **1.8** (MEASURED `problems/attention_decode/profiles/cand_r12_frozen_d.fe834b0689e44541.txt:78-100`). Against decode's np2b times, a simple cross-profile substitution is **−0.035% / −0.059% decode**, **−0.095% total** (DERIVED, not a paired measurement; the paired verdict above is the decision evidence).
- Even the old W1 load-only diagnostic is not a free port: its **98.9 / 180.3 µs** ring-only times exclude pre-processing and merge (MEASURED `problems/attention_decode/NOTES.md:875-890`). The current kernel's own later load-path measurements are already better at b32 (**174.848 µs**, MEASURED `ATTN_FULLQ8_LOADPATH_2026-10-28.md:256-264`).

Reconsider only after a same-node paired WV9-versus-hard3 result of **≤0.97 on both** full-verify shapes (ESTIMATE adoption gate), followed by an in-layer A/B. Do not port W1 on the strength of its old DRAM-floor arithmetic.

## 5. Levers ranked by decode-% per build-day

All gains, efforts, and ratios in this table are **ESTIMATE** unless a measured/derived basis is named. Days include implementation and normal correctness/A/B gates, not just box minutes. “Best” is a ceiling, not a forecast. Ranking uses the central realistic gain / central effort.

| rank | lever | realistic decode gain | best decode gain | build-days | central %/day | risk and basis |
|---:|---|---:|---:|---:|---:|---|
| 1 | **Match hard3 q8 flags: PK2 on, W0 off** | +0.03–0.08% | +0.15% | 0.05 | 1.10 | LOW–MEDIUM. W0-off alone is **+0.030%** (DERIVED from MEASURED W0-on losses **1.512% / 0.603%**, `fullq8/results/ma_w0/verdict_w0.json:10-13,26-33,50-56`). PK2's incremental gain is unmeasured; best assumes about 5% on both q8 shapes. |
| 2 | **Production-feasible split-grid LDG load path** | +0.05–0.15% | +0.36% across all four shapes | 2–4 | 0.033 | VERY HIGH. The only real-pattern arm reaching **4.053 TB/s**; production occupancy/integration is unproven and every full-grid cp.async alternative lost (MEASURED `ATTN_FULLQ8_LOADPATH_2026-10-28.md:235-248,289-324`). Best combines DERIVED verify ceilings **+0.234%** and q1 ceilings **+0.123%** from `:98-105,289-316`. |
| 3 | **Flat prologue partition/segment specialization** | +0.01–0.03% | +0.04% | 0.5–1 | 0.027 | MEDIUM. Attacks the measured **2.688 µs** b32 partition/list work, not the small Q load (MEASURED same report `:268-273`). v16 benefit is assumed, not measured. |
| 4 | **Static-head + light ticketed tail scheduler, optionally per-request reduction tree** | +0.03–0.06% | +0.11% | 1–3 | 0.023 | HIGH. New mechanism required. A-SP-RTREE estimated central **+0.04%**, and **+0.11%** at 5 µs saved on both shapes (ESTIMATE grounded in MEASURED `single_phase/HANDOFF.md:41-61`). Last-CTA, yield, SEGK, and the spilling dynamic scheduler are closed. |
| 5 | **Materially new consumer tile pipeline** | +0.03–0.07% | +0.14% | 2–4 | 0.017 | HIGH. Best is the DERIVED exposed-compute ceiling from measured **6.240 / 6.672 µs** (`ATTN_FULLQ8_LOADPATH_2026-10-28.md:256-266`). Ping-pong and PV defer are closed; this must shorten the chain or release stages earlier, not repeat them. |

The realistic **+0.4–0.8%** orchestration range is possible only as a multi-mechanism, near-complete rewrite of the verify load/merge path at the bottom of its range; the upper part exceeds the verify-only measured curve ceiling (DERIVED in §2). With the Nov 4 deadline, do not start a multi-day LDG/consumer rewrite without first passing the cheap configuration probe and having a concrete production-occupancy design.

## 6. Cheapest box probe (script prepared, not run)

Script: `problems/decode_layer/attn_full/probe_flags.py`. It builds five modules from the current decode source: base, separately built base2, PK2-only, W0-off-only, and both changes. QDIRECT stays fixed to isolate the q8-flat question. It checks every arm against the reference, then runs **24 rotated cold-L2 CUDA-graph replays** on verify-16 and verify-32 full with a 512 MiB flush and measured graph-overhead subtraction (DERIVED protocol from the existing full-q8 harness). Expected wall time is **5–10 min including compilation** (ESTIMATE; not measured here). No queue line is staged.

Pre-registered decision:

- **PROBE_INVALID_AA:** any reference check fails, or base2/base is outside **±1%** on either shape. The measurement is invalid; do not judge the candidate.
- **PROBE_GO:** both-changes is at least **2% faster than base on each shape**, and its median is no more than **2% above** the measured hard3 anchors **98.192 / 181.520 µs** (MEASURED `ATTN_FULLQ8_LOADPATH_2026-10-28.md:256-260`). This supports both the flag patch and transferring the full-q8 load-path diagnosis; next run one paired in-layer A/B and the usual gates.
- **PROBE_FLAG_ONLY:** the same 2% win holds but the anchors do not reproduce. Take only the flag change to an in-layer A/B; do not use the standalone load-path ceilings to justify a multi-day build.
- **PROBE_NO_GO:** the 2% win fails on either shape. Stop this track; do not rationalize a structural rewrite from the old W1 floor gap.

This is the highest-value cheap probe because it simultaneously tests a shippable configuration change and whether the newer attention lane's measurements are valid on decode's actual build.
