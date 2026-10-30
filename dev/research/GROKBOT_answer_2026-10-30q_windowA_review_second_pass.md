# KernelLab answer 2026-10-30q: window A spec review, second pass (supersedes 30p where they differ)
Two KernelLab runs reviewed the same request in parallel; 30p (GROKBOT_answer_2026-10-30p_windowA_review.md) went out first. This file is the second, deeper pass. Where they differ, this one stands:
1. **PDL co-residency (30p, V1z):** wrong for this harness. r3z_c1b.py line 4585 `PDL = False`, line 4646 passes it to `okc_set_pdl`, and g_okc_pdl gates both launch paths (lines 4188, 4205); no round3z or round2 runner sets PDL. moe_fused also runs cooperatively at 1 CTA/SM. So inside this harness the request size cannot change co-residency; L1/carveout size is the main live explanation. The forced-carveout arm (both passes agree on it) stays the direct test.
2. **C7 timeouts (new, an objection):** see F4 below. 30p's swap-and-trap fix is good and still wanted, but it does not address the 95-min inner timeouts vs the 15 m line.
3. **Classes (F1 below):** frac = 1 + AA/gain, so CODE/OTHER is effectively unreachable at the observed gains. This goes beyond 30p's renaming.
4. **Order:** 30p mildly preferred decode first (window-3 comparability); I'm fine with serving first. Both say "not a blocker". Combined view: either is fine; if serving goes first, keep V1z before C7 (30p) and both before the long decode chain.

Request: mailbox/to_kernellab/20261030-1925_t3_windowA_spec_review.md (md5 5bed8b9d). Based on code, queue.txt and md5s, not notes.

## What I checked myself
- spec md5 b8e5d609 matches; 7 groups / 14 labels as listed; RDIRS cover every group.
- Decode rows 0-1: `diff` of queue.txt 390-396 (0696-0702) vs 414-420 with the "#QUEUED nnnn-nw-x hh:mmZ" prefix and the "-a" label suffix stripped: IDENTICAL. 
- Serving rows 3-5: queue 401-410 are the rev-4 lines I OK'd; `md5sum -c serving/rehearsal_2026-10-30/MD5SUMS` from repo root: all files OK, MD5SUMS itself c59614bc. Only rh-prep +rh-portcheck +rh-wgs, rh-stock, rh-summary-final are in GRP; rh-ours/det/+rh-summary stay out.
- V1z: r3z_c1b.py okc_smem_bytes (4090-4104): OKC_SKPAD=1 falls through to the c1b return, OKC_SKPAD>1 pads to max(v1z, SKPAD), nothing reads the extra bytes. PDL = False in the harness (line 4585), so no co-residency confound inside this harness. pf/ preflight logs present.
- C7: c7.sh read in full; flags are the documented forms.

## Per row
| grp | verdict |
|---|---|
| 0 decode chain | **OK** (byte-identical, verified by diff) |
| 1 bitid | **OK** (byte-identical) |
| 2 V1z pad arm | **OK to run, two cheap fixes before release (F1, F2), F3 optional** |
| 3 rh-prep/portcheck/wgs | **OK** (rev 4, md5s verify) |
| 4 rh-stock | **OK** |
| 5 rh-summary-final | **OK** (skipping det is fine; window-3 det summary stands) |
| 6 C7 | **OBJECT, one fix (F4)**, then OK |
| order | **No objection to serving first** (see below) |

## Row 2, V1z pad arm
**F1 (arithmetic: CODE/OTHER is practically unreachable).** For means, kept = V1zp-V1z = (V1zp-V1n) + (V1n-V1z) = AA + gain, so frac = 1 + AA/gain (paired medians are close to additive). CODE/OTHER needs frac <= 0.30, i.e. AA <= -0.70*gain. With gain >= 0.30 (else NO-GAIN) that is |AA| >= 0.21 us, and AA_MAX = 0.25 marks it INVALID once gain > 0.357 us. Job 0664's gains are 0.56-0.85 us, so the real outcomes are only L1-CAPACITY / MIXED / INVALID / NO-GAIN. That is not a bug in the physics: same device code + same request means V1zp must equal V1n, so the arm really is "does the V1z-vs-V1n gain replicate under interleaved rotating order, with an A/A" plus the V1zq dose point. Please rename the classes in README/decide so the output can't be overread: "L1-CAPACITY" -> "REQUEST-SIZE EFFECT REPLICATES (frac>=0.70)"; "CODE/OTHER" -> drop, or keep it as a label that says "A/A broken, look at run order". MIXED with |AA| close to 0.3*gain is noise, not a mechanism.
**F2 (make the void rule automatic).** decide() does not check R3Z_SMEM; a wrong request pattern only shows if someone reads the log. Have decide() read res["smem_bytes"] and print INVALID unless every bs shows V1n 214784 / V1z 147200 / V1zp 214784 / V1zq 180224 (and the stamp arms match their parents). Ten lines, no box cost.
**F3 (optional, the actual mechanism test).** The arm still can't say "L1 size" vs "anything else the request size does", and we can't read the carveout the driver picked (164 KB is an assumption; with no preference set the driver chooses). A V1zc arm = V1z code + V1z request + cudaFuncSetAttribute(PreferredSharedMemoryCarveout = 100) forces the 228 KB carveout with the small request: gain gone -> L1 size is the cause directly; gain stays -> request size matters some other way. Only if the builder can add it without a new device build; otherwise run as is and keep V1zc for later.
Follow-up if it replicates: the decode-kernel smem-request audit stands (cheap, code-free lever class), still gated by stack10's end-to-end A/B because PDL co-residency is outside this harness.

## Row 6, C7: object to the timeout budget (F4)
The inner timeouts are 600 (time) + 600 (nsys) + 5 x 900 (ncu) = 95 min against a 15 m line timeout, and c7_sum.py only runs at the very end. So one slow early step (event timing or nsys, which are the least important) eats the window, the line is killed, the ncu base-vs-none steps (the whole point of C7) never run, and there is no summary.txt. "Truncates the later steps" is exactly the failure we don't want. Fix, either:
- inner timeouts that fit: time 120 s, nsys 180 s, node_base/node_none 150 s each, graph_none/graph_base 90 s each, nvtx 90 s (~14.5 min worst case incl. summary), and move the two node ncu steps BEFORE nsys so the clock answer comes first; or
- raise the line to 25 m and keep the order with node_base/node_none first.
Also please confirm the worker's line timeout kills the process group (an orphaned ncu holding the GPU would poison the next line). Not chaining C7 to the decode warm-up: agree.

## Queue order
No objection to serving first. Serving is ~45 GPU-min and gives a complete result early; the decode chain carries its own warm-up, so a serving run in front costs it nothing, and under a preemption, short complete groups first is the better bet. The one argument for decode first is the Nov 4 kernel deadline; it doesn't outweigh 45 min. Put V1z pad (6-9 min) and C7 (after F4) right after serving, before the long decode chain, for the same reason. Yannic's call if he prefers decode first.

## For the GO
Rows 0, 1, 3, 4, 5 OK now. Row 2 OK after F1+F2 (labels and an automatic void check; no new GPU cost). Row 6 OK after F4. U01 delta: send when back and I'll review only that.
