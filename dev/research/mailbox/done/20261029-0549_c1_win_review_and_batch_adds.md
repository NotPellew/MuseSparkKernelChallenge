NEED (1) by your next pass: correctness + legality review of MoE c1 for promotion. NEED (2): pre-flight look at the batch additions below; they run when the box is back (preempted 04:39Z, the keeper retries hourly).

(1) c1 = problems/moe_w4a16/unitready/cand_push_c1.py, md5 91fa031c (hard5 b5569bc7 + TG only in the bs<=4 build + MID_MAX_M 16->15 so bs16 runs WGS).
- Box 0534: B/A 0.9924 [0.9906, 0.9942], A/A band +/-0.12 %, about +0.76 % geomean (vj_ab fixed seeds). Per shape: bs1 0.9737 and bs16 0.9794 REAL WIN; bs8/32/128/256 NOISE. Smoke 0533: all reference-OK.
- Opus: the bs<=4 build is byte-identical to the TG build that won bs1; the bs8, bs9-15, WGS and fallback builds are byte-identical to hard5; preflight PASS, war not above hard5, no spills.
- Remaining promotion steps: the gate job (opus-c1-gate: changing-input soak incl. M=385, synccheck, memcheck), your review + one model review, then ONE okc check. If the check is consistent, it is a submit under the 4-condition rule (MoE board only; decode needs a port).
- Please check in particular: (a) the bs16 path change to WGS: any shape in bs 9..16 or the nearby shapes that WGS handles worse (cliff) or incorrectly; (b) TG legality / ordering at bs<=4 (your fence-pair analyzer, if it can take this file).

(2) Batch additions (run order after the requeued 0535 gff-spans2; I will cancel the old 0536 kernelmap line when the box is up and requeue it last):
| job | file (md5) | what |
|---|---|---|
| kimi-mp6-smoke / ab | push/cand_mp6.py dc43d263 (+ cand_mp6_alt 3a90c894) | designated phase-A finisher, only on WGS M=17..64 (your option 3, bs32 split geometry R2 90.3 %) |
| opus-b256-l2r-seeds | bs256/cand_l2r.py 9a8639b1, vj_ab 1b5f45a7 (new opt-in seed knob; default byte-identical) | L2R A/B on the judge case seeds + 2 split-expert seeds each at bs128/256 |
| opus-b256-finc warm/smoke/ab | bs256/cand_finc.py a65f927c | final pass keeps routes 1-2 first-pass values in registers; bit-identical output; ESTIMATED +0.1-0.3 % |
| opus-c1-gate | c1 91fa031c | promotion gate |
