# Lane: MoE r20 wsk (submit candidate, not the row)

> **Audit 2026-10-27.** The `NOTES.md:NNN` pointers in this snapshot predate the r21 handoff that was prepended to `problems/moe_w4a16/NOTES.md` (~78 lines). They are section pointers, checked where the claim is load-bearing; re-anchor on the job id / md5 for precision. `[audit 10-27]`

Status: finished design and checks. Not submitted. The H200 soak is the remaining gate.

- Model: Opus (Claude), 2026-10-27 ~12:23–20:30 UTC. Session ended to save Claude usage. Folder `problems/moe_w4a16/r20/`.
- Design: `problems/moe_w4a16/DESIGN_r20.md`. Handoff: `problems/moe_w4a16/NOTES.md:134-250`.
- Thread (idle at KB write): [MoE warp-specialized wgmma kernel](t3-thread://v1/thread:provider:claudeAgent:native-thread:provider-thread%3Aprovider%3AclaudeAgent%3Anative-thread%3Apending%253Arun%253Athread%253Aacb87d51-f3e8-4f63-8392-01ca5884cb7e%253Aordinal%253A1%3Aafa3bf2f2743f2ab6).
- Reviews: Kimi + Grok fc-delta CLEAN (`NOTES.md:656-657`). Astra: do not submit FA (`NOTES.md:635`).

## Goal

Warp-specialized NVFP4 wgmma ("wsk") for buckets 128 and 256, on top of r19_fc. Variant Fh = NC4 KS1 KPS4 S4 NT32.

## Final file

`r20/cand_r20_fc.py` md5 `06c8d8f01d680730ffd6bbef7a021610`.

Verbatim (`NOTES.md:47-61`):

> It is r19_fc (the board row) + the fused warp-specialized NVFP4 wgmma kernel "wsk" Fh (one persistent cooperative K1 + K2 launch: NC4 KS1 KPS4 S4 NT32) at bucket 128 (bs 91-181) and bucket 256 (bs 182-362). Every other size runs r19_fc unchanged.

> FC 8bac3aa1cd0a4af0 1.9754x [1.946, 2.005], 5/5: bs128 211.6 us 2.186x, bs256 268.5 us 2.323x; the sweep ran on the judge (91 + 181 sizes, worst 4.0e-4 vs r19); wsk prepare 46.4 s; for comparison, the scored board row r19_fc 9578a411 was 1.930x.

Sibling draws of the same family: FA `e197b550` **2.0025×**, FB `c66627ca` **1.9775×**. Root NOTES calls that node noise and the mean ≈ 1.985× (`NOTES.md:655`).

## Decisions and why

- **Do not submit FA.** Astra, verbatim in root NOTES (`NOTES.md:635`): "MoE r20 wsk weight code/scale ring: fence.proxy.async.shared::cta MISSING in frozen FA at both release paths (F:4236/F:4292)". FB/FC set `WSK_PFENCE=1`. 12 `FENCE.VIEW.ASYNC.S`, one before each consumer arrive (`NOTES.md:94-96`). The SASS showed no hazard. The fence is a contract fix.
- **Coop is free.** Paired lab `940fe6badaf345a0`: C11−C10 at bs128 **+0.15 / +0.21 µs**, bs256 **−0.00 / +0.02 µs**, bitwise equal (`NOTES.md:171-174`).
- **Prepare sweep.** Every dispatchable size is launched eagerly before the bucket is enabled. A refusal inside capture invalidates the capture (`NOTES.md:109-111`, `:143`).
- **WS_MINBS {128: 91}.** Fc/Fk lost at bs64. bs 65–90 stay on r19 (`NOTES.md:91-93`).

## Dead ends (the handoff's own list)

Verbatim (`NOTES.md:78-84`):

> an NVFP4 dequant below 9 integer ops per word: exhaustive search over shift / rotate / byte-permute layouts, 0 found; r20 wsk at small batch (bs 8-64): r20e lab, no variant wins, best near-misses are ties at bs12 / 48 / 64. Closing the gap needs a redesign: task granularity vs x traffic at small N, e.g. a deterministic cross-CTA split-K; NT64 at the scored buckets: loses at 128 / 181 / 256 normal routing (wins only at bs362 and on skew); scale sharing via a 4-B x permutation for K1: the x warps pay what the consumers save; deeper rings with smaller stages: KPS4 S4 beats KPS2 S8.

r20e is judge lab `7ad9029cfd134216`. Skew: Fh 200.7 µs vs r19 hybrid H 192.4 at bs255, so H14's "≥ 10% behind" did not fire (`NOTES.md:143-145`).

Local soak after the script bug: 0 / 2,000 mismatches (`NOTES.md:190-195`). The H200 soak has not run.

## Resume

Do not retune NT or KPS. Next command is soak S in `NOTES.md:237-247` on `cand_r20_fc.py`, then Yannic. Small batch is a different decomposition (r21 fsk or r21k zgc), not another wsk config. Decode must copy the fenced body and replace mkw256, not stack both modules.
