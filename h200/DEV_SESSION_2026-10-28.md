# H200 dev session (rental #2, 2–3 h, interactive) — orchestrator agenda

**Moved up: Yannic (14:52 UTC 10-27): as soon as the prep is ready — target start ~16:15–16:30 UTC on 2026-10-27.**

Driver: `h200/remote_dev.sh` (RUNBOOK §10): `up | sync | run [--timeout S] [--env K=V] -- CMD | fetch | down | status`.
Start: Yannic starts `plum-chicken-instance-5` in the Nebius console and sends the IP →
`bash h200/ssh_setup.sh --host <ip>` → `bash h200/remote_dev.sh up okc-h200` → verify remote_dev live (first minutes:
`status`, a trivial `run -- nvidia-smi`, one `sync` + `fetch` round trip). Board pins: h200/BOARD.json (10-27 rows,
preflight OK). No `okc submit` from the session; each freeze → one exact-file `okc check`, submit needs Yannic.

## Prep status (2026-10-27 evening)
- [x] O1–O6 drivers in h200/dev1028/ (DeepSeek, done 15:2x UTC; README.md; run_all_orch.sh = O3b, O3, O5b, O2, O1, O6, 45–70 min; ncu items need `nvidia-smi -lgc 1980,1980`, done by `up`). O5b/O6/O1/O2 wrappers ran locally for real; O3/O3b parsers validated on rental-#1 exports; ncu counters blocked locally. O1 local racecheck 25 errors = cp.async/mbarrier blind spot (Grok, REVIEW_grok_r12b.md; sync-load rebuild 0 hazards) → o1.sh/o2.sh now pass `--racecheck-memcpy-async no` like gate_r11.sh. O2 is now part of the MoE agent's P5 → run O2 only if P5 does not cover r19_fc.
- [ ] Agent agendas collected: attention ✓ (top of problems/attention_decode/NOTES.md), MoE ✓ (75 min, top of problems/moe_w4a16/NOTES.md), decode port ✓ (51 min, top of problems/decode_layer/NOTES.md; lab o14/cand_o11a_lab_cz.py, local gate ALL OK), bf16 ✓ (18 min, dev/r12/NOTES.md).
- [ ] One consolidated time-boxed run order below (GPU is serialized by the VM-side lock: agents' runs interleave with the orchestrator batch).
- [x] h200/LEADS.json: not needed for the dev session (every agent command names its synced file directly); repoint after the session if a lead becomes a row.
- [ ] Image freshness: the judge logs do not expose the image digest; at `up`, run `docker pull` on the VM (a no-op in seconds if unchanged, ~9 min if the tag moved) and record the digest.

- [x] Job queue + lanes in h200/remote_dev.sh (DeepSeek, tested locally with stand-ins; RUNBOOK §10a): `queue [--shared|--cpu] --label L -- CMD` → id; `jobs`, `wait ID`, `log ID`, `cancel ID`.

## GO sequence (orchestrator)
1. Yannic starts plum-chicken-instance-5 → IP. `bash h200/ssh_setup.sh --host <ip>`.
2. `bash h200/remote_dev.sh up okc-h200` (clock lock, DCGM stop, rsync, okc_dev, worker). `status`; `run -- nvidia-smi`.
   Image: record the VM image digest (`docker image inspect`) and compare with `docker manifest inspect lmsysorg/sglang:dev-muse-spark-open` (no download); pull only if it moved and the session is long.
3. `sync` problems/moe_w4a16 problems/attention_decode problems/decode_layer dev/r12 h200/dev1028 (one call).
4. Queue in run order: MoE P1 → orch O3b → attention sd1 ncu + lab4 → MoE P2 → orch O3 → O5b → attention lab6 → bf16 lab4 + lab6_cheap → decode h200_ab → MoE P3/P4 → O6 → attention nsys; `--cpu` prebuilds first where agents have them; sanitizers (`--shared`) last: decode san, O1, MoE P5, attention gates.
5. Tell each agent: "okc_dev up — queue your items with label <agent>-<item> now (independent ones at once, dependent ones after `wait`), read with `wait`/`log`, fetch your outputs; never `okc` from the VM." Resume the attention agent via SendMessage.
6. Watch `jobs`; when the queue runs dry and nothing is ready → fetch → `down` → tell Yannic to STOP the VM.

## 0. Verify tooling (≤ 10 min)
- remote_dev.sh `up` (clock lock 1980/3201, DCGM stop, container `okc_dev`), `run`, `fetch`, VM-side run lock.

## 1. Orchestrator items (fixed)
| # | item | why | est. |
|---|---|---|---|
| O1 | real-HW compute-sanitizer (racecheck + synccheck + memcheck) on attention r11_b B33–64 routes (WV9 static SYNC, merge_t<4>) | both reviews: only sm_120 emulation so far | 10 min |
| O2 | (MERGED into the MoE agent's P5) real-HW sanitizer on MoE r19_fc mkw buckets 256/512/1024/2048 (native wgmma, a4 cold hybrid, W128/S=8 one-pass) | Kimi + Grok: judge-only coverage | 10 min |
| O3 | **decode chain nsys timeline** under graph replay, cold L2, all 12 scored shapes (+ T1 nearby): per-kernel start/end, idle gaps between links, PDL overlap, HBM throughput per stage | the judge profile folds PDL wait into kernel rows; real gaps decide the decode fusion round (router→pooler, combine→K2 epilogue, boundaries) | 10–15 min |
| O3b | **DRAM bytes + achieved bandwidth per decode kernel** (ncu `dram__bytes_read.sum`, `gpu__time_duration.sum` per kernel on the graph-replayed layer, T1 sliding/full + T16/T32; or nsys `--gpu-metrics-devices=all` DRAM throughput timeline) | DeepSeek decode ideas: projections may stream at only 1.5–3.1 TB/s vs MoE 4.6 TB/s (claim under Grok verification; exact metric list in dev/research/ideas/VERIFY_decode_2026-10-27.md) — this decides whether the decode round is a projection-bandwidth round or a fusion round | 15–20 min |
| O4 | ~~attention full-B1 gap~~ DROPPED (both verifiers: the 4.6 µs is the documented warm-L2 vs cold-DRAM effect, DESIGN_r9_roofline.md:102-104; median_ns is back-solved, so 'table − kernels' is not a time) | — | 0 |
| O5b | bf16 byte model: ncu `dram__bytes_read.sum` vs `lts__t_bytes.sum` on pooler m=16, m=32, m=256 (board kernels, cold L2) | settles whether x re-reads hit DRAM (IDEAS_bf16 headline; Grok: L2 hits) | 10 min |
| O6 | in-image BF16 GEMMs (deep_gemm / flashinfer) at m=128/256 vs our cuBLASLt route + their prepare/JIT cost (backlog X1) | possible bf16 win; measure only | 10 min |
| O5 | bf16 timeline for router m=32 (rk_zero) and qkv/pooler m=128 (splitKreduce) if Grok's check has not answered it | helper-kernel cost under graphs | 5 min |

## 1b. If time (prefill, off the overall board; both verifiers agree)
- P3: run problems/prefill_layer/r10/cand_r10_lab4.py unchanged (~10 min). P4: ncu of the 16K grouped GEMM (in-situ TF vs lab). P2: boundary-epilogue micro at T=16384.


## GPU-time optimisation (15:15 UTC; Yannic: "is our H200 time optimized?")
1. **No idle gaps between jobs:** FIFO job queue on the VM (`remote_dev.sh queue/jobs/wait/log/cancel`, DeepSeek building it). Every agent enqueues its independent items up front in the run order below, and only dependent items after it reads a result → the GPU runs back to back instead of waiting 1–3 min per job for an LLM turn.
2. **Two lanes:** exclusive (timing, ncu, nsys: default) vs `--shared` (sanitizers, every-rep-checked correctness: up to 2 together, never during an exclusive job) → the ~60 min sanitizer block shrinks to ~30.
3. **CPU lane** (`--cpu`, no GPU lock): pre-build every load_inline extension cache on the VM during slots 1–2 (agents add a BUILD_ONLY mode where cheap), so later slots don't pay 37–50 s per build on the GPU clock.
4. **Trims:** O3 timeline → 6 shapes (T1 s/f, T16 s, T32 s/f, T256 f): both verifiers price the remaining fusions at 0.1–0.4% each; attention item 4 drops the fd1 part (the full-d1 'hole' is the documented warm-L2 effect); O6 last.
5. **Stop rule:** when the queue runs dry and no agent has a ready job, stop the VM (Yannic: "stop sooner if you can't keep the GPU busy").

## Time budget (all agendas in, 15:20 UTC)
Exclusive lane ≈ 165 min: setup 10 · MoE P1/P2/P3+P4 36 · attention sd1 ncu (index 0) 7 + lab4 15 + lab6 15 + nsys sv1/sv16 7 · orchestrator O3b 15 + O3 10 + O5b 8 + O6 8 · bf16 18 · decode A/B 15.
Shared lane (2 at a time, never during exclusive) ≈ 50 min for 94 serial: MoE P5 30 · attention gates 20 · decode sanitizers 36 · O1 8.
→ **≈ 3 h 40 incl. teardown; ≈ 3 h if the shared block keeps only decode + O1 (the submit candidates).** Attention items 3/5/7/8 only if a gap appears.
 (consolidated; GPU is serialized by the VM-side lock — each agent runs ONLY when the orchestrator gives it its slot)
Draft 15:05 UTC; bf16 + decode-port items to be slotted when their agendas land. Minutes = GPU minutes (estimates).
| slot | who | item | min | why first |
|---|---|---|---|---|
| 0 | orch | `up` (+ `docker pull` digest check), status, trivial run, sync all problem dirs | 10 | tooling |
| 1 | Opus MoE | P1 r20d engine A/B (pays the ~2.5 min wsk compile once) | 10 | the main MoE/decode lever |
| 2 | orch | O3b decode ncu DRAM bytes/rate per kernel (T1s, T1f, T16, T32) | 15–20 | decides the decode round |
| 3 | Opus attention | item 1 ncu sd1 SL kernel (index 0 only first) | 7 | 1.33 %/µs shape |
| 4 | Opus attention | item 2 lab4 (SW + PW) — replaces judge check R12-3 | 15 | saves a check, faster answer |
| 5 | Opus MoE | P2 stall split of the winning wsk kernel | 14 | r20 next step |
| 6 | orch | O3 decode nsys chain timeline (12 shapes) | 10–15 | fusion sizes |
| 7 | orch | O5b bf16 DRAM vs L2 bytes (pooler m=16/32/256) | 10 | settles the bf16 byte model |
| 8 | Opus attention | item 2b lab6 (sv1 split/merge A4 + UNR) — replaces R12-4 | 15 | A4 |
| 9 | Grok bf16 | dev/r12/run_lab4.py (B1/B4 router zero, 8 min) then dev/r12/lab6_cheap.py --time --reps 12 (B6 cheap half BN=128 S=2 at pooler m=128/256, 10 min); keep only ratio ≤ 0.97; +B8 10 min only if B6 keeps both | 18 | B6 decides the wgmma kernel |
| 10 | Grok decode port | (optional now: the judge lab already decided the routes — o11a frozen 1.833×) o14/h200_ab.py in-layer A/B only if time | 15 | |
| 14b | Grok decode port | o14/h200_san.sh real-sm_90a sanitizers on the ported routes of cand_o11a (`--shared` lane) — MOVE EARLY: o11a is a submit candidate | 36 | before the o11a submit |
| 11 | Opus MoE | P3 ncu bs256 cold kernel + P4 x/weight sector split bs128 | 12 | M3 / M4 |
| 12 | orch | O6 in-image BF16 GEMMs m=128/256 | 10 | X1 |
| 13 | Opus attention | item 4 nsys sv1 / sv16 / fd1 | 10 | node gaps |
| — | — | **≈ 3 h mark: decide with Yannic whether to extend** | | |
| 14 | Opus MoE | P5 real-HW sanitizers (wsk + r19_fc judge-only paths; replaces O2) | 30 | needed before an r20 submit |
| 15 | Opus attention | item 6 real-sm_90a sanitizers (r12 gates) | 20 | SL push/PIPE already sanitized natively on sm_120 |
| 16 | orch | O1 r11_b B33–64 sanitizer | 10 | |
| end | orch | fetch all → `down` → remind Yannic to STOP the VM | 5 | |
Rules: no `okc` from the VM; between slots the orchestrator fetches and the agent analyses while the next slot runs.

## SESSION #3 — DENSE ORDER (revised 21:49 UTC 10-27; VM stays OFF until the orchestrator reports READY)
Goal shift (Yannic): first UNDERSTAND what vjeux/okc-2026 (Apache-2.0) does differently by running it next to our rows; the rebase follows. Slot ids refer to the table below. Exclusive lane unless noted.

| tier | order | item | min | why |
|---|---|---|---|---|
| A | 0 | setup: `ssh_setup.sh --host <ip>`, `remote_dev.sh up okc-h200`, sync incl. h200/vjeux_cmp, dev/r13_tma_probe, problems/moe_w4a16/m10_probe | 10 | — |
| A | V | **vjeux vs ours, all five problems** — timing per scored shape + kernel trace per call (+ ncu top kernels): h200/vjeux_cmp/H200_COMMANDS.md (decode, MoE, attention, prefill, bf16) | ≤ 45 | Yannic: understand the difference before the rebase |
| A | Vm | Kimi's MoE requests (problems/moe_w4a16/VJEUX_H200_REQUESTS.md, if written in time): ncu/nsys of vjeux MoE vs r20_fc per bucket | ~10 | MoE rebase |
| A | 4 + 4c | bf16 E0 ncu + TMA-vs-LDG probe on our 12-bit bytes | 15 | bf16 hybrid round |
| A | 3 | attention W1 step 1 (Yannic's must) | 15 | attention |
| A | 5b | M10 scale-payload probe | 3 | M10 go / drop |
| A | S | `bash h200/remote_dev.sh run okc-h200 --cpu --timeout 2m -- bash dev/tools/setmaxnreg_check.sh` (judge-image ptxas keeps setmaxnreg with launch bounds?) | 1 | every TMA producer/consumer engine (DeepGEMM-style, vjeux) |
| A | 7 | serving steps 1 (cpu lane, start at order 0) / 2 / 4 | 15–20 | gate for serving stage 2 |
| B | 2b | decode scored A/B o12b vs o11a | 20–25 | only matters if we submit o12b before the rebase lands |
| B | 1, 2 | MoE r20_fc soak; decode o12b soak + sanitizers | 40–55 | submit gates for the pre-rebase candidates |
| B | 4b, 5, 6, 7b, Opus Q2 | bf16 E1 ncu, MoE lab L, prefill P4 ncu, Marlin-vs-ours battery, board-K2 L2 hit rate | ~50 | lower value now |
| end | — | fetch all → `down` → Yannic stops the VM | 5 | — |

Tier A ≈ 1 h 50 min of VM time (~$10 at $5.4/h); A + B ≈ 3 h 45 min (~$20).

## SESSION #3 (tonight 10-27, Yannic approved) — run order (exclusive lane unless noted; agents' own sections hold exact commands)
| slot | owner | item | min | gate for |
|---|---|---|---|---|
| 0 | orch | `ssh_setup.sh --host <ip>`, `remote_dev.sh up okc-h200` (caches warm from rental #2? new container → first builds ~3 min) | 10 | — |
| 1 | orch (MoE agent ended) | **MoE S soak**: `cd problems/moe_w4a16 && python3 r20/rev/soak_graph.py r20/cand_r20_fc.py` (4,000 queued replays per scored shape, sync every 20, bitwise; + SOAK_FLUSH=3 pass + nearby/skewed) — see problems/moe_w4a16/NOTES.md "Next H200 session" | 15–20 | **MoE r20_fc submit** |
| 2 | Grok decode | **o12b soak** + real-sm_90a memcheck/synccheck of the new routes (wsk T256, SL2 t32s, WV9 pf t256s), slim drivers, one route per process; NO racecheck (internal sanitizer error) — commands in problems/decode_layer/NOTES.md "H200 session #3" | 25–35 | **decode o12b submit** |
| 2b | orch | **decode scored A/B o12b vs o11a (row file)**, all 12 scored shapes at ctx 80000, ABAB prepares, judge-like CUPTI graph-replay timing: `bash h200/remote_dev.sh queue okc-h200 --timeout 40m --label dec-ab-scored -- python3 problems/decode_layer/o15/h200_ab_scored.py` (sync o15/h200_ab_scored.py first). Why: exact checks o11a 1.8329 / o12 1.8136 ran on different nodes; absolute o12 ≈ −1.3 % time (B32/T256 −5…−7 %, B1 +1.6…+3.9 %) while SGLang ran 2–7 % faster on o12's node. Replaces the T128/T256 ctx-8192 item 8. Adopt o12b only if GEOMEAN ≤ 0.99 | 20–25 | **decode o12b submit** |
| 3 | orch (attention agent ended) | **attention W1 step 1** (Yannic's must): PROF 15144 at full v16/v32 + nsys `--cuda-graph-trace=node` — commands READY in problems/attention_decode/NOTES.md "W1 H200 commands" (r13/w1/cand_w1_lab.py md5 1bb0497d: PROF 15144 vs control 15136 at fv16/fv32 + 2 nsys node traces; local smoke OK, PROF build bitwise = route, overhead ×0.99) | 15 | attention step 2 design |
| 4 | orch | **bf16 E0** ncu of lzk at pooler m=16/32 (command in dev/r12/NOTES.md E0) | 10 | bf16 small-m kernel choice |
| 4c | orch | **bf16 TMA-vs-LDG stream probe** (READY): sync `dev/r13_tma_probe dev/r12 reference.py`, then `bash h200/remote_dev.sh queue okc-h200 --timeout 20m --label bf16-tma -- python3 dev/r13_tma_probe/probe.py`. Reads: `[bf16tma]` per layer/m: a = our lzk, b = best LDG stream, c = best TMA feed, d = TMA + decode; keep = c/d ≈ 1 → decode rides free behind the TMA feed → a TMA-fed lzk2 is worth building. Sanity first: `[cal]` ≈ 4.4 TB/s and smem optin 227 KB | 4–6 | bf16 small-m TMA kernel (hybrid round) |
| 5 | orch | MoE lab L (fence half of the cost, upstream note only; rebuild per MoE NOTES) | 10 | — |
| 4b | orch | bf16 E1-v10 ncu: why the best compressed `o` tile loses (plain vs v10 at m=1/8: inst/dramB, inst/l2B, stalls) — `bash h200/remote_dev.sh run --timeout 20m -- bash dev/r12/ncu_e1_v10.sh` after syncing dev/r12 (dev/r12/NOTES.md H200 section) | 8 | bf16 small-m direction |
| 6 | orch | prefill P4: ncu of the 16K/3012 grouped BF16 GEMM (quack) in situ — tensor-core utilisation (in-situ 492 TF vs lab 755–781; outside analysis: prefill MoE GEMM at ~23% of tensor-core peak) | 10 | prefill MoE direction |
| 5b | orch | **M10 scale-payload probe** (READY): sync `problems/moe_w4a16/m10_probe`, then `bash h200/remote_dev.sh queue okc-h200 --timeout 25m --label m10-probe -- python3 problems/moe_w4a16/m10_probe/m10_probe.py` (details m10_probe/H200_COMMAND.md). Settles the DISPUTED lossless-scale idea: `[m10] VERDICT` ADOPT iff full(160 B + dummy unpack)/full(256 B) ≤ 0.97 at bs16 AND bs32 and wonly < 1.0. Note: 160 B and 192 B move the same DRAM sectors → 192→160 difference = unpack cost; 6-bit (192 B) is the format that wins if any — unless 160 B **wonly** < 192 B wonly (shared boundary piece reused from L2 → back-to-back packing works; else an interleaved codes+scales layout recovers 5-bit's full −4.17 %, see backlog M10) | ~3 | M10 go / drop |
| 7 | orch | **serving stage-1 VM steps** (serving/tools/tiny_muse/H200_COMMANDS.md, run as `queue` jobs): step 1 build + verify tiny_muse in the image (`--cpu` lane, can start at slot 1), step 2 stock SGLang serves it at TP1 with the judge flags, c=1 and c=4 (~4 min GPU), step 4 local_probe.py with the image's stack (~3 min). Pass = verify_tiny PASS, /health_generate 200, 220-token turns, graph capture + SWA lines in the log | 15–20 | **gate for serving stage 2** (Yannic: patch work starts only after these pass) |
| 7b | orch | optional: serving step 3, Marlin vs ours at T = 8/32/128/256 paired, **r20/cand_r20_fc.py only** (skip r19) | 15–40 | port value estimate |
| end | orch | fetch all → `down` → Yannic stops the VM | 5 | — |
Lessons applied: sanitizers exclusive + slim; profiler ranges only around the eager kernel_fn; never --shared for sanitizers.

## Next session (rental #3) — candidate items
- **MUST (Yannic 10-27): attention W1 step 1** — full verify v16/v32 on WV9 TU (config 15136): build VAR 15136 | 8 = 15144 (PROF clock64 per role: consumer wait / QK / softmax / PV, loader wait / issue, transposer wait / work, cycles per tile) + nsys `--cuda-graph-trace=node` of both shapes (merge_tu tail). Exact recipe: problems/attention_decode/NOTES.md → 'Cheap-model work items' → W1. The binder role decides step 2 (loader / transposer / consumer ping-pong).
- E0: ncu of our lsk/lzk kernels at m ≤ 32 (bf16 + decode projections): achieved % of peak vs the rival's 65–79% (dev/research/BF16_GAP_vs_public_2026-10-27.md).
- MoE r20_fb soak: ≥ 2,000 queued graph replays per scored shape, bitwise vs synced (guild t/42 gate) + real-HW sanitizers.
- Decode o12 lab A/B (MoE r20 + attention ports + o11b) and its real-HW memcheck (exclusive lane, slim drivers).

## 2. Agent agendas (iterate on the VM)
- Opus attention small-batch agent: "H200 dev session agenda" in problems/attention_decode/NOTES.md.
- Opus MoE warp-specialized agent: agenda in problems/moe_w4a16/NOTES.md (DESIGN_r20.md).
- Grok 4.7 bf16 agent: agenda in dev/r12/NOTES.md.
- Idea backlog items marked "H200": dev/research/ideas/BACKLOG_2026-10-27.md.

## 3. End
Freeze winners → one judge check each (exact file) → `remote_dev.sh fetch` → `remote_dev.sh down` → **remind Yannic to stop
the VM in the console**.
