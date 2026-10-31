# Batch 0766–0768: local receipt adjudication (Sol)

Evidence closure: **2026-10-31 14:18:43 UTC**, following live `date -u`. Test-subagent scope: this report and isolated CPU scratch only. No GPU, SSH, VM control, queue, okc, compiler, git, external-message operation, or subagent was used. No compute attempt was repeated. Shared implementation, reviews, KB and receipts were preserved.

**Results:** XP1 and XP2 are **INVALID warm attempts caused by a host-side timer-helper API error**, after their recorded numerical screens passed. XP3 is a **valid, manually adjudicated GRANTED availability observation for this allocation/driver**, including its 64 MiB byte round-trip. No latency, ALU9, PAIR or COMP performance conclusion follows. All `warm_timing` values are excluded from this report.

## Evidence paths and released scope

All paths below are relative to `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/`:

| Alias | Exact directory |
|---|---|
| E | `h200/results/explore_warm_probe_20261031/` |
| R1 | `h200/results/xp1_warm_v2_20261031_attempt1/` |
| R2 | `h200/results/xp2_warm_review114f0a2e_attempt1/` |
| R3 | `h200/results/xp3_probe_only_20261031_attempt1/xp3_probe_only_20261031T141439Z_8jrt_q94/` |
| X | `dev/research/h200_explore_2026-10-31/` |

Read all three scoped release reviews: `X/xp1_warm_v2_review_sol.md`, `X/xp2_review_sol.md`, `X/xp3_review_sol.md`; also consulted the original XP1 review and KB. The controlling scopes are XP1 warm only, XP3 probe only with manual error adjudication, and XP2 warm only with a diagnostic numerical screen (`E/release_authority.json:2–5,18`; review scope at XP1 `:3,38`, XP2 `:5–9,132–166`, XP3 `:5–10,94–99`). Their full timing/scientific holds remain in effect.

The batch contains three independent groups (`h200/batches/explore_warm_probe_20261031.spec:3–6`); its first comment mentions only two, but the effective arrays and release authority include XP2. Actual commands and terminal codes are retained in all three job logs. The scoped wrappers are `h200/batches/xp3_probe_only_reviewed_20261031.sh:50–71` and `h200/batches/xp2_warm_reviewed_20261031.sh:8–18`; XP1 uses its sealed launcher directly.

## Terminal statuses

These are **MEASURED local job receipts**, not new device observations:

| Job | Recorded start → end (UTC, 2026-10-31) | Exit/status | Adjudication |
|---|---|---|---|
| 0766 XP1 warm v2 | 14:14:21 → 14:14:36 | Queue/launcher **3**; build child **0**; warm child **1** | **INVALID infrastructure/source-helper error** after successful recorded SASS, emulation and numerical checks. |
| 0767 XP3 probe only | 14:14:39 → 14:14:42 | Queue **0**; raw probe **0** | **GRANTED**, confirmed from raw query, allocation properties and byte round-trip below. |
| 0768 XP2 warm only | 14:14:43 → 14:15:02 | Queue/wrapper **3**; warm returned nonzero, exact child code not separately retained | **INVALID infrastructure/source-helper error** after successful static/SASS and eager numerical screens; graph-output screen was not reached. |

Evidence: `E/joblog_0766-nw-t3-xp1-warm-v2.txt:1–4`; `R1/launcher_receipt.json:30–62`; `E/joblog_0767-nw-t3-xp3-probe-only.txt:1–5`; `R3/probe_exit.json:1`; `E/joblog_0768-nw-t3-xp2-warm-only.txt:1–17`; `R2/warm.log:1–20`. Do not turn the XP2 wrapper's exit 3 into a measured raw-child exit 3.

## XP1: useful numerical evidence, failed complete warm contract

**MEASURED:** `R1/sass_gate_warm.json:2–3` has `errors=[]`, `pass=true`; a stdlib JSON scan counted 90 SASS rows. `R1/warm.log:1–3` reports 90 arms, 132 SMs, 65,544 emulation words, all 32 single-step checks and torch/numpy agreement, followed by successful numerics. `R1/numerics_warm.json:2–3` records no errors and 540 arm/size graph checks. The scan independently counted **540 distinct `(arm,size)` tuples**, all `ok=true`, with 90 arms for each of six sizes: `unpool_slice_bf16`, `o_bf16`, `qkv_12bit`, `qkv_bf16`, `pooler_12bit`, `pooler_bf16`. Five additional successful pattern summaries each cover 90 arms: random, zeros, ones, alt80, max7f (`R1/numerics_warm.json:3785–3808`).

The pinned producer executes eager initialization followed by capture, replay, synchronization and checksum comparison for every size/arm (`X/xp1_alu_headroom/xp1_run.py:208–234`); the five ragged patterns are eager checks (`:235–257`). These receipts establish that those synthetic launches and graph checks worked on this H200. They are neither exhaustive race coverage nor model/serving correctness.

**Failure boundary:** the traceback starts only after those checks, in `do_timing → measure_overhead → time_graph → flush_l2`, ending at the invalid `torch.sum` call (`R1/warm.log:4–21`). It occurs before `do_timing` builds its timing-arm graphs (`X/xp1_alu_headroom/xp1_run.py:278–282`). `warm_timing.json`, `arm_info.json` and terminal `XP1 WARM OK` were not produced: their writes occur later at `:374–377`. The launcher therefore correctly reports INVALID, not a partially successful complete warm gate. Its strict success validator and post-success closure branch were not reached (`X/xp1_warm_v2/xp1_warm_launcher.py:275–281`).

`R1/launcher_receipt.json:59–62` records no containment events and no descendants at exit. This is the launcher's local process-tree receipt, not independent VM-state evidence.

## XP2: diagnostic eager screen passed; captured route remains untested

**MEASURED:** loaded build is MINB=2, 16 arms, 132 SMs; static errors and SASS fatal lists are empty, SASS pass is true, and the recorded loaded-path SO hash matches the build (`R2/static_gate_warm.json:260,484–488,536`; `R2/warm.log:1`). NB1 and NB2 pass the recorded static/SASS isolation predicates; NB4/8 do not pass the SASS isolation predicate. This is the reviewed counter/resource screen, not proof of instruction-body identity.

`R2/numerics_warm.json:2` records no errors. The JSON scan found **192 distinct `(arm,scenario,chain)` tuples**, all `ok=true`: 16 arms × six scenarios × two chains. The maximum error/screen ratio is **MEASURED 0.9989688280514769**, attained by all four NB1 arm variants on random/B, K=704 (`R2/numerics_warm.json:92–98,188–194,284–290,380–386`). This is a numerical error ratio, not a speed ratio.

These are eager state-carrying chain checks and arm-agreement checks (`X/xp2_softmax_pair/xp2_run.py:235–269,401–409`). The subsequent failure occurs at the beginning of `do_timing`, before its graph construction/output checks (`:303–316`; `R2/warm.log:3–20`). Thus no XP2 captured-route numerical pass, short/long graph-output pass, full warm pass or `arm_info.json` is established by this run. Missing files here are consistent with the known early exception, not permission to fill in the unexecuted gates.

**Known screen limitation remains:** the advertised universal error bound is unsound; its BF16 rounding terms and concrete counterexample are documented in `X/xp2_review_sol.md:37–46` and the source formula is `X/xp2_softmax_pair/xp2_ref.py:42–48`. This pass is only a pass of the fixed diagnostic cases. A failed future screen would not, by itself, prove a wrong kernel. This run did not fail that screen, and its threshold was not changed after seeing data.

## Shared XP1/XP2 cause: CPU-reproducible API dispatch error

**SOURCE:** `X/common/xp_common.py:96–98` and `X/xp2_softmax_pair/xp2_util.py:113–114` both call:

```python
self.torch.sum(self.flush, out=self.sink)
```

The reduction overload with no `dim` argument does not accept `out` in the installed PyTorch. Both raw tracebacks explicitly list the accepted no-dim overload without `out`, and the dimensioned overload with `out` (`R1/warm.log:19–21`; `R2/warm.log:18–20`). This is a Python helper/source compatibility bug in the cold-cache path, not a reported CUDA kernel mismatch, OOM, timeout or unsupported H200 instruction.

**MEASURED cheap CPU proof in this analysis:** existing `.venv-judge/bin/python -B -I`, with `CUDA_VISIBLE_DEVICES=''`, imported **torch 2.14.1+cu130**, matching both H200 build receipts. On four CPU float32 values, `torch.sum(x, out=out)` raised the same TypeError; the dimensioned CPU control `torch.sum(x, dim=(0,), keepdim=True, out=out)` returned `[10.0]`. `torch.cuda.is_initialized()` was false before and after. No GPU was used. This establishes the binding failure independently of H200 execution. A later revision can correct the dimensioned reduction, but this report makes no shared-source edit, changes no seal, and authorizes no repeat attempt. The separately reviewed real-add calibration flaw also remains unresolved.

## XP3: raw positive path manually adjudicated

**MEASURED: valid GRANTED availability/eligibility observation for this allocation on NVIDIA H200, driver 580.173.02.** This conclusion uses the recovered raw JSON, not merely rc 0 or a printed verdict:

| Required condition | Raw receipt | Exact evidence |
|---|---|---|
| Query success and both capability attributes | `query_rc=0`, VMM=1, generic compression=1 | `R3/probe.json:24–32` |
| Ordinary allocation/maps/access/property query succeeded | rc=0, stage=0, granted type=0 | `R3/probe.json:12–20` |
| Requested compressible allocation succeeded and property was read back | rc=0, stage=0, requested=1, granted type=1 | `R3/probe.json:2–10` |
| Requested/rounded allocation size | Both rounded sizes 67,108,864 bytes; all reported minimum/recommended granularities 2,097,152 bytes | `R3/probe.json:9,19,26–29` |
| Byte round-trip and final verdict | `roundtrip_ok=true`, `verdict=GRANTED`, empty reason | `R3/probe.json:33–35` |
| Probe-only completion | raw exit=0, scope `PROBE_ONLY_MANUAL_ADJUDICATION` | `R3/probe_exit.json:1`; `R3/probe.log:1` |

**SOURCE interpretation:** native stage 0 means granularity/create/reserve/map/access/GetProps all succeeded (`X/xp3_compression/xp3_vmm.cu:86–120`). Requested size is 64 MiB; Python copies a random byte pattern into the compressible mapping, copies it back and checks equality before setting GRANTED (`X/xp3_compression/xp3_run.py:123–132`). This satisfies the independent review's positive-path criteria (`X/xp3_review_sol.md:94–99`). No negative capability values, allocation errors or arbitrary STOP classification need to be interpreted on this observed branch.

This proves neither physical compression engagement nor compression ratio, memory-bandwidth improvement, ALU/reader performance, real-weight behavior, legality/serving portability or full XP3 qualification. The XP1 reader SO was deliberately absent and never opened in probe mode (`X/xp3_compression/xp3_run.py:310–316`; released wrapper `:63–65`). Explicit native free return codes are discarded (`X/xp3_compression/xp3_run.py:133–135`), so successful explicit reclamation is not established. Full numerical/timing/profile holds in the review remain open.

## Source, build and hardware identity

**MEASURED local verification:** rehashed every manifest entry, compared the fetched `MD5SUMS.pinned` bytes with source, checked both XP1/XP2 SO files against their build receipts, and checked all eleven recovered XP3 files against `E/transport_recovery.json:9–20`. All matched. Reproducible inventory/coverage results are saved in `/tmp/batch0766_0768_results_sol.g4n21xci/local_verification.json`.

| Package | Reviewed manifest MD5 | Entries matched locally | Compiled SO MD5 matched locally |
|---|---|---|---|
| XP1 warm v2 | `712d30f883bcb43049c86bb9ddd6db55` | 16/16 | `d89a99eeca0d263e810d54582767501f` |
| XP2 | `110536fd76d8436d509c7445d4f0d83a` | 11/11 | `c6b35a0c686df46464db1d0ab67c5a0f` |
| XP3 | `640eda2ee675151778fd60ceb99c7faa` | 18/18 | `58b79fd738fd3e4a9bbcc64f082c8502` |

XP1 kernel source MD5 is `2c8c26adde20b3c68225745ef7fa03ff`; XP2 kernel source MD5 is `93cf60b50774d9d3a6353ef075053b67` (`R1/build_pins.json:19–20`; `R2/build_pins_minb2.json:22–23`). XP3 helper source is pinned as `a5168322489754108762f2e840bd32a4`; helper SO hash is in `R3/helper_md5.txt:1`. XP1 launcher hash is `b99d7eb73536804e2844ad6baf9c07ca` (`R1/launcher_receipt.json:60–61`). XP3 has before/after remote source-pin receipts (`R3/pins.before.txt:1`, `R3/pins.after.txt:1`). XP1/XP2 failed before their post-success remote closure checks; present local closure is not a substitute for claiming those remote branches ran. None of these file hashes independently hashes a library's mapped memory at load time.

Reviewed report file MD5s, also rechecked locally: XP1 warm review `db35b4b69c5f0af12ccc46c3fe58d288`; XP2 review `90c644db3f57d253a6b99386dc7272ba`; XP3 review `70e6f106d3fcb8601619e7bba5b2f650`. Batch spec MD5 `c09517a326fddad899cba9ac64c69549`; XP3 released wrapper `0574db2ebfa2657786310acc834f5c5a`; XP2 released wrapper `0b5abb3d82f304f6026839a5f1f8a25b`. These are identity receipts, not new approvals.

Build receipts record CUDA compiler **13.0.88**, explicit **compute_90a/sm_90a** shared-library commands, Python **3.12.3**, torch **2.14.1+cu130**, torch CUDA **13.0**, and H200 driver **580.173.02** (`R1/build_pins.json:3–29`; `R2/build_pins_minb2.json:3–32`). XP3's helper-only build advances past the checked compiler step into probe, and its empty `build_vmm.log` is a successful silent build log, not missing evidence (`h200/batches/xp3_probe_only_reviewed_20261031.sh:51–68`; `R3/nvcc_version.log:4`; `R3/probe_exit.json:1`).

Device UUID **GPU-417689ee-46b6-51d4-c501-50c17841a7c8** matches authority, physical preflight, XP1 hardware receipt and XP3 device receipt (`E/release_authority.json:13`; `E/clock_preflight.log:4–5`; `R1/hw_receipt_csv.log:2`; `R3/device_driver.csv:2`). The local release preflight records the **1830 MHz SM / 3201 MHz memory** readback and idle CLOCK_GATE PASS (`E/clock_preflight.log:10–14`; `E/clock_gate.txt:1`). It also records that the direct memory-lock option was unsupported (`E/clock_preflight.log:8`); do not describe that command as a successful memory-lock operation. These diagnostic receipts supply no clean timed-window P4 coverage, and no performance claim requires or receives such qualification here.

## Fetch recovery and operational boundary

The watcher retained all three job logs but recorded **rsync rc=23 on all three fetch attempts** (`E/watch.log:5–7`). `E/LOGS_MISSING:1–2` correctly preserves that original incomplete transport state; it must not be erased or treated as a passing fetch.

**Root's separately recorded recovery supersedes the XP3 absence:** `E/transport_recovery.json:2–8,22` attributes it to the XP3 tempfile child being container-root-owned mode 0700, records ownership repair limited to that exact result tree, independent XP1/XP2/XP3 rsync rc=0 and `compute_rerun=false`. This subagent did not perform or independently inspect the remote ownership change. It did independently verify that every listed recovered file now exists locally and matches the recorded MD5, including probe JSON, exits, before/after pins, compiler/device receipts and helper SO. **No required XP3 probe receipt remains absent locally.** This transport recovery does not convert the failed XP1/XP2 warm jobs into passes.

The local `h200/results/vmctl.log` entry at **14:17:05 UTC** records HOLD_START re-armed and **VM stop requested**. Root additionally reported HOLD armed at 14:17:10 UTC and the VM still RUNNING at that read. This report makes no current or confirmed STOPPED-state claim. Root owns operational VM confirmation; local receipt analysis is complete without further waiting or remote actions.

## What remains

- XP1: complete warm-success/metadata contract failed at the timer helper; existing 540 graph and five-pattern checks remain valid bounded observations. No ALU9 outcome is established.
- XP2: only static/SASS and eager diagnostic cases passed; captured-route output checks and complete warm gate remain unexecuted, and the mathematical screen limitation remains. No PAIR outcome is established.
- XP3: this driver granted the requested compression property and the 64 MiB byte round-trip passed. Engagement, performance, reader execution and explicit-cleanup success remain untested/unproved by the released probe. No COMP outcome is established.
- Prior full-science review blockers remain open. Any later source repair, reseal, review or device attempt is separate root-owned work; no retry is implied here. This report is the only shared-tree write by this subagent.
