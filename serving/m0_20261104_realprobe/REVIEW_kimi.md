# Independent pre-run review — M0d single-H200 real-weight probe

Review written 2026-11-04T10:33:02Z after `date -u`.

**Verdict: BLOCKED for this exact batch. Do not spend the approved H200 session on it yet.**

This is not a defect finding against frozen M0d (`patch.diff` md5 `d3dc7926…`, module `36e9d2b9…`). The blocker is the probe's decision layer: I reproduced **six** cases in which `rp_summary.py` returns **0 / `REALPROBE NO BLOCKER; COMPLETE`** with essential evidence failed or absent. Q3 also does not reproduce serving's router input/GEMM, so its “real-weight gap” is only a conditional proxy measurement, not a judge-route measurement.

Required before a re-sealed batch runs:

1. Fail nonzero (at least INCOMPLETE, and B1 for crash/hang) when `stockwarm` crashes, is capped, or is absent.
2. Require the advertised measurement inventory, not just `FAST` counters: Q1 replay/forward rows, Q3's 46 cases per rank and 44 eight-rank sums per fully measured layer, Q5's four forwards per rank, and Q4's 322 cases plus 28 soak records (or a smaller explicit pre-registered inventory).
3. Scan complete logs for the B1 illegal/CUDA patterns, not only the last 400,000 characters.
4. Either make Q3 use serving's actual BF16 router input and width-dependent router path, or explicitly bar Q3 from supporting a first-check go/no-go decision. Preserve the already-correct rule that M0d and every stock arm receive identical `(x, ids, tw)`.
5. Re-seal the changed probe and pre-registration as a new version; do not edit a running seal in place. The frozen serving patch/module need not change.

## Evidence conventions and scope

- **MEASURED (source/CPU):** independently inspected source or a command run in this review.
- **MEASURED (retained):** independently extracted from existing JSON/log receipts; the H200 work itself was not rerun.
- **CLAIMED:** an inference, operator assertion, or concrete failure scenario not established by a measurement.

No VM, box, GPU execution, `okc`, install, network fetch, child agent, or git mutation was used. The local judge image ran CPU-only with `--pull=never`, no network, and CUDA hidden. All adversarial fixtures and their outputs are under `/tmp`; the only repository file written by this review is this one.

Identity and unchanged-suite checks, all **MEASURED (CPU)**:

```text
md5sum -c --quiet serving/m0_20261104_realprobe/PINS.md5
  PINS_OK
(cd serving/m0_20261104_realprobe && md5sum -c --quiet MD5SUMS)
  BATCH_MD5SUMS_OK
python3 -B -I serving/m0_20261104_realprobe/tests/fixtures_cpu.py
  71/71 OK in 36 s       # /tmp/realprobe_kimi_fixtures_cpu.log; no --live network test
bash serving/m0_20261104_realprobe/tests/judge_image_cpu.sh
  27/27 OK               # /tmp/realprobe_kimi_judge_image_cpu.log; CPU only
python3 -B -I /tmp/realprobe_kimi_must_fail.py
  11/17 behaved as required; 6 fail-open
                           # /tmp/realprobe_kimi_must_fail.{py,log}
```

The judge-image fixture confirms the real class/hook plumbing, explicit Marlin judge flags, all rank-slice shapes/dtypes, fallback and give-up behavior, the exact M0d define family (including `OKC_MRND=2`, `OKC_DET=1`, and Arm A on/off), real norm guards, and Q1's forced-full-sweep mechanics—with a stub kernel, not with sm_90a execution.

## Findings, ranked by severity

### R1 — HIGH / BLOCKER: the final verdict is not fail-closed; a failed or empty evidence set can return “COMPLETE”

**MEASURED (source + reproduced fixtures).** `stockwarm` is in `STAGES` but not in `GPU_STAGES` (`box/rp_summary.py:20-21`), and the crash/hang/incomplete loop covers only `GPU_STAGES + ("q2",)` (`:82-94`). Consequently a stock warm-up crash or missing stage changes the stage table but neither a blocker nor an incomplete count. This is a real producer-path failure: `stage_stockwarm` can raise and return 4 (`box/realprobe.py:605-634`), or its `docker exec` can fail (`box/run_realprobe.sh:151-154`).

The Q3 gate counts each `FAST` rank without checking its case list (`box/rp_summary.py:145-168`). It also iterates `layer_sums` without requiring any (`:164-166,274-277`). The producer advertises 44 family/width cases plus two isolation cases per rank (`box/realprobe.py:55-60,934-955`) and 44 sums per fully measured layer (`:889-896`), but the summary has no corresponding inventory assertion. Q1 similarly has no summary requirement for the replay or three forward records on a `FAST` item (`rp_summary.py:113-143`). Finally, B1 log scanning retains only the last 400,000 characters of each log (`:62-65`), despite PREREG B1 saying “any stage log contains” a listed error (`PREREG.md:52-56`).

Reproduced with:

```bash
python3 -B -I /tmp/realprobe_kimi_must_fail.py | tee /tmp/realprobe_kimi_must_fail.log
```

All of these returned **rc 0 with no blocker and no incomplete entry**:

| adversarial fixture | consequence |
|---|---|
| `stockwarm` exit 4 with CUDA OOM | K5's stock-JIT test failed, yet “COMPLETE” |
| `stockwarm` stage removed | no stock first-call evidence, yet “COMPLETE” |
| one `FAST` Q3 rank with `cases=[]` | missing rank measurements are not counted |
| all Q3 `layer_sums=[]` | no eight-rank gap evidence, yet “COMPLETE” (the shipped positive control also has no sums) |
| one `FAST` Q1 item with no replay and no forwards | missing Q1 evidence is not counted |
| illegal-access text before the final 400,000 log characters | B1 is missed |

The positive controls worked: Q1/Q3/Q4/Q5 CUDA OOM records returned 1; Q1 and Q3 stock fallback returned 1; a computing-stage cap returned 1; a data-wait cap returned 3; a partial Q4 sweep returned 3; and a byte-cap abort returned 4. An all-stock Q5 returned 0 with report-only flags, as PREREG explicitly specifies—not as a hidden code path.

**Failure scenario (MEASURED for the verdict; CLAIMED for the decision consequence):** stock Marlin JIT OOMs or never runs, Q5's custom build passes, and the remaining stages complete. The report's first line says no blocker/complete, so the team spends its first `okc serve check` believing K5 was probed when the stock startup risk remains entirely unmeasured. Likewise, a damaged/partial Q3 record can produce an empty real-weight comparison while appearing complete. The empty `FAST` records are adversarial damaged-record fixtures, not a claim that today's `q3_rank` normally returns partial items; they demonstrate that the final gate does not fail closed when its input evidence is incomplete.

### R2 — HIGH: Q3 does not reproduce serving's router input or width-dependent router computation

**MEASURED (source).** Q3 computes two different pre-FFN norms:

- `h = pre_ff(s.to(bfloat16))` for the expert input (`box/realprobe.py:770`);
- a fresh FP32 `F.rms_norm(s, …)` from the **unrounded proxy** for the router (`:771`), followed by an FP32 `F.linear` at every width (`:772`).

Serving instead routes from the BF16 pre-FFN output: at `T <= 8`, `router_input = hidden_states.float()` where `hidden_states` is that BF16 tensor (`models/muse_spark.py:815-824`), then the FP32 router (`:291-292`). At `T > 8` on SM90, serving selects `forward_split2` (`:250-253,815-820`), which rounds the input to BF16 and computes separate BF16 hi and lo GEMMs (`:284-289`); the threshold is 8 (`kernels/ops/muse_spark_v12/router_gemm.py:19`). Q3 never exercises either exact input path or the hi+lo router path.

There are two further approximations: Q3 uses `F.linear` for the pre-expert projection (`box/realprobe.py:777`), whereas serving calls `bf16_gemm_dispatch` (`models/muse_spark.py:839-856`); and Q3 uses `torch.topk` (`box/realprobe.py:774`), whereas serving calls its fused routing op (`models/muse_spark.py:871-873`). PREREG discloses the native-routing mirror and proxy directions (`PREREG.md:92-106`), but not the BF16-router-input and split-router mismatches.

What is correct: inputs are constructed once per `(layer, family, T)` (`box/realprobe.py:854`), every rank receives that same tuple, and M0d, stock A1/A2, and stock B receive the same `(x, ids, tw)` objects (`:934-936`). Thus the comparison is internally paired. Route density is **not forced** to EP8's expected one local route/token/rank; it is only reported as a mean (`rp_summary.py:269`), with raw `local_routes` and `tokens_routed` per case (`realprobe.py:938-942`). There is no expert histogram/hotspot validation and no threshold for whether the measured density is representative.

**Failure scenario (CLAIMED):** the fresh FP32 norm or full FP32 GEMM changes a router logit near the top-8 boundary; serving's BF16-input/split-GEMM path selects another expert. The proxy then measures a different route set and local load imbalance from the judge. A clean gap on that route set cannot establish agreement on the judge's routes.

**Interpretation:** Q3 is useful for finding large M0d-versus-Marlin discrepancies on real weights under two disclosed proxy streams, with stock A/A as context. It is not a calibrated real-activation, real-route, full-layer, or token-flip measurement. The “full layer” sum is eight FP32 rank partial sums followed by one BF16 rounding (`realprobe.py:889-895`), not NCCL execution; it also precedes the model's post-expert projection (`models/muse_spark.py:750-774`). No judge-agreement probability follows from it.

### R3 — MEDIUM: K3 and all-layer admission remain open; forced full sweeps can produce both false reassurance and false blockers

**MEASURED (source).** Q1 covers only layers 59, 2, and 31 at all eight offsets (`box/realprobe.py:61,697-750`). It clears `_FULL_TEST_PASSED` for every item (`:668`), forcing the 15 full sizes plus pooled/isolation/empty gates, while later serving layers run only T16/T128 (`muse_spark_fast_moe.py:3602-3605,4089-4118,4149-4153`). Q2 usefully checks the weight-independent guards and real norm/global-scale values for every layer/rank (`realprobe.py:963-1081`), but its big tensors are shape-only dummies and its scale-byte coverage outside Q1 is sampled (`:984-988,1038-1069`). The deterministic plan selects only two four-expert blocks per other layer/rank and excludes layer 1 from full treatment (`local/make_plan.py:73-84`).

The resulting pass/fail relationship is precise:

- A full-sweep **failure** on sampled L2/L31/L59 can be stricter than serving, which would run only the short sweep on those non-first layers. The batch can therefore raise B3 where the judge would accept that layer. This conservative false blocker is pre-registered (`PREREG.md:110-113`).
- A full-sweep **pass** includes the short gates, so it supports admission of that sampled item in the same environment. It does **not** cover layer 1, unsampled big-weight behavior, an earlier `_GIVE_UP` latch, or the full server. **Failure scenario (CLAIMED):** an unsampled LUT byte on layer 1 selects a different build that fails there; the build failure latches stock for later layers in that rank even though the sampled items passed.
- Layers 0 and 61 are checked only as BF16/excluded in headers (`realprobe.py:990-994`), not executed in a full model. Q5 non-fast synthetic ranks without a build failure are report-only (`rp_summary.py:107-109`), and my all-stock Q5 fixture still returned 0, exactly as PREREG allows.

Thus K3 is shrunk, not closed. A clean batch cannot prove “60 fast layers on every rank,” rule out mixed rank/layer fallback, or replace positive fast-kernel evidence in the first check's logs/profile.

### R4 — MEDIUM: Q5 tests the image-default root build, not every judge environment; memory and timing claims remain bounded by unknowns

**MEASURED (source/CPU):** the launcher uses no `--user` and does not supply `HOME`, `TORCH_EXTENSIONS_DIR`, `TRITON_CACHE_DIR`, or `MAX_JOBS` (`box/run_realprobe.sh:138-145`). Local image inspection found no `Config.User`, WorkingDir `/sgl-workspace/sglang-muse-spark`, and none of those environment overrides. The default extension root is `/root/.cache/torch_extensions` (judge fixture J23). Q5 is therefore a valid test of the **image-default root** cold-build race and default compiler parallelism.

**Not established:** a judge-imposed non-root user, read-only mount, CPU quota, or a different filesystem/home; PREREG itself lists these unknowns (`PREREG.md:123-128`). PYTHONPATH is used instead of the judge's documented editable install. Eight ranks share one GPU, unlike one rank per H200 in TP8/EP8. Root can hide an unwritable-home failure that a non-root judge would hit. Q5 cannot close the 35-minute full-startup question because it does not include real checkpoint loading, stock startup for the whole model, NCCL, or graph capture.

Memory is not safely established for an 80 GB device. The full 256-expert native tensors are 6.75 GiB per rank, and full plus retained 32-expert slices total **60.75 GiB across eight ranks** before the additional real-layer copy, packed bank, CUDA contexts, compiler children, and self-test allocations (shape arithmetic from `m0_box.py:439-451`; Q5 calls it independently in eight processes at `realprobe.py:445-473,562-565`). The README's approximately 60 GB peak is explicitly unmeasured (`README.md:133-134`). The retained one-process 60-layer qualification reached 73.574 GiB max reserved in a different scenario (`h200/results/m0qual_20261104T001640Z/06_startup/run/stage_startup.json:721-724`), not an eight-rank Q5 measurement. An ordinary H200's larger memory may be fine; an 80 GB budget has no demonstrated headroom.

The retained timing claims do reconcile: eight direct default-build racers took 125.94 s, M0d's board prepare took 4.87 s, and cold stock T1 took 214.88 s (`01_build/run/stage_build.json` under the same qualification results directory). They do not measure Q5's new eight full weight generators plus eight real hooks under default `MAX_JOBS`.

### R5 — MEDIUM-LOW: download transport checks are strong, but returned range bytes are not independently content-hashed

**MEASURED (source + CPU fixtures):** every resolve must match the pinned official LFS oid, full size, and Xet hash, with a full commit and an allowed HTTPS host (`box/hfrange.py:149-167,186-247`). Every ranged GET must be 206 with a pinned ETag and exact `Content-Range`; `Content-Length`, when present, must also match (`:249-301`). The unchanged fake-server suite passed all oid/size/Xet/ETag/range/host failure cases, reset resume, retry, deadline, and cap tests (`/tmp/realprobe_kimi_fixtures_cpu.log:1-38`).

However, no SHA-256/Xet digest is computed over returned range bytes. `Scratch.load` checks file size and interprets raw bytes (`box/realprobe.py:210-220`); it does not authenticate their contents. The mirror listing's matching whole-file oids (`manifest/compare.json`) and trusted HF/CDN response headers are therefore the authentication premise. **Failure scenario (CLAIMED):** a malicious mirror and CDN able to forge both headers and content feed different bytes with correct metadata. This is a residual trust assumption, not a reason to distrust ordinary Hugging Face transport.

The official gated listing was not independently re-fetched because this review used no token. Its retained log reports 128 files, commit `4239e4db…`, and matching mirror oids (`manifest/pin_manifest.log`). I verified internal plan consistency, not the official remote listing.

### R6 — LOW: byte/disk caps are concrete; the end-to-end GPU-minute and VM-stop limits still depend on the operator

**MEASURED (source/CPU):** the plan has 2,236 items totaling **33,450,511,360 B**, with a 35,000,000,000 B transfer budget. Reservations and received bytes include retries; the plan leaves about 1.55 GB for retransmission. `/var/tmp` must have at least 45 GiB free and the repo/`/tmp` at least 5 GiB (`box/run_realprobe.sh:55-60`). Real weights go only to the fresh scratch and are deleted by default (`:79,103-118`). Stage caps have inner and outer timeouts and are clipped to the 38-minute point (`:31-32,149-160`; `box/rp_lib.sh:18-47`). The unchanged cap fixtures passed (`/tmp/realprobe_kimi_fixtures_cpu.log:68-71`).

The 38-minute point is implemented by clipping stages, not by an independent whole-batch watchdog. Outer-cap margins, fetcher termination, cleanup, result collection, and VM shutdown can extend wall time beyond it. The expected approximately 20 and worst approximately 42 GPU-minutes are therefore **CLAIMED**, not a hard guarantee. Price gating, one start attempt, result fetch-back, and stopping the VM are outside this script and remain operator requirements.

Slow downloads degrade to NO DATA/NO TIME/INCOMPLETE rather than silently passing the affected real-weight stages. Q4 can still run synthetically, which is useful but does not rescue unanswered Q1/Q2/Q3 questions.

## What each K1–K5 outcome would mean

| prior finding | does this batch close it? | defensible conclusion after a genuinely complete clean run |
|---|---|---|
| **K1 — real-weight agreement uncalibrated** | **Shrinks only.** Q3 is report-only and has no threshold. | M0d's output gap versus stock and stock A/A is measured on three real-weight layers/all EP offsets under two proxy streams. Large implementation defects may be exposed. No real-activation route distribution, judge agreement bar, token-flip probability, c=16 pass probability, or full-model exact-token conclusion follows. |
| **K2 — exact M0d never ran as the real TP8/EP8 server** | **Shrinks the real-weight/admission portion only.** | Real checkpoint slices pass the real hook on sampled layers/ranks and small-tensor guards on all 60 NVFP4 layers. Still no TP8/EP8 collectives, DFlash, layers 0/61 interaction, mixed scheduler/CUDA graphs, real memory fraction, 220-token serving, TTFT, or throughput. |
| **K3 — green check can be stock/mixed fallback** | **Partially shrinks.** | Sampled real fallbacks and certain all-layer guard failures become blockers. Layer 1, unsampled scale outliers, earlier give-up latches, and mixed-rank behavior remain unqualified. Require positive fast-kernel coverage on the first check; speed alone is insufficient. |
| **K4 — 14 graph widths lacked numerics** | **Mostly closes the direct shape-coverage gap, not the judge gap.** | Q4 executes all 14 missing widths on synthetic weights with qualification numerics and 300 queued replays in default/swapped configurations; Q3 also covers all 22 widths on real weights/proxies. This is not real scheduler/graph coverage or real activations, and 300 is not the standing 2,000-replay pre-submit soak. |
| **K5 — default build location/deadline** | **Shrinks only; R1 currently invalidates the stock-warm conclusion.** | Q5 tests the image-default root build race, paths, and timing. It does not prove a non-root judge, mounts/CPU quota, whole-model startup within 35 minutes, or stock warm-up if its failure is omitted from the verdict. |

**First-check implication:** after the blocker is fixed, a complete clean batch would justify spending the first **diagnostic, unscored** `okc serve check`; it would not establish that the check will pass, that every layer/rank ran M0d, or that a scored submit is justified. The check must still prove fast-path coverage and agreement on its own sample. Q3 has no post-hoc pass threshold by design, and B1–B6 otherwise have pre-registered meanings; the open issue found here is missing evidence being called complete, not a hidden numeric threshold.

## Integrity positives

**MEASURED (source/CPU):**

- The box fetcher sends no Authorization header and reads no token. A regex scan for `hf_[A-Za-z0-9]{20,}` in this batch found no match (not a proof against every possible secret format). The launcher does not pass host secret environment variables; logs record selected non-secret environment values only.
- Downloaded tensors are raw `uint8` files viewed as the pinned dtype (`box/realprobe.py:210-220`), never pickle, Python, CUDA, or executable content. Q4 witness files contain synthetic tensors only. Results contain statistics/logs, not real weight tensors; `*.bin` and `*.pt` are also gitignored.
- The frozen patch/module are pinned before any stage; the launcher copies the four exact overlay files and rechecks their hashes (`box/run_realprobe.sh:36-41,81-90`).
- Real native parameter slices and norm gains use all eight 32-expert offsets. Q1 uses the actual `MuseSpark1xFp4Experts` and actual quant hook (`box/realprobe.py:266-282,416-441,652-694`), not a reimplementation of `prepare_layer`.
- The selected defines come from the frozen `_kernel_defines`, not a look-alike build: `MAIN_DEFINES = -DOKC_NW=16 -DOKC_FAST1=0 -DOKC_EPI4=0 -DOKC_WGS=1`; eligible real scales add `-DOKC_PRMTSC=1 -DOKC_SC6W=1`; both builds add `-DOKC_MRND=2 -DOKC_DET=1`; the default small-T build also adds `-DOKC_WGSDAI=0`, while the main build leaves Arm A enabled (`muse_spark_fast_moe.py:3649-3661`). Q4 independently compares the selected tuples with the qualification's expected definitions (`m0_box.py:421-426,795-818`).

## What I could not verify

No sm_90a M0d/Marlin kernel ran in this review. I could not verify the real cold default build, stock JIT, eight-rank GPU peak, real-weight self-test margins, real route densities, H200 download throughput/reset rate or CDN edge headers, actual VM wall time/cost, or cleanup on the VM. The official gated listing and mirror byte equivalence were not independently authenticated without token use. The judge's actual user, mounts, CPU quota, remote image digest, log/profile exposure, scheduler routes, real activations, mixed fallback behavior, TP8/EP8 collectives, DFlash acceptance, exact-token agreement, TTFT, and throughput remain unknown. The live header test was not rerun; only its retained fixture was inspected, while all 71 non-live host fixtures and all 27 judge-image CPU fixtures were independently rerun.
