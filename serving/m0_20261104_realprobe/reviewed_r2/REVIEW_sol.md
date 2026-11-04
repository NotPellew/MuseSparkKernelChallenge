# Independent Sol review — single-H200 realprobe admission

**Verdict: BLOCKED.** Reviewed 2026-11-04 10:17 UTC (`date -u` immediately before writing). This verdict concerns the batch and its decision machinery, not a newly demonstrated defect in frozen M0d. The summary can declare COMPLETE with missing measurements or contradictory failure evidence; it also omits a pre-registered illegal-access blocker. The advertised hard end does not bound the whole launcher.

Scope: CPU/source review only; no VM, box, OKC, Git operations, installs, child agents, token reads, external network requests, compilation, or GPU execution. The only repository write is this file. Failure fixtures and their outputs are under `/tmp`. The local image was used once with `--pull=never --network none`, CUDA hidden, 4 GiB memory and two CPU limits; MemAvailable was 18,425,884 kB beforehand. MEASURED below means reproduced CPU behavior, source facts, or checks of retained metadata; CLAIMED means an inferred native failure scenario, estimate, or unverified environment premise.

Paths below are repository-relative unless abbreviated: `RP = serving/m0_20261104_realprobe`, `B = serving/m0_20261103/box/m0_box.py`, `M = serving/m0_20261103/out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py`.

## Findings, ordered by severity

### RP-S1 — HIGH / BLOCKER: COMPLETE is not tied to the required inventory or independently checked metrics

**MEASURED:** `RP/box/rp_summary.py:71` accepts any nonempty stage verdict except CRASH with process exit 0, including FAIL. Subsequent checks do not establish the complete questions:

- Q1 (`:114-141`) counts items, not the exact 3 layers × 8 offsets; missing replay/forward lists become empty loops. It ignores a replay gate's failing numeric value, `pass=False`, and `all_pass=False`; only nonfinite counts are checked. A failed replay is reduced to a report flag if its printed summary differs (`:135-136`). Actual defines and module bounds are not checked.
- Q3 (`:145-168`) counts 24 FAST items, without requiring the 46 cases in each item or the 44 full-layer sums for each of 3 layers. Twenty-four FAST records with zero cases and zero sums pass.
- Q2 (`:170-183`) trusts `measured_layers` and the producer's `guard_failures`, `header_failures`, and `lut_layers`. It does not reconstruct them from the 60 per-layer / 480 per-rank observations. A raw guard refusal or bad scale-byte observation omitted from those lists passes. Even zero layer records with `measured_layers=60` passes.
- Q4 (`:185-204`) trusts `numerics_why`, each soak's `pass`, and `soak_complete`. It does not derive the 322-case inventory, the 28 width/configuration soak records, replay counts, bit-difference counters, oracle identity, or bounds. FAIL verdicts, an out-of-bound metric, and nonzero queued mismatch counters pass if the corresponding producer explanation/boolean contradicts them. Empty cases and empty soak with `soak_complete=True` pass.
- Q5 (`:98-111`) checks record count, not unique ranks 0..7 or required forwards, and trusts the derived build-failure list rather than checking `_GIVE_UP` in each rank. Eight copies of rank 0 with no forwards pass.
- Fetch (`:205-213`, `:391-396`) permits an entirely missing fetch receipt. It also does not check a COMPLETE receipt's item/byte inventory against the pinned plan.

**Reproduced command:** `python3 -B -I /tmp/realprobe_sol_adversarial.py` (saved output `/tmp/realprobe_sol_adversarial.log`). Fourteen constructed must-reject trees returned **exit 0, REALPROBE NO BLOCKER; COMPLETE**; three controls rejected a computing timeout (exit 1), a waiting timeout (exit 3), and a skipped Q4 stage (exit 3). Original result trees: `/tmp/realprobe_sol_adversarial__o5bitn2/`, including each generated SUMMARY.json and REPORT.md.

The author's own positive control is already materially partial: `RP/tests/fixtures_cpu.py:419` (the `clean_tree` Q3 records) has only R1/R8/R256, no E family or layer sums; its Q4 fixture has one numerical case and one soak record. Its successful C0 test therefore verifies this permissive behavior, not full admission coverage.

**Concrete failure scenario:** an omitted/duplicated width or rank, or a stale producer aggregate hiding a raw failure, is published as COMPLETE. An actual finite Q1 replay regression after admission is also ignored. The malformed-record fixtures prove validator acceptance; they do not prove the unmodified normal producers spontaneously emit every malformed tree. Ordinary stage kills are correctly rejected when their exit receipts survive.

**Fix direction:** derive independent exact key inventories, reject duplicates/unexpected keys, require all mandatory evidence fields and finite values, and rederive verdicts from observations with sealed constants. Recompute stock bounds from A/A, oracle identity and bit counters; distinguish missing evidence from measured failure. Never promote a producer FAIL to COMPLETE. Re-run these fixtures against a genuinely complete positive control. No patch/module change is required.

### RP-S2 — HIGH / BLOCKER: an illegal access in stockwarm is ignored despite B1

**MEASURED:** `RP/PREREG.md:54` makes the listed error text in **any stage log** a B1 blocker. `stockwarm` is in `STAGES` (`RP/box/rp_summary.py:20`) and `stage_state` detects its error text, but the enforcement loop excludes it (`:21`, `:82-94`). Its crash and illegal-access state are neither a blocker nor incomplete. The launcher explicitly discards its completion status with `wait ... || true` (`RP/box/run_realprobe.sh:161`).

**Reproduction:** fixture `stockwarm_illegal_access` in `/tmp/realprobe_sol_adversarial.py` sets the warm-up exit to 4 and its log to `RuntimeError: CUDA error: an illegal memory access was encountered`. Summary returns **exit 0 / COMPLETE**. Other stages can still succeed because warm-up has its own process/CUDA context; this does not require fabricated Q1/Q3 producer records.

**Fix direction:** enforce illegal-access scanning across every stage, including report-only warm-up. Preserve the intended separate policy for ordinary stock warm-up failures. Also scan whole logs rather than only their final 400,000 characters (`rp_summary.py:64`), so an earlier error cannot disappear behind later output.

### RP-S3 — HIGH / BLOCKER for the claimed budget guarantee: HARD_END is not an overall deadline

**MEASURED:** `RP/box/run_realprobe.sh:32` only assigns a timestamp. `RP/box/rp_lib.sh:18-38` consults it when choosing stage caps. There is no independent batch watchdog. Preflight/copy/container setup (`run_realprobe.sh:37-147`), post-stage Docker listings (`:162-164`), cleanup Docker exec/remove/chown/deletion (`:103-116`), and summary are not bounded by it. `stockwarm` has a fixed 600/660-second timeout rather than a remaining-time cap (`:152-153`), followed by an unbounded wait. Cleanup's synchronous Docker exec can hang indefinitely before container removal. The INT/TERM trap calls cleanup but has no explicit terminating exit (`:118`).

**Reproduced command:** `python3 -B -I /tmp/realprobe_sol_cleanup_bound.py`, output `/tmp/realprobe_sol_cleanup_bound.log`. It executes the exact extracted cleanup function with a harmless Docker stub: a 3-second chown and a hard end 1 second away finish **2 seconds beyond HARD_END**, exit 0. The cleanup function never reads HARD_END; the stub delay could be arbitrarily longer.

**Concrete failure scenario (CLAIMED native trigger):** a stalled Docker exec/daemon during final listing or chown leaves the VM billable beyond 45 minutes, although the GPU stages were individually capped. The README's claimed worst case of roughly 42 GPU-minutes (`RP/README.md:46-52`) consequently lacks an enforced upper bound. A slow download generally gives INCOMPLETE rather than overrunning its stage; it does not repair the missing outer bound.

**Fix direction:** provide/review an independent wall-clock fuse covering preflight, stages, diagnostics, cleanup, and the operator's stop deadline; bound Docker operations, guarantee terminal signal handling, and reserve teardown/fetch-back time. A concrete existing operator wrapper could satisfy this without modifying this batch, but none is supplied for review. This script intentionally performs no price/start/VM-stop actions (`run_realprobe.sh:4`, `RP/README.md:10-11`); one start attempt, current spot price, HOLD_START, and verified STOPPED remain external obligations. I did not inspect or execute that infrastructure.

### RP-S4 — MEDIUM: Q5 can finish FAIL after an OOM fallback yet the batch says COMPLETE; eight-rank memory estimate is optimistic

**MEASURED source:** `RP/box/realprobe.py:469-473` generates a full 256-expert board layer independently in each rank before slicing. `B:446-450` retains the full tensors until all 32-expert clones are made. `problems/moe_w4a16/nvfp4.py:114-123` generates large FP32 scale temporaries. Gate/up packed bytes alone are 4 GiB per process; a scale-shaped FP32 tensor is 2 GiB. The `mean + std*z` expression can have z/product/result alive together, giving approximately 10 GiB for this part of one process, or **80 GiB for eight coincident peaks**, before CUDA contexts and other allocations. This is source-derived allocation arithmetic, **not measured GPU peak usage**, and peak coincidence is scheduling-dependent. No free-device-memory or host-memory admission gate is present.

An OOM during preparation can be caught by the frozen module (`M:4180-4184`) without latching `_GIVE_UP` unless it is a build error/deadline. If stock repack subsequently succeeds, q5rank returns NOT FAST with rc 0 and no forwards (`realprobe.py:479-486`); q5build returns FAIL but need not list a build failure (`:595-601`). Summary makes NOT FAST report-only (`rp_summary.py:107-109`).

**Reproduction:** `python3 -B -I /tmp/realprobe_sol_q5_oom.py`, output `/tmp/realprobe_sol_q5_oom.log`: a producer-consistent rank with an OOM fallback, empty `_GIVE_UP`, no forwards, and parent FAIL yields **exit 0 / COMPLETE**, with just a report flag. An OOM during weight generation outside the catch, a rank killed by the OS, or a failing stock repack instead becomes a correctly rejected rank crash; I did not reproduce any native OOM.

This follows PREREG's explicit synthetic NOT FAST exception (`:80-82`), so it is also a specification problem: COMPLETE cannot mean that all eight ranks ended fast, which Q5 says it investigates (`:123-125`). Mark that question unanswered/incomplete on such a path. Avoid conflating transient resource failure with successful eight-rank qualification. Generate rank-sized synthetic data or serialize generation before a build-race barrier if the batch is revised; independently size memory for the actual card. An 80 GB card is particularly exposed. The launcher only records total memory; it does not establish capacity/headroom.

### RP-S5 — MEDIUM: Q3 does not use serving's wider-batch router, and normalization cannot establish real routing density

**MEASURED:** `RP/box/realprobe.py:770-776` always computes router logits from FP32 normalized stream proxies using `F.linear`. On SM90, serving switches above T=8 to `forward_split2(hidden_states)` (`serving/sglang/python/sglang/srt/models/muse_spark.py:250-254,815-819,866-869`; `.../router_gemm.py:19`). That path uses BF16 FFN input and BF16 hi/lo router weights with FP32 accumulation (`muse_spark.py:272-289`). These can produce different logits/top-8 around boundaries even for the same stream proxy. The pre-expert projection's F.linear is likewise a proxy for serving's dispatched GEMM path.

The stated R/E families are reasonable explicitly limited probes. They do not justify `PREREG.md:98` claiming real-layer routing density/magnitudes merely because norms rescale: norm gains are direction-dependent and the real router's per-rank load depends on directions. Across all eight ranks, 8 selected experts/token imply an **arithmetic rank-average** of one local route/token, not a guarantee for each rank or a real-activation distribution.

**Failure scenario (CLAIMED):** the probe routes fewer tokens to sensitive experts than serving's actual router and understates their M0d/stock gap. This is not a new Q3 numeric threshold or proof of a kernel error. Fix the claim, or execute the exact serving front end on the declared proxies; retain “real activations/token-flip probability UNKNOWN.”

### RP-S6 — MEDIUM for the literal transfer cap: error bodies are charged after over-reading

**MEASURED:** successful range bodies reserve bytes before requesting and decrement reservations per block (`RP/box/hfrange.py:256,303-320`). But a non-206/non-200 reply reads up to 65,536 bytes before calling `Budget.add(..., reserved=False)` (`:272-275`). That read is neither reserved nor clipped to remaining cap. BudgetExceeded is fail-closed **after** the bytes were read.

**Reproduction:** `python3 -B -I /tmp/realprobe_sol_error_budget.py`, output `/tmp/realprobe_sol_error_budget.log`. A mocked 503 body with an 8-byte cap reads/charges **65,536 bytes**, then raises BudgetExceeded. No real network was used. Concurrency can add other in-flight reads. Thus 35e9 is a successful-data/read accounting guard, not an exact maximum for every HTTP-body byte, still less all network traffic including headers/TLS or bytes sent before a refused 200 connection closes.

Fix direction: do not consume error bodies, or reserve/limit them before reading; define explicitly what the cap counts. The normal pinned plan is 33,450,511,360 bytes, leaving substantial headroom, so this is not a claim that ordinary downloads necessarily breach 35 GB or the dollar budget.

### RP-S7 — MEDIUM / residual scope: root tests writable-cache behavior under root, not the unknown judge user

**MEASURED:** `RP/box/run_realprobe.sh:138-141` uses image-default root and no user/cache/job overrides; q5build records defaults rather than requiring a judge-specific UID or permissions (`realprobe.py:536-542`). The local image CPU control returned UID 0, HOME `/root`, build root `/root/.cache/torch_extensions`, and unset MAX_JOBS/TORCH_EXTENSIONS_DIR/TRITON_CACHE_DIR. In the same control root wrote a 0555 directory while UID 65534 received EACCES.

**Command:** the Docker command recorded in `/tmp/realprobe_sol_image_cpu.py`'s accompanying review command history; output `/tmp/realprobe_sol_image_cpu.log`. Reproduce:

```bash
docker run --rm --pull=never --network none --memory 4g --memory-swap 4g --cpus 2 \
  -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 \
  -v /home/yannic/Documents/Repos/MuseSparkKernelChallenge:/home/yannic/Documents/Repos/MuseSparkKernelChallenge:ro \
  -v /tmp/realprobe_sol_image_cpu.py:/tmp/review.py:ro \
  lmsysorg/sglang:dev-muse-spark-open python3 -B /tmp/review.py
```

A successful default build here cannot exclude unwritable judge HOME/cache/mounts, different CPU/job concurrency, or a different image under the mutable tag. These limitations are acknowledged at `PREREG.md:125-128`; retain them in the decision. Source uses two default Arm-A define tuples, so typically two shared extension libraries across ranks, not literally one library for both ranges. No native build or future judge permissions were verified.

## Direct answers about what the probes actually measure

### Q1 — genuine hook/data/bounds, with a limited sample

**MEASURED source:** `realprobe.py:250-282,652-681` constructs the real MuseSpark1xFp4Experts, copies exact checkpoint-layout slices, creates the real zero-centered post-expert norm in BF16, precomputes effective gains, and invokes the real quant hook (`:425`). The frozen hook calls prepare_layer and attaches its returned FastMoe (`.../quantization/muse_spark_nvfp4_moe.py:129-142`). Actual `_forward_marlin` uses that object when set (`.../muse_spark_fp4_moe.py:599-606`). Therefore this is positive fast-path evidence by pinned construction, not merely a log saying “fast” while a comparator calls stock. Q3 calls the returned module FastMoe directly.

Plan and loop cover layers 59, 2, 31 × offsets 0,32,...,224. Norm/global/input-scale slices are real. Defaults are Arm A True/False (`overlay/.../environ.py:1775-1776`), PRMT/SC6 selection comes from the module's byte predicates, and `_module_defines` includes `-DOKC_MRND=2 -DOKC_DET=1` (`M:3649-3662`). Q1 records both define lists, but summary does not verify them (RP-S1).

The replay uses the same synthetic/isolation makers, seeds, original native expert tensors, fast object's effective global/norm scales, reference, row metric and bounds (`realprobe.py:343-389`; `M:4081-4118`). Its hardcoded n_glob=256 matches the constructed class. No different-bound or different-data substitution was found in the production replay. The provided CPU fixture deliberately opens bounds/reduces sizes and stubs kernels; that is declared test-only and is not native evidence.

Forcing full on each sampled layer **is a strict superset of ordinary later-layer tests on that same layer**: `_LAYER_SIZES=(16,128)` is contained in `_FULL_SIZES`, with the same seeds, isolation and empty-local checks (`M:3602-3605,4089-4115`). It also resets `_GIVE_UP` for each item, unlike a sequential server (`realprobe.py:668-669`), so it does not test whole-model latch propagation. A full-only failure on layer 59 would be a conservative pre-registered hold, not proof that serving's reduced test on layer 59 fails. The actual first NVFP4 layer, layer 1, is absent from Q1; passing three later layers does not establish its full first-layer admission.

### Q2 — own guards, not 60 complete preparations

**MEASURED source:** calls the actual `_check_layer`, `_check_serving_mode`, `_kernel_norm_weight` for each rank with real norm/global-scale bytes (`realprobe.py:1010-1037`). The four large dummy tensors are used for shape/dtype/device/contiguity checks only; the called guard does not inspect their uninitialized expert/scale contents (`M:3827-3906`). This is a valid guard probe, not a 60-layer numerical test. Header shapes/exclusion/config checks are explicit (`realprobe.py:976-1004`), layers 0/61 are reported separately.

Outside Q1, scale bytes are sampled in paired 4-expert blocks, with deterministic plan choices. A sampled LUT-ineligible byte is sufficient to show a LUT selection there; clean samples cannot exclude bad bytes elsewhere. Zero samples for a rank are recorded as `none fetched` (`:1058-1060`), with no minimum sampling gate. The preregistration deliberately accepts what arrived. Keep sample counts visible; “60 guard-tested layers” does not mean “60 complete scale censuses” or “60 fast preparations.” Summary must still independently validate these records (RP-S1).

### Q3 — fair identical-input arm comparison, proxy distribution only

**MEASURED source:** one input dictionary per layer is shared across all ranks (`realprobe.py:854`). M0d, stock A twice and separately prepared stock B receive exactly the same x/ids/tw (`:935-940`, `:803-806`). Stock clones the native tensors and uses the same BF16 effective norm and stock gate-scale collapse (`B:536-565`). The local-route mask uses global IDs against each offset (`realprobe.py:938-941`), preserving EP8 density instead of forcing all eight routes into the local rank. Isolation cases are separately labelled.

The 8-rank sums are accumulated in FP32 and rounded once to BF16, only after all ranks succeeded (`:889-895,943-946`). This is a serial mathematical sum of rank partials, not a measured NCCL all-reduce or its reduction/rounding order. Q3 reports gaps and stock A/A without selecting a threshold, appropriately. Its router/distribution limits are RP-S5; real token-flip risk remains unestimated, as pre-registered.

### Q4 — actual qualification functions and bit comparisons; weaker duration and inventory validation

**MEASURED source:** the stage calls the pinned qualification `prepare`, `measure`, independent references, `numerics_verdict`, and `soak_one` (`realprobe.py:1131-1167`). The plan generates 322 numerical cases and 28 soak runs across the 14 widths and two configurations. Numerical bounds come from `B:1387-1437`: finite oracle/output, independent reference identity, batch/row bounds, A/A-based stock bounds/bit margin and per-config median. New-width numerical cases are standard/uniform, not new per-expert isolation cases; the expert-bound branch applies only when an isolation case is present.

`B:1455-1541` compares every synced repeat and every queued replay to the same input's first synced output and writes synthetic witnesses on failure. Integer reinterpretation in `B:645-654` distinguishes +0/-0 and counts NaNs as differing. The targeted image CPU test measured signed-zero differing=1, NaN differing=1 and dtype mismatch rejected. This is real bit comparison, not floating-value equality. It does not prove native repeatability until run. Q4 uses 300 queued replays, not the earlier 2,000-replay qualification duration; that reduction is explicit in PREREG and does not replace any separately required submit soak. The unsafe part is the downstream summary's trust, RP-S1.

### Q5 — real race/build attempt under an approximation of judge defaults

**MEASURED source:** eight subprocesses are launched without waiting between them (`realprobe.py:561-565`), each uses the real class and hook; build/cache paths, module/library identities, timings and written files are recorded. Their build sections need not begin simultaneously because imports and full-weight generation precede the hook, and all eight share one device instead of one per rank. Both actual memory peak and build/lock behavior remain UNKNOWN. Root and image-tag limitations are RP-S7; NOT FAST/OOM completion is RP-S4.

## Weight integrity, secrets and storage

**MEASURED local consistency:** `/tmp/realprobe_sol_manifest.py` independently matched all 128 pinned LFS oid/size/Xet triples to the retained official and both mirror listings; verified the four small files' git-blob SHA1 values; checked every exact row offset, dtype, shape, byte count and unique item ID. Output: `/tmp/realprobe_sol_manifest.log`, 2,236 items, **33,450,511,360 B**. These are retained-listing checks, not fresh authentication of the official API or mirror.

The host fetcher uses explicit http.client requests and TLS validation, no redirect auto-follow, no Authorization or token discovery. Resolve requires official oid/size and pinned Xet hash (`hfrange.py:219-236`); disallowed scheme/host is rejected (`:181-184,237-244`); GET requires 206, matching ETag and exact Content-Range (`:272-301`). Missing ETag/Content-Range/resolve content-address fields fail closed. Content-Length is optional but, when present, checked; a fixed requested body length and short-read/resume handling remain. CDN ETag accepts either pinned Xet hash or LFS oid, slightly broader than PREREG's prose requiring Xet only, but both are official pinned identities. Range payloads are **not independently SHA256-verified against a full-shard oid**; integrity relies on the checked HTTPS service metadata binding, not a computed partial-file digest.

The original host fixture suite, reproduced without `--live`, passed **71/71** in 36 s (`/tmp/realprobe_sol_provided.log`): wrong/missing oid/Xet/ETag, wrong size/range, ignored range, fatal status/host, resume, caps/deadlines and stated blocker controls. This did not cover RP-S1/S2/S6. No real network was used in this review; fake-server traffic was small and local.

`local/pin_manifest.py:65-79,95-100,119-139` is the only token-reading path; it contacts huggingface.co directly, does not follow redirects, and excludes response bodies from error messages. I did not run it or read the token. `SYNC_FILES.txt` has only repository paths; launcher exports only PYTHONPATH/RP locations to the container. No token-shaped literal was found in a filenames-only regex scan of RP. This establishes no identified source route for the PC token to the box/log/results, not a forensic guarantee about earlier external syncs or execution history.

No downloaded code is executed or unpickled: safetensors headers use json.loads (`hfrange.py:373-390`), tensor ranges use raw .bin files and torch.from_file (`realprobe.py:210-220`). Only pinned local code is imported. Scratch is outside repo/results and read-only in the container (`run_realprobe.sh:79,139`); only scalars/metadata are emitted from real tensors. Q4 witnesses use synthetic tensors. No weights are written to Git or these result records by the reviewed code.

Default cleanup deletes scratch and emits a removal receipt (`run_realprobe.sh:111-116`), but errors are swallowed and `scratch_removed=NO` does not affect summary. `--keep-scratch` deliberately retains it. Verify cleanup externally before calling the session closed; do not fetch weight scratch back. The results mount is writable by root, while the repository/overlay mounts are read-only.

## Time, evidence retention and VM/session safety

The nominal main-stage cap sum is 2,160 s (36 min); individual stages use TERM then KILL and an outer timeout, with remaining-time clipping and a reserve (`rp_lib.sh:18-38`). The original fixtures exercised these successfully. Deadline-limited data waits become INCOMPLETE. Fetch threads check deadline before tasks, not continuously while an active request reads (`hfrange.py:478-484`); host stop_fetcher requests TERM, then KILL after up to 60 s (`run_realprobe.sh:94-101`). Whole-session enforcement is still absent (RP-S3).

Scratch preflight requires 45 GB at /var/tmp, then executor rechecks actual free bytes against the plan plus 2 GiB (`run_realprobe.sh:59-60`; `hfrange.py:530-534`). Logical scratch size is bounded by the preplanned ranges, using preallocation and atomic .part -> .bin publication. This reasonably accommodates normal checkpoint scratch. It does not reserve those bytes, cap Docker/host memory, or bound simultaneous build caches/other processes on a shared filesystem. No claim of a measured full-disk or device-memory peak is possible here.

Q1 saves after each item (`realprobe.py:742-743`), Q3 after each rank/sum (`:879-896`), Q2 after each measured layer (`:1071-1072`), Q4 after numerical blocks and soak runs (`:1137-1170`). Q5 ranks write their own records on completion; the parent aggregates at the end. Stage crashes are recorded by stage_main where possible. Killed in-progress items may lose detailed measurements but surviving exit/progress receipts correctly prevent a pass for the main stages. Real-weight failure tensors are not retained as witnesses, so default scratch removal leaves scalar/log evidence, not a replay-ready real failure packet.

The normal launcher removes its long-lived container (including compilation caches); detached build children can escape a stage's timeout process group because `M:3694-3695` starts a new session. q5build explicitly pkills matching compilers on its own handled rank timeout (`realprobe.py:570-576`), but a stage-level kill can bypass that branch. Such children can affect later stages until the container is removed. The pkill is container-scoped in normal use; I did not run it. No VM stop, price check, one-start receipt, or post-stop disk cleanup was exercised.

## Pre-registration and retained seals

**MEASURED:** all 26 PINS.md5 entries and the 5,526-file base-tree manifest passed from repo root. MD5SUMS passed from RP's own directory (its paths are relative there). Shell syntax checks passed. Exact hashes reasserted:

- PREREG.md: `3297043f6d2ed7504f8e6e39415bd620` (PINS.md5:15).
- Frozen patch: `d3dc7926f67935872d8a0234ffd25c6b`.
- Frozen M0d module: `36e9d2b9711455b78be3d1de0f9525e4`.

The launcher checks these pins before launching work (`run_realprobe.sh:37-41`), and per-process module/patch checks exist (`realprobe.py:100-128`). That is a functioning current seal. The claim that it predates every box result is supported by the supplied document/log history, **not independently proven chronology**; I did not inspect a VM or authenticate remote timestamps.

B1-B6 are explicit, and most producer mappings exist: crash/nonfinite, real fallback/guard/exclusion/eps, LUT, qualification numerical/soak failures, and default build/rank failures. RP-S1/S2 show that the consumer does not fully enforce them. Q5's report-only synthetic fallback exception conflicts with treating its question as fully answered (RP-S4). Q3's lack of threshold and refusal to estimate token-flip probability are fixed in advance; there is no post-data tuning choice in its code. Sample order/seed/offsets and time-limited sampling are prechosen, not selected by observed numerical results. A changed preregistration after a run would require a new artifact/seal as the document says; no such modification was made by this review.

## What remains unverified

No native H200 build, real-weight self-test, real scale census, numerical output, routing distribution, race/soak result, peak device/host memory, VM/CDN throughput, actual image on the box, judge UID/mount/CPU policy, price, start count, outer VM fuse, STOPPED state, or cleanup receipt was measured. Neither the green original CPU fixtures nor the targeted integer-bit/permission tests establish those outcomes. Real activations, first-layer numeric admission, all-60-layer numeric admission, TP8/EP8 collectives, full-model/token agreement, acceptance, TTFT and throughput remain outside what this batch can establish.

Admission can be reconsidered after the summary/inventory and stockwarm failures are closed and an enforced session-wide deadline/stop path is supplied. Keep the frozen patch/module untouched; these are batch/report/control defects.
