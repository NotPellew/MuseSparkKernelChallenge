# C — falsifier for “the 700 W power cap causes the non-MoE slowdown”

**Status: DESIGN ONLY; no box run performed.** This is deliberately blind to the other power-cap and rule-cost studies.
The measured starting point is `dev/research/serving_waitshift_2026-10-30/RESULT.md` and its saved outputs.

## 1. Hypothesis, endpoint, and pre-registered prediction

The hypothesis is not merely “power correlates with the slowdown.” It is:

> Our MoE raises board power; the 700 W governor therefore lowers the whole-GPU SM clock; that lower clock explains the
> duration increase of the unchanged non-MoE GEMMs in our arm.

The decisive intervention is to give both arms the **same, lower SM clock (1400 MHz)** while keeping both below 700 W.
This removes the arm-dependent clock without changing the serving code, model, prompts, profiler, or memory clock.

For concurrency `c ∈ {16,32}` and each of the four existing trace groups, define

`R(c,g) = median duration ours(c,g) / median duration stock(c,g)`.

The four groups are exactly those in `post_proj_read.py`:

1. `post_expert_proj` immediately after MoE;
2. the same rung's post-projection GEMM after `norm_gate`;
3. the post-projection GEMM after FlashAttention;
4. the post-projection GEMM after `act_and_mul`.

Thus the primary endpoint is **eight ratios**, not an average that could hide one residual. The c16 post-MoE residual
(measured 1.153 versus a 1.127 clock ratio) is explicitly included; it cannot be dropped post hoc.

**Prediction fixed before the run:**

- If the cap/clock path is the whole cause, all eight ratios become `<= 1.02`.
- Any valid ratio `> 1.03` is a residual arm effect: the cap is **not the whole cause**.
- A value in `(1.02,1.03]`, with no value above 1.03, is inconclusive rather than a pass.

The original measured profiled-turn clocks were stock/ours 1725/1530 MHz at c16 and 1680/1470 MHz at c32, with the
0x4 flag on 100 % of busy samples. At 1400 MHz both arms must instead be uncapped and at the same clock.

## 2. Primary experiment

### 2.1 Arms, rungs, turns, and trace samples

Use the existing shard62 rehearsal and overlay, with only the MoE environment different:

- `stock`: `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0`;
- `ourswgs`: the fused WGS layout, all 62 layers fast and no fallback.

Run **ourswgs first, stock second**, matching the measured pair's order. For each arm:

```text
model          /okc_cache/rh/shard62
rungs          16,32                    (the two decision rungs only)
turns          3, prompt 4096, seed 1234
profile        turn 1 at both rungs, the existing 24-step request
repeat         none; passes 1; logprobs off
output         h200/results/power_cap_1400/shard62/{ourswgs,stock}/
```

This is the targeted form of the documented `rehearse.py` interface, not a new serving harness. Turns 0 and 2 supply
unprofiled latency and power samples; turn 1 supplies the traces. Require a valid `result.json`, 220 tokens in every
request, all expected fast-path checks, and one analyzable 24-step trace per arm/rung.

For comparability with `post_proj_read.out.txt`, each arm/rung must yield the same trace populations as the baseline:
**n=1488** for post-MoE and after-`norm_gate`, and **n=120** for after-FlashAttention and after-`act_and_mul`. These are
24 steps × 62 layers (or the corresponding five target-layer occurrences); they are not 1488 independent experiments.
A missing group, short trace, or changed population makes that pair invalid.

### 2.2 Who sets the lock, and how to prove that it holds

Set clocks on the **VM host**, using the same passwordless-sudo route as `remote_dev.sh up`:

```bash
sudo -n nvidia-smi -lgc 1400,1400
sudo -n nvidia-smi -lmc 3201,3201
```

The container remains the place where SGLang and the rehearsal's `nvidia-smi -lms 500` telemetry run. Do not rely on a
container-issued `-lgc`: the known-working administrative path is host root. The host gate samples the driver while a
load runs inside `okc_dev`, so host and container readbacks cover the same physical GPU.

Two operational details are load-bearing:

1. `remote_dev.sh up` **reapplies 1980 MHz**, and its retry path does so again. Set 1400 MHz only after `up` has finished;
   never call `up` between the lock and the two arms. An unmodified `release_batch.sh`, which calls `up`, therefore cannot
   release this experiment by itself.
2. The old `-lgc 1980,1980` command reported success while the actual box stayed at 1830 MHz. Command success, a state
   file, or an idle read is not evidence. Conversely, a low idle read alone is not failure (`GpuIdle` is expected). The
   only acceptable proof is an exact readback **under load**, followed by exact readbacks throughout the serving turns.

With the higher-priority queue drained and all later GPU work held, perform the lock and loaded gate while holding the
exclusive VM run lock:

```bash
ssh okc-h200p 'cd ~/MuseSparkKernelChallenge && flock -x ~/okc_dev/run.lock bash -c "
  set -e
  sudo -n nvidia-smi -pm 1
  sudo -n nvidia-smi -lgc 1400,1400
  sudo -n nvidia-smi -lmc 3201,3201
  bash h200/clock_gate.sh --state \$HOME/okc_dev --container okc_dev \
    --docker \"sudo -n docker\" --sm 1400 --mem 3201 --tol 0 --samples 20
"'
```

`clock_gate.sh` waits for the container load's `ready` line and then takes 20 loaded samples. `--tol 0` means every one
must read exactly 1400 MHz SM and 3201 MHz memory, with no power/thermal slowdown reason. A refusal, an unreadable
sample, or one off-target sample is a **failed preflight**: do not unhold the arms. Its memory-bound load is only a lock
preflight, not proof that serving will stay below 700 W; the serving telemetry below decides that.

### 2.3 Run-validity rule (all requirements, on BOTH arms)

The rehearsal already records timestamp, SM/memory clock, power, temperature, GPU utilization, memory use, and throttle
reasons every 500 ms. Its `clocks_throttle_reasons.active` field is the old-name query for the same 0x4 SW-power-cap bit.
Use only samples inside a c16/c32 turn interval from `result.json`; define **busy** exactly as the waitshift analysis did:
`utilization.gpu >= 50 %`. Never use idle samples to make the clock or cap test pass.

The pair counts only if every condition holds on both arms:

| Check | Pre-registered acceptance rule |
|---|---|
| Lock readback | `min SM = max SM = 1400 MHz` in every busy sample, pooled and per rung |
| Power | every busy sample is strictly `< 700 W`; a median below 700 is not enough |
| SW cap | 0x4 in `<= 1 %` of busy samples per rung and per pooled arm; **zero** 0x4 samples in the c16/c32 profiled turns used for the GEMM endpoint |
| Other slowdowns | no HW slowdown, SW/HW thermal slowdown, or HW power-brake bit in busy samples |
| Sample coverage | at least 100 pooled busy samples per arm and at least 10 profiled-turn busy samples per arm/rung; report actual n, not just medians |
| Serving/trace | stored `ok=true`, correct MoE path, complete turns, and the 24-step/group populations above |

The ~0 % cap allowance is therefore exactly 1 % at sampled-turn level, and the decisive profiled turns are stricter:
no cap samples at all. A violation in either arm makes the **whole pair INVALID**. Do not salvage one rung, silently drop
bad samples, widen the clock tolerance, or interpret the GEMM ratios causally.

Record per arm/rung and separately for the profiled turn: sample n, SM min/median/max, power min/median/max, cap-flag
fraction, temperature min/median/max, and all nonzero slowdown reasons. This recreates `power_by_rung.out.txt` and
`profiled_clock_check.out.txt`, but with validity based on busy samples rather than the old all-sample clock median.

### 2.4 Proposed queue lines

Keep these **#HOLD** behind already approved higher-priority work. They assume shard62 and its weights are already in
`/okc_cache`; no prep or port-check rerun is proposed. The second arm is fail-stop chained to the first.

```text
#HOLD kimi-pc1400-wgs|20m|x|serving/rehearsal_2026-10-30|bash -lc 'set -e; R=serving/rehearsal_2026-10-30; O=h200/results/power_cap_1400/shard62; md5sum -c --quiet "$R/MD5SUMS"; pm=$(md5sum "$R/out/patch_c1b.diff" | cut -c1-8); python3 "$R/make_overlay.py" --patch "$R/out/patch_c1b.diff" --out "/okc_cache/rh/overlay/$pm"; export RH_TREE="/okc_cache/rh/overlay/$pm/python"; python3 -u "$R/rehearse.py" --model /okc_cache/rh/shard62 --arm ourswgs --rungs 16,32 --turns 3 --prompt 4096 --profile-rungs 16,32 --out "$O" --startup-timeout 900 --deadline 1020 --trace-wait 90 --prewarm'
#HOLD +kimi-pc1400-stock|20m|x|-|bash -lc 'set -e; R=serving/rehearsal_2026-10-30; O=h200/results/power_cap_1400/shard62; md5sum -c --quiet "$R/MD5SUMS"; pm=$(md5sum "$R/out/patch_c1b.diff" | cut -c1-8); python3 "$R/make_overlay.py" --patch "$R/out/patch_c1b.diff" --out "/okc_cache/rh/overlay/$pm"; export RH_TREE="/okc_cache/rh/overlay/$pm/python"; python3 -u "$R/rehearse.py" --model /okc_cache/rh/shard62 --arm stock --rungs 16,32 --turns 3 --prompt 4096 --profile-rungs 16,32 --out "$O" --startup-timeout 900 --deadline 1020 --trace-wait 90 --prewarm'
```

Only after the host gate passes, unhold exactly these two labels and flush the queue; every later job must remain held.
After both finish, fetch the result directory and restore the normal box clock policy **before releasing any other job**:

```bash
sudo -n nvidia-smi -lgc 1980,1980
sudo -n nvidia-smi -lmc 3201,3201
```

The expected loaded readback after this restoration is the box's known flat **1830 MHz**, not a claim that 1980 suddenly
held. If a power-limit fallback was also run, restore `sudo -n nvidia-smi -pl 700` as well.

## 3. Analysis and exact decision table

Reuse `dev/research/serving_waitshift_2026-10-30/post_proj_read.py` without changing its kernel matching, grouping,
median, gap, or overlap logic. Its result root is currently hard-coded, so the execution driver must change only that
root to `h200/results/power_cap_1400/shard62`. A no-file-edit invocation is:

```bash
python3 - <<'PY'
p = 'dev/research/serving_waitshift_2026-10-30/post_proj_read.py'
s = open(p).read().replace(
    'h200/results/serving_rehearsal/shard62',
    'h200/results/power_cap_1400/shard62')
exec(compile(s, p, 'exec'))
PY
```

For the smi analysis, reuse the existing waitshift alignment: turn intervals come from `result.json`; trace UTC is
`baseTimeNanoseconds / 1e9 + ts / 1e6`; busy means utilization at least 50 %. Keep profiled and unprofiled summaries
separate. The primary ratios use the same median-of-instance-durations calculation as the saved baseline. Launch gaps,
early starts, and other-stream overlap remain diagnostic, not substitutes for the duration endpoint.

| Validity and observed eight ratios | Verdict | Action |
|---|---|---|
| Any arm fails a lock, power, cap, sample, serving, or trace requirement | **INVALID** | No causal interpretation. Restore clocks; use the consistency fallback. |
| Valid, and **all eight** `R <= 1.02` | **GO: cap/clock explanation survives as the whole measured explanation** | The arm-wide non-MoE gap is explained by unequal capped clocks. Prioritize measured J/step energy work, subject to §5 gates. |
| Valid, and **any** `R > 1.03` | **NO-GO for “cap is the whole cause”** | A same-clock residual exists. Localize it by the named group/rung; do not present an energy-only fix as a complete explanation. |
| Valid, no `R > 1.03`, but at least one `1.02 < R <= 1.03` | **INCONCLUSIVE** | No promotion based on this pair. Optionally repeat one c16/c32 pair in stock→ours order with identical validity rules; disagreement stays inconclusive. |

“GO” concerns causation of the non-MoE slowdown, not whether to keep the MoE port: the measured serving arm is already
23–39 % faster overall. Likewise, a same-clock residual does not erase that end-to-end win.

## 4. Fallbacks when `-lgc` is refused or does not hold

### Fallback 1 (primary fallback): time × busy-clock consistency — CLAIMED strength

This needs **zero new box minutes** for the existing c1/c16/c32 traces and c1/c4/c16/c32 smi logs. It is observational,
not a replacement for the controlled intervention. c4 has no saved trace, so it contributes clock/power and step-time
only; do not invent per-kernel c4 data.

For every exact kernel name + predecessor context + rung:

1. Align each arm's trace and profiled turn to its busy smi samples as above.
2. Measure duration `D` and busy clock `f`. For an SM-bound kernel, expect `D ∝ 1/f`; for an HBM-bound kernel, expect
   approximately `D ∝ f^0`.
3. Report the ours/stock duration ratio beside `f_stock/f_ours`, and the implied exponent
   `beta = log(D_ours/D_stock) / log(f_stock/f_ours)`. Clock mediation is consistent with `0 <= beta <= 1`: 0 is
   memory-bound, 1 is SM-clock-bound.
4. Also report the clock-normalized duration `D*f` and any remaining arm offset. Use exact-kernel/rung fixed effects when
   pooling; c16 and c32 post-projection kernels have different names/shapes and must not share an intercept.
5. Use per-turn or time-bin medians where coverage permits, not just a global all-sample clock. Do not assign microsecond
   kernels a false precision from a 500 ms smi sample.

A duration ratio above the clock ratio by more than 3 %, a systematic `beta > 1`, or a persistent arm offset after the
appropriate 0/1 clock scaling is evidence of a residual. Values between 1 and the clock ratio are consistent with a mix
of SM and HBM bound behavior. The existing read is therefore **consistent with** the cap hypothesis (except the small
c16 post-MoE residual), but every conclusion from this fallback remains **CLAIMED strength**: smi aliasing, correlated
voltage/temperature, and only two arms prevent causal proof.

### Fallback 2 (secondary): lower `-pl` on both arms — weaker dose-response

If a power-limit run is still useful after Fallback 1, query the supported range, reset SM locking so clocks can float,
and set the same lower limit on the host (500 W example, only if supported):

```bash
nvidia-smi -q -d POWER
sudo -n nvidia-smi -rgc
sudo -n nvidia-smi -pl 500
nvidia-smi --query-gpu=power.limit,clocks.sm,power.draw,clocks_event_reasons.active --format=csv
```

Repeat the same targeted c16/c32 arms at the same limit, requiring both to be power-capped in busy c16/c32 samples and
recording their different busy clocks. Analyze duration ratio against clock ratio exactly as above. Restore 700 W and the
standard clock policy immediately afterward.

This is weaker by construction: **both arms remain capped**, merely at another operating point. Agreement with the clock
ratio is a dose-response consistency check; disagreement can localize a residual, but neither outcome can establish that
removing the cap removes the slowdown. Voltage/frequency effects and a different thermal state remain confounded. It must
not be relabeled as the primary falsifier.

## 5. Gates for any later energy fix

An energy candidate is evaluated on Joules per serving step under the cap (NVML energy-counter deltas over at least
1000 comparable replays at c16/c32 shapes), not on a lower instantaneous watt reading alone. It must also pass all of:

1. **Kernel track at the normal flat 1830 MHz.** Verify the loaded clock; then run the standard paired CUDA-graph
   decode and MoE A/B harnesses with cold-L2 flushing, interleaved order, an A/A control, and independent process
   blocks (an even count, at least 6; more where b1 matters). MoE uses both judge seeds and the default seed set.
   Adoption requires no aggregate REAL LOSS and no corrected per-shape REAL LOSS beyond the A/A noise band. Ordinary
   correctness, changing-input soak, and sanitizer gates still apply.
2. **No concurrency-1 latency loss.** Compare energy-fix ours against current ours, same prompts and server flags, in
   at least three alternating-order server-start pairs. Gate both unprofiled c1 decode-step latency and turn-0 TTFT:
   `fix/current` must have its 95 % upper confidence bound `<= 1.00`. If the measurement is too noisy to prove no loss,
   collect more pairs or do not promote it; a capped c16/c32 win cannot buy a c1 regression.
3. **Serving validity remains intact.** Every layer stays on the intended path, outputs/correctness pass, and the
   energy improvement is reported together with busy clock, power, 0x4 fraction, and c16/c32 step time. Lower watts
   achieved by simply doing work more slowly is not an energy win.

## 6. Cost and priority

Estimated warm-cache box cost for the primary targeted pair:

| Item | Box minutes (ESTIMATE) |
|---|---:|
| Host lock + 20-sample loaded gate + restoration | 2–3 |
| ourswgs, c16/c32, three turns and two traces | 8–12 |
| stock, c16/c32, three turns and two traces | 12–17 |
| **Total, including buffer** | **24–34** |

The two 20-minute queue timeouts are failure bounds, not the expected billed duration. Trace reading and decision-table
analysis run locally and add no GPU-box time. A borderline reverse-order pair costs another approximately 24–34 minutes;
Fallback 1 costs zero; the optional lower-`-pl` pair costs approximately 24–34 minutes and should not be automatic.

Leave the lines #HOLD until the approved V1z/U01/decode/serving/profiling work ahead of them is complete. Best placement
is at the tail of an already running serving window, reusing the warmed shard and overlay, not a new VM started solely
for the observational fallback. Never preempt higher-priority work or let an `up`/NCU clock reset silently change the
experiment's operating point.

## 7. Risks and how the design bounds them

- **Lock refusal or silent drift:** exact loaded preflight plus every-busy-sample equality; anything else is INVALID.
  The 1980 history shows why exit status and idle reads are insufficient.
- **Power still reaches 700 W at 1400 MHz:** the intervention failed; do not interpret the ratios. This is especially
  important during the profiler's own activity.
- **Profiler perturbation:** both arms use the same profiler, but profiled-turn power/clock validity is checked separately
  from unprofiled turns. Profiler overhead is not a per-kernel power measurement.
- **Thermal/order effects:** fixed SM and memory clocks remove the main drift, but temperature is recorded and thermal
  bits invalidate. A borderline result gets one reverse-order pair rather than a post-hoc explanation.
- **500 ms aliasing:** the cap test covers sampled busy turn windows, not every transient. Report this limitation and do
  not infer MoE watts or per-kernel energy from these logs.
- **Pseudo-replication:** 1488 kernel instances are nested in 24 steps. Use the pre-registered medians and bands, not a
  tiny nominal confidence interval from treating every instance as independent.
- **Different operating point:** 1400 MHz can shift the SM/HBM balance. A vanished gap proves the controlled same-clock
  result at this point; extrapolation to the 700 W/1700 MHz regime remains a first-order energy hypothesis.
- **State leakage to later work:** 1400 MHz (or a fallback 500 W limit) must never contaminate the 1830 MHz kernel gates.
  Hold later jobs and restore/read back clock and power policy before releasing them.
