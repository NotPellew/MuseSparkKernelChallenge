# vj_ab.py AB_B_PATH bug — full A/B verdict audit (2026-10-28)

Owner: research sub-agent (team NotPellew). Read-only audit: no `okc`, no queueing, git read-only.
Repo state audited: working tree at `f22b5ef` plus the uncommitted prefill-doc corrections.

## 0. Bottom line

- Bug window on the box: **2026-10-28 03:17:12 UTC** (`237abcd`) to **~11:00 UTC** (`4938ceb`).
  In that window `vj_ab.py run` deleted a caller-exported `AB_B_PATH` in `_collect`, so every
  `run`-mode A/B that set `AB_B_PATH` timed **A against that problem's default B**.
- Default B in the synced tool: MoE `problems/moe_w4a16/rebase/cand_vj_hard2.py`,
  prefill `problems/prefill_layer/rebase/cand_vj_hard1.py`, attention `problems/attention_decode/rebase/cand_vj_hard.py`.
- **17 jobs, 20 A/B verdicts are INVALID.** Six of them are the only paired performance
  evidence for the six MoE constant-lane designs (Kimi). Two more are Grok's MoE `elect.sync`
  and `h5_nofence` labs; the rest are the prefill hard2/hard2b/elect/setmaxnreg/rename numbers.
- `hunks` mode was never affected: it passes `b_path` explicitly and overrides the env.
  `vj_ab.py` has no importers. `h5_hunks.py` and `run_rename_ab.sh` call it as a subprocess;
  `np_ab.py`, `ab5b.py`, `ab.py`, `ab_fq8.py`, `ab_block.py` are separate tools.
- Box now has the fixed tool: `md5sum dev/tools/vj_ab.py` = `6b35cb9b782eaa47ebb95681ee1d6aa9`
  (read-only check via `remote_dev.sh run --cpu`, 2026-10-28 ~12:10 local). This is the md5
  job `0373` verified (`VJ_AB_MD5` / `VJ_AB_KEEPS_B`).

### How the wrong B is provable from the numbers

| lane | valid anchor | invalid runs |
|---|---|---|
| prefill | `0231` hard1 vs base **1.0525** [1.0515, 1.0535] (no `AB_B_PATH`) | `0249b/0256/0270/0283/0326/0369` all **1.0514–1.0526** → B = hard1 |
| MoE hard5 | `0115` hard2 vs base **1.0112** [1.0096, 1.0128] (pre-window) | `0250a` **1.0112**, `0271` **1.0115** → B = hard2 |
| MoE constant | `0373` hard5 vs base **1.0062** and `0115` hard2 vs base **1.0112**; `cand_const_base.py` is byte-identical to hard5 (md5 `b5569bc7…`) | six jobs **1.0033–1.0064** ≈ hard5 vs hard2 → B = hard2, candidate never loaded |

## 1. Master table — every A/B verdict that went through `vj_ab.py`

`claimed` is what the job log printed and/or the lane doc recorded. Ratio is B/A,
so >1 is B slower. "INVALID" always means B was the tool default, not the named candidate.

| job | lane | claimed verdict (recorded) | VALID/INVALID | actual B file | decision affected | rerun needed |
|---|---|---|---|---|---|---|
| **0231** prefill-hard1-gate | prefill (Grok) | hard1 vs base REAL LOSS **1.0525** [1.0515, 1.0535], every shape | **VALID** | `cand_vj_hard1.py` (tool default = intended; no override) | hard1's full fence is a real 5.2 % cost; hard1 is not the speed-neutral candidate | no |
| **0249a** prefill-hard2-gate | prefill (Grok) | "hard2 vs hard1" NOISE **1.0004** | **INVALID** | `cand_vj_hard1.py` (A was `hard1` → hard1 vs hard1) | hard2 looked cost-neutral vs hard1; used to explain the odd-iteration pairing | no — hard2 superseded by hard2b |
| **0249b** prefill-hard2-gate | prefill (Grok) | hard2 vs base REAL LOSS **1.0520** | **INVALID** | `cand_vj_hard1.py` | "hard2 is −5.2 %"; do not exact-check hard2; hard2 not frozen | no — `0371` covers hard2b |
| **0249c** prefill-hard2-gate | prefill (Grok) | h2_nofence vs hard2 REAL WIN **0.9974** | **INVALID** | `cand_vj_hard1.py` (A was `hard2`) | no-fence twin looked 0.26 % faster than hard2 | optional — twin is dead |
| **0256** prefill-nf-vs-base | prefill (Grok) | nofence vs base REAL LOSS **1.0519** | **INVALID** | `cand_vj_hard1.py` | no-fence twin rejected | no — twin dead |
| **0270** grok-h2-macro | prefill (Grok) | hard2 macro vs base REAL LOSS **1.0521** (candidate did not compile) | **INVALID** | `cand_vj_hard1.py` | broken queue discarded; retried as 0283 | no |
| **0283** grok-h2-macro2 | prefill (Grok) | hard2 macro vs base REAL LOSS **1.0518** | **INVALID** | `cand_vj_hard1.py` | "hard2 is −5.2 %"; KB guidance to empty the 13.0 macro branch | no — `0371` hard2b NOISE |
| **0326** grok-pf-h2b-gate (speed half) | prefill (Grok) | hard2b vs base REAL LOSS **1.0526** | **INVALID** | `cand_vj_hard1.py` | commit `f919765` "hard2b still −5.2 % despite identical cubin"; nearly blocked the freeze | no — `0371` hard2b NOISE |
| **0334** grok-pf-h1-elect | prefill (Grok) | elect vs hard1 NOISE **0.9992** | **INVALID** | `cand_vj_hard1.py` (A was `hard1` → hard1 vs hard1) | "elect.sync no gain in real files" (`f919765`); prefill elect never measured | **YES** — `0373` rerun failed to build; **`0376` is queued** |
| **0352** grok-pf-h1-smnr | prefill (Grok) | setmaxnreg-off vs hard1 NOISE **0.9997** | **INVALID** | `cand_vj_hard1.py` (A was `hard1` → hard1 vs hard1) | "setmaxnreg removal is noise"; not adopted | no — `0373` valid **0.9995** NOISE |
| **0369** grok-pf-rename-ab | prefill (Grok) | rename vs base REAL LOSS **1.0514** | **INVALID** | `cand_vj_hard1.py` | "rename not adopted; extension name does not explain the 5.2 % gap" | no — `0371` valid **0.9996** NOISE |
| **0371** grok-pf-rename-hunk | prefill (Grok) | hard2b vs base NOISE **1.0001**; rename-only NOISE **0.9996** | **VALID** (`hunks`) | explicit `--hunk` paths | **hard2b frozen**; rename not adopted | no |
| **0373** grok-rerun-ab | prefill + MoE (Grok) | h5/base **1.0062** REAL LOSS; h5_elect **1.0033** NOISE; h1_smnr **0.9995** NOISE; h1_elect **build failure** | **VALID** (fixed tool md5 checked) | explicit `AB_B_PATH`, honoured | corrected hard5 magnitude; elect/smnr not adopted | h1_elect only (`0376`) |
| **0196** moe-m16fd | MoE (Grok) | WSB fence-drain NOISE **1.0004** | **VALID** (`hunks`) | explicit `--hunk` | fence stays where hard3 put it | no |
| **0198** moe-h4-gate | MoE (Grok) | hard4 vs hard3 NOISE **0.9997**; bs16 REAL WIN **0.9715**, bs1/bs32 LOSS | **VALID** (`hunks`) | explicit `--hunk` | M=16 routing **not frozen** (judge bs16 gain did not carry) | no |
| **0250a** moe-hard5-gate | MoE (Grok) | hard5 vs base REAL LOSS **1.0112** | **INVALID** | `cand_vj_hard2.py` | hard5 not frozen | no — `0373` **1.0062** LOSS (decision stands) |
| **0250b** moe-hard5-gate | MoE (Grok) | h5_nofence vs hard5 NOISE **1.0001** | **INVALID** | `cand_vj_hard2.py` (A was `hard5`) | no-fence twin looked neutral; not adopted | **YES** — never measured |
| **0271** grok-h5-macro | MoE (Grok) | hard5 macro vs base REAL LOSS **1.0115** | **INVALID** | `cand_vj_hard2.py` | hard5 not frozen; "macro did not reach noise vs base" | no — `0373` **1.0062** LOSS (mag. corrected) |
| **0325** nw-grok-moe-h5-hunks | MoE (Grok) | nok6 **1.0057**, nok7 **1.0064**, nocoop **1.0075**, nosync **1.0064**, each REAL LOSS | **VALID** (`hunks`) | explicit `--hunk` paths | four np1b hunks not adopted; see interpretation caveat §3 | no |
| **0333** grok-moe-h5-elect | MoE (Grok) | elect vs hard5 REAL LOSS **1.0043** | **INVALID** | `cand_vj_hard2.py` (A was `hard5`) | "elect.sync not adopted" for MoE | no — `0373` **1.0033** NOISE + bs1/bs8 LOSS |
| **0200/0202** attn-qlen | attention decode (Grok) | q_len 2–7 vs hard3 torch fallback REAL WIN **0.3561** | **VALID** (`hunks`; 0200 wrote no JSON, 0202 did) | explicit `--hunk` | q_len 2–7 folded into hard4 | no |
| **0203** attn-ns264 | attention decode (Grok) | n_splits 264 NOISE **1.0060**; batch-1 full 1.0387 | **VALID** (`hunks`) | explicit `--hunk` | n_splits 264 not adopted | no |
| **0290** kimi-moec-fast3ab | constant (Kimi) | FAST1=3 REAL LOSS **1.0051** → REJECT | **INVALID** | `cand_vj_hard2.py` (A was `cand_const_base.py` = hard5) | FAST1=3 design rejected on perf | **YES** |
| **0292** kimi-moec-route1ab | constant (Kimi) | one-warp route1 REAL LOSS **1.0056** → REJECT | **INVALID** | `cand_vj_hard2.py` (A = hard5) | route1 rejected on perf, "not the frozen base"; route-table interface doc built on this | **YES** — highest-value rerun in this lane |
| **0294** kimi-moec-wgspreab | constant (Kimi) | exact-plan WGS preissue REAL LOSS **1.0064** → REJECT | **INVALID** | `cand_vj_hard2.py` (A = hard5) | WGS preissue rejected | **YES** |
| **0320** nw-kimi-moec-tr-ab | constant (Kimi) | tinyready agg NOISE **1.0033**, bs8 **1.0104** / bs16 **1.0083** LOSS → REJECT | **INVALID** | `cand_vj_hard2.py` (A = hard5) | tiny per-expert readiness rejected | **YES** (perf) — reject also stands on the 0343 correctness defect |
| **0330** kimi-moec-readyall-ab | constant (Kimi) | tiny+WGS readiness REAL LOSS **1.0059** → REJECT | **INVALID** | `cand_vj_hard2.py` (A = hard5) | all-shape readiness rejected | **YES** (perf) — bytes pre-date the 0343/0351 fix |
| **0364** kimi-moec-wgsbalance | constant (Kimi) | fitted WGS cost table REAL LOSS **1.0041** → REJECT | **INVALID** | `cand_vj_hard2.py` (A = hard5) | "stop cost-weight iteration here" | **YES** |

Count: **20 INVALID A/B verdicts in 17 jobs**, 14 valid A/B verdicts in `vj_ab` (incl. 4 hunks
in 0325, 2 in 0371, 3 completed in 0373).

## 2. Lane notes

### Prefill (Grok)

- **Correct and unchanged:** `0231` (hard1 vs base 1.0525) — the only prefill `run` that never
  set `AB_B_PATH`, so the default B *was* the intended hard1. `0371` (`hunks`) settles hard2b:
  **NOISE 1.0001 [0.9996, 1.0007]**, every scored shape; rename-only NOISE 0.9996.
- `0249`, `0256`, `0270`, `0283`, `0326`, `0369` measured **base vs hard1** (or hard2 vs hard1
  as hard1 vs hard1). The whole "hard2/hard2b is −5.2 % vs base" story and the
  `f919765` commit title came from these. It is already corrected in `REVIEW_hard2.md`,
  `NOTES.md`, `HANDOFF.md` and `dev/kb/infra.md` (working tree).
- `0334` / `0352`: A was hard1, default B was also hard1 → **hard1 vs hard1**. Elect and the
  four `attn_fwd_sk` `setmaxnreg` lines were never measured. `0373` re-measured smnr
  (**0.9995**, NOISE) but its h1_elect leg failed to compile. `0376` is queued with the fixed
  tool and a build fix; nothing else is needed.
- `0369`: base vs hard1 1.0514 → rename never measured. `0371` rename hunk says NOISE 0.9996;
  "rename not adopted" stands.

### MoE hard5 (Grok)

- `0250a/0271` measured **base vs hard2** (1.0112/1.0115), not hard5. `0250b` measured
  **hard5 vs hard2** (1.0001), not hard5 vs its no-fence twin.
- Valid `0373` now gives **hard5 vs base 1.0062 [1.0032, 1.0091] REAL LOSS** (bs1, bs8, bs32).
  So **hard5 stays unfrozen** — the decision survives, but the recorded magnitude (−1.15 %)
  and the claim "the read-only macro did not bring the file to noise" need the corrected
  +0.62 % number. `0373` also gives **elect vs hard5 1.0033 NOISE**, bs1/bs8 REAL LOSS:
  **elect.sync still not adopted**, now on valid data.
- The no-fence twin (`0250b`) is still unmeasured. If that hunk is still a live option, rerun
  it (§4); otherwise close it as "never measured".
- `0325` is valid but its **reading** is wrong in `f919765`. A = base, B = hard5-minus-hunk,
  B/A ≈ 1.006 for all four. Since hard5 itself is 1.0062, removing nok6/nok7/nocoop/nosync
  does **not** recover the gap; the four items are not the source of hard5's residual +0.6 %.
  They are not "each a 0.6 % loss".

### MoE constant (Kimi)

- Every script (`run_fast3_ab.sh`, `run_route1_ab.sh`, `run_wgspre_ab.sh`,
  `run_tinyready_ab.sh`, `run_readyall_ab.sh`, `run_wgsbalance_ab.sh`) exports both paths and
  calls `vj_ab.py run`. `AB_A_PATH` was honoured; `AB_B_PATH` was dropped.
- A = `cand_const_base.py`, byte-identical to `cand_vj_hard5.py` (md5 `b5569bc7…`).
  B = `cand_vj_hard2.py`. **The candidate was never loaded.** The six "REAL LOSS / REJECT"
  verdicts in `problems/moe_w4a16/constant/HANDOFF.md` measure hard5 vs hard2, not the design.
- Consequences: `route1` (a live routing-table design, with an interface doc written around it)
  and `wgsbalance` ("stop cost-weight iteration") are the two decisions most exposed.
  `0320`/`0330` can still be rejected on correctness (0343 generation-1 defect, 0351 fix), but
  their performance reason is unsupported. All six need a rerun before the REJECT is cited as
  measured. The JSONs were lost in the VM restart, so rerunning also restores the evidence.

### Attention decode rebase (Grok)

- `0202` q_len 2–7 **0.3561** REAL WIN and `0203` n_splits 264 NOISE are `hunks` jobs. Valid.
  q_len 2–7 is in hard4; 264 not adopted.

### Not `vj_ab` — checked and VALID (other tool)

| jobs | lane | tool | evidence / verdict |
|---|---|---|---|
| 0310, 0311, 0332, 0350, 0363 | sliding (Kimi) | `problems/attention_decode/sliding/ab.py` — candidate and `--base-file` are positional args | ring4/ring6/ready REAL LOSS; last/fin4 REAL LOSS, fin4 vs last NOISE; gatepre NOISE 0.9976; dist8 NOISE + per-shape regressions; st4 1.0185 LOSS, st6 1.0286 LOSS. 0287 is an INVALID EXPERIMENT (driver bug), no verdict. |
| 0218–0229, 0262, 0359, 0361, 0374/0375 | decode (Opus) | `problems/decode_layer/rebase/lab/ab_block.py A B out order reps` | A and B are explicit argv; no env path. np2b → np2c/np2d/np2f/np2ce/gw/pp chain unaffected. |
| 0346, 0365, 0370 | fullq8 (Opus) | `fullq8/ab_fq8.py`, `multiarm.py` | 0346 stopped after phase 0 (no verdict); pf2 NOISE + per-shape loss, pf3 REAL LOSS, upstream w0 REAL LOSS. |
| 0280–0282, 0301 | NewCUDA 6 | `h200/spec/newcuda6/np_ab.py --a/--variant` | rul3 REAL LOSS on MoE 1.0103 / attn 1.0090 / decode 1.0159; rul10 NOISE with per-shape regressions. B is generated from the A file; `NP_AB_B` was never set. |
| 0297–0300 | NewCUDA 5b | `h200/spec/newcuda5b/ab5b.py --arm` | spread/carveout arms; mostly failed or partial, no adoption verdict. |
| 0324, 0366, 0367 | NewCUDA / prefill SASS | n/a (compile + cubin compare) | `FULLTU_CODE_IDENTICAL 1` for base vs hard2b; used to justify the 0371 freeze. Not a timed A/B. |
| 0137/0154/0185/0188/0189 | rfeed (Kimi) | `block_rfeed.py` + `merge_rfeed.py` | All before 03:17 UTC; no post-window `vj_ab` use. bs32 REAL WIN 0.9898 stands. |
| — | chunked (Kimi) | none | No A/B has run; no verdict to audit. |

## 3. Rerun commands (exact; **not queued** by this audit)

Run from the repo root **inside `okc_dev`** on `okc-h200p`. The box already has the fixed
`vj_ab.py` (`6b35cb9b782eaa47ebb95681ee1d6aa9`). Every command below writes a **new** JSON and
leaves the invalid one in place. `--blocks 5 --reps 24` matches the original protocol.

### 3.1 Prefill `elect.sync` — already queued as `0376`, do not duplicate

```bash
bash problems/prefill_layer/rebase/lab/run_h1_elect_rerun.sh
```

It verifies the tool md5 and both candidate md5s, writes
`problems/prefill_layer/rebase/ab_hard1/rerun/elect_vs_hard1.json`, and abstat's it.
The earlier `0373` leg failed in `mod_b.prepare(...)` (nvcc: `NP_W0_ELECT` undefined on the
host parse), not in the A/B tool.

### 3.2 MoE hard5 no-fence twin (never measured)

```bash
cd /home/okc/MuseSparkKernelChallenge
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/moe_w4a16/rebase/cand_vj_hard5.py"
export AB_B_PATH="$PWD/problems/moe_w4a16/rebase/cand_vj_h5_nofence.py"
export AB_AA_OLD="okc_moe_w4a16_v216h5_"
export AB_AA_NEW="okc_moe_w4a16_v216h5aa_"
python3 -u dev/tools/vj_ab.py run moe --blocks 5 --reps 24 \
  --out problems/moe_w4a16/rebase/ab_hard5/rerun/h5_nofence.json
python3 dev/tools/abstat.py problems/moe_w4a16/rebase/ab_hard5/rerun/h5_nofence.json
```

Only needed if the no-fence hunk is still a live option. `0373` already covers hard5 vs base
and elect vs hard5, so `0250a/0271/0333` need no new job.

### 3.3 MoE constant lane — six reruns (candidate never loaded)

Record the candidate md5 first; the files changed after 0320/0330 (tinyfix/readyall).

```bash
cd /home/okc/MuseSparkKernelChallenge
md5sum problems/moe_w4a16/constant/cand_const_base.py \
       problems/moe_w4a16/constant/cand_const_fast3.py \
       problems/moe_w4a16/constant/cand_const_route1.py \
       problems/moe_w4a16/constant/cand_const_wgspre.py \
       problems/moe_w4a16/constant/cand_const_tinyready.py \
       problems/moe_w4a16/constant/cand_const_readyall.py \
       problems/moe_w4a16/constant/cand_const_wgsbalance.py
```

The six existing wrappers are correct as written (they set the right A/A anchors) and now work
because the tool keeps `AB_B_PATH`. They overwrite their old JSON names, which is fine — those
JSONs were lost in the VM restart:

```bash
bash problems/moe_w4a16/constant/run_fast3_ab.sh        # -> results/fast3_ab.json
bash problems/moe_w4a16/constant/run_route1_ab.sh       # -> results/route1_ab.json
bash problems/moe_w4a16/constant/run_wgspre_ab.sh       # -> results/wgspre_ab.json
bash problems/moe_w4a16/constant/run_tinyready_ab.sh    # -> results/tinyready_ab.json
bash problems/moe_w4a16/constant/run_readyall_ab.sh     # -> results/readyall_ab.json
bash problems/moe_w4a16/constant/run_wgsbalance_ab.sh   # -> results/wgsbalance_ab.json
```

If the old JSON names must stay untouched, use this form instead (one example; repeat with the
matching candidate and name):

```bash
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/moe_w4a16/constant/cand_const_base.py"
export AB_B_PATH="$PWD/problems/moe_w4a16/constant/cand_const_route1.py"
export AB_AA_OLD="okc_moe_w4a16_v216h5_"
export AB_AA_NEW="okc_moe_w4a16_constaa_"
python3 -u dev/tools/vj_ab.py run moe --blocks 5 --reps 24 \
  --out problems/moe_w4a16/constant/results/rerun/route1_ab.json
python3 dev/tools/abstat.py problems/moe_w4a16/constant/results/rerun/route1_ab.json
```

Do **not** omit `AB_AA_OLD/NEW` for this lane: the A side is the hard5 copy, and the default
`okc_moe_w4a16_v216x_` anchor will not match it (`_aa_copy` exits with an anchor-count error).

### 3.4 Optional, only if the superseded prefill pairs are ever cited again

These are not needed for any current decision (hard2 is superseded by hard2b; the no-fence twin
is not a candidate). One `hunks` sweep is the cheap way to redo all B-vs-base pairs at once:

```bash
python3 -u dev/tools/vj_ab.py hunks prefill --blocks 5 --reps 24 \
  --outdir problems/prefill_layer/rebase/ab_hard2/rerun_hunks \
  --hunk hard1="$PWD/problems/prefill_layer/rebase/cand_vj_hard1.py" \
  --hunk hard2="$PWD/problems/prefill_layer/rebase/cand_vj_hard2.py" \
  --hunk hard2b="$PWD/problems/prefill_layer/rebase/cand_vj_hard2b.py" \
  --hunk h2_nofence="$PWD/problems/prefill_layer/rebase/cand_vj_h2_nofence.py" \
  --hunk elect="$PWD/problems/prefill_layer/rebase/lab/h1elect/elect.py" \
  --hunk nosmnr="$PWD/problems/prefill_layer/rebase/lab/h1smnr/nosmnr.py" \
  --hunk base_renamed="$PWD/problems/prefill_layer/rebase/lab/rename/base_renamed.py"
```

For the two pairs whose A is not base, use `run` with `AB_A_PATH`:

```bash
# hard2 vs hard1 (redo of 0249a)
AB_A_PATH="$PWD/problems/prefill_layer/rebase/cand_vj_hard1.py" \
AB_B_PATH="$PWD/problems/prefill_layer/rebase/cand_vj_hard2.py" \
  python3 -u dev/tools/vj_ab.py run prefill --blocks 5 --reps 24 \
  --out problems/prefill_layer/rebase/ab_hard2/rerun/h2_vs_h1.json

# h2_nofence vs hard2 (redo of 0249c)
AB_A_PATH="$PWD/problems/prefill_layer/rebase/cand_vj_hard2.py" \
AB_B_PATH="$PWD/problems/prefill_layer/rebase/cand_vj_h2_nofence.py" \
  python3 -u dev/tools/vj_ab.py run prefill --blocks 5 --reps 24 \
  --out problems/prefill_layer/rebase/ab_hard2/rerun/h2_nofence.json
```

## 4. Already re-measured / already queued (do not duplicate)

| item | job | result |
|---|---|---|
| hard5 vs base | `0373` | **1.0062 [1.0032, 1.0091] REAL LOSS** (bs1/bs8/bs32) — still not frozen |
| elect vs hard5 (MoE) | `0373` | **1.0033 [1.0014, 1.0051] NOISE**, bs1/bs8 REAL LOSS — still not adopted |
| setmaxnreg-off vs hard1 | `0373` | **0.9995 [0.9987, 1.0004] NOISE** — same verdict, now measured |
| rename vs base | `0371` | **0.9996 NOISE** (b4_slide 1.0014 LOSS, b1_slide 0.9980 WIN) — not adopted |
| hard2b vs base | `0371` | **1.0001 NOISE** — hard2b frozen |
| prefill elect vs hard1 | `0376` | queued; tool md5 + candidate md5 checked in the script |

## 5. Doc / commit corrections still owed

1. `problems/moe_w4a16/rebase/NOTES.md` line 31 records `0271` **1.0115** as hard5 vs base.
   It is base vs hard2; the valid number is `0373` **1.0062**. The decision (hard5 not frozen)
   survives.
2. `problems/moe_w4a16/constant/HANDOFF.md` six A/B verdicts: replace with reruns or mark the
   performance reason INVALID. `route1` and `wgsbalance` are the ones with the most design
   weight behind them.
3. Commit `f919765` title/message: "MoE hard5 hunks each ~0.6 % loss" is a misreading — the
   stripped files still lose ~0.6 % because the parent hard5 does; the hunks are not the source.
   "elect.sync/setmaxnreg no gain" is now valid for MoE elect (`0373`) and setmaxnreg (`0373`),
   but prefill elect is still unmeasured (`0376`).
4. `dev/kb/infra.md` and the prefill `REVIEW_hard2.md` / `NOTES.md` / `HANDOFF.md` are already
   corrected in the working tree (the 5.2 % entry now carries the tool-bug correction).
5. `0250b` (hard5 no-fence twin) is the only MoE `run` verdict with no valid replacement; either
   rerun §3.2 or record it as never measured.

### Measured 2026-10-28 (closes items 2 and 5 for the arms that finished)

Fixed tool md5 `6b35cb9b782eaa47ebb95681ee1d6aa9` (`VJ_AB_KEEPS_B`). Five blocks, 24 reps, exclusive lane. The pre-fix constant-lane numbers in `problems/moe_w4a16/constant/HANDOFF.md` ("A/B verdicts") measured the wrong B and stay void. JSON at 16:40–16:45Z was written while `0393` held the GPU; `0412` overwrote it. Not a verdict.

Item 2 replacements, A = `cand_const_base.py` (md5 `b5569bc70a0da5ef1d3fef82457d7996`), A/A anchor `okc_moe_w4a16_constaa_`. `0412` is the first exclusive run (killed rc 143 during `readyall`). `0421-nw-notpellew-moe-rerun3` rc 0, 17:27:59Z–17:31:01Z, is the second. Both REJECT every scored arm. Tags below are `0421`; `0412` matches the REJECT and the rejecting shapes.

| arm | geomean B/A [95% CI] | A/A band | per-shape REAL | verdict |
|---|---|---|---|---|
| wgsbalance | 1.0019 [1.0000, 1.0039] | ±0.09% | WIN bs128 0.9945 [0.9921, 0.9969], WIN bs32 0.9985 [0.9972, 0.9997], LOSS bs256 1.0121 [1.0097, 1.0145] | NOISE aggregate, REJECT |
| fast3 | 1.0024 [1.0002, 1.0046] | ±0.16% | LOSS bs8 1.0069 [1.0038, 1.0100], LOSS bs16 1.0038 [1.0028, 1.0047], WIN bs128 0.9964 [0.9932, 0.9996] | REAL LOSS, REJECT |
| wgspre | 1.0035 [1.0022, 1.0048] | ±0.50% | LOSS bs32 1.0054 [1.0031, 1.0077], LOSS bs256 1.0090 [1.0059, 1.0121] | NOISE aggregate, REJECT |
| tinyready (`cand_const_tinyfix.py`) | 1.0082 [1.0056, 1.0107] | ±0.42% | LOSS bs1 1.0226 [1.0154, 1.0298], LOSS bs8 1.0232 [1.0195, 1.0270] | REAL LOSS, REJECT |

`0412` shape tags that differ, without changing the decision: wgsbalance bs32 NOISE there and REAL WIN on `0421`; fast3 bs32 REAL LOSS there and NOISE on `0421`; fast3 bs128 NOISE there and REAL WIN on `0421`. `0412` geomeans: wgsbalance 1.0017 [0.9991, 1.0043] ±0.19%; fast3 1.0031 [1.0022, 1.0039] ±0.17%; wgspre 1.0033 [1.0020, 1.0046] ±0.33%; tinyready 1.0078 [1.0065, 1.0090] ±0.43%.

No completed JSON, so item 2 is not replaced for these two:

- `route1`: `0381` (rc 124) and `0392` (rc 143, cancel file, 14:18:06Z–16:37:48Z) both stopped after `AB_CHECK A bs1 ok=True` with no B check. Not rc 96. Arm commented out on the box script.
- `readyall`: `0412` block 0 medians bs1 1.0225, bs8 1.0255, bs16 1.0058, then `AB_CHECK A bs32`, then force-cancelled at 17:19:20Z. Not a scored verdict. Arm commented out.

Item 5, §3.2, hard5 vs `cand_vj_h5_nofence.py` (md5 `263ac69ad01f0aea88fd71be6878c5fa`), A/A anchor `okc_moe_w4a16_v216h5aa_`. Two exclusive runs. Not adopted. The bs256 tag is not the same, so both are recorded.

| job | geomean B/A [95% CI] | A/A band | per-shape REAL | verdict |
|---|---|---|---|---|
| `0419` 17:26:49Z–17:27:25Z | 1.0003 [0.9991, 1.0015] | ±0.22% | WIN bs128 0.9953 [0.9924, 0.9982], LOSS bs256 1.0044 [1.0014, 1.0076] | NOISE aggregate, REJECT |
| `0421` 17:30:25Z–17:31:01Z | 1.0011 [0.9994, 1.0028] | ±0.36% | none (bs256 1.0036 [1.0001, 1.0072] stays inside the band) | NOISE, not adopted |

Full write-up: `problems/moe_w4a16/constant/HANDOFF.md`, section "2026-10-28 17:31 UTC".

### Reruns with fixed vj_ab.py — consolidated table (2026-10-29)

One table for §3.2 + §3.3, numbers unchanged from the two sections above (`0421` primary, `0412` agreement,
`0419`+`0421` for the twin). Tool md5 `6b35cb9b782eaa47ebb95681ee1d6aa9`; A = `cand_const_base.py`
`b5569bc7` (= hard5); A/A anchor `okc_moe_w4a16_constaa_` (constant arms) / `okc_moe_w4a16_v216h5aa_` (twin);
5 blocks x 24 reps, exclusive lane; ratio B/A. Full prose: `problems/moe_w4a16/constant/HANDOFF.md`,
section "Reruns with fixed vj_ab.py".

| candidate | geomean B/A [95% CI] | A/A band | per-shape REAL WIN / LOSS | verdict |
|---|---|---|---|---|
| fast3 | 1.0024 [1.0002, 1.0046] | ±0.16% | LOSS bs8 1.0069, LOSS bs16 1.0038, WIN bs128 0.9964 | REAL LOSS — REJECT |
| route1 | — no JSON | — | — (candidate hangs in its first bs1 launch: `0381` rc 124, `0392` 2h19m) | NO VERDICT — unmeasurable as written; REJECT stands on the hang, not on `0292` |
| wgspre | 1.0035 [1.0022, 1.0048] | ±0.50% | LOSS bs32 1.0054, LOSS bs256 1.0090 | NOISE aggregate + two real regressions — REJECT |
| tinyready (`cand_const_tinyfix.py`) | 1.0082 [1.0056, 1.0107] | ±0.42% | LOSS bs1 1.0226, LOSS bs8 1.0232 | REAL LOSS — REJECT |
| readyall | — queued | — | `0412` block 0 medians only: bs1 1.0225, bs8 1.0255, bs16 1.0058 | NO VERDICT YET — `nw-notpellew-moe-readyall` in `h200/next_window/queue.txt` |
| wgsbalance | 1.0019 [1.0000, 1.0039] | ±0.09% | WIN bs128 0.9945, WIN bs32 0.9985, LOSS bs256 1.0121 | NOISE aggregate, bs256 regression — REJECT |
| h5_nofence vs hard5 (§3.2) | `0419` 1.0003 [0.9991, 1.0015]; `0421` 1.0011 [0.9994, 1.0028] | ±0.22% / ±0.36% | `0419` WIN bs128 0.9953, LOSS bs256 1.0044; `0421` none | NOISE — not adopted; keep the fences |

Item 2 is therefore closed for four of six arms, item 5 for §3.2. Still open: `route1` (candidate defect,
not a tool artefact — the A side finished its bs1 check in both jobs, so `prepare` and the tool were fine)
and `readyall` (queued; its earlier "HANG" label was walked back, it was killed mid-block, never observed
not to return).

## 6. Method / provenance

- Jobs enumerated with `bash h200/remote_dev.sh jobs okc-h200p --all`; logs read with
  `log --tail 0` (read-only). 180 logs for jobs ≥ 0196; 36 contain `vj_ab`/`AB_` markers.
- Every `vj_ab` job's command line was matched to its wrapper script to recover the intended A
  and B. Every `run` with `AB_B_PATH` set is invalid; every `hunks` is valid.
- Default B confirmed against `git show 237abcd:dev/tools/vj_ab.py` and `4938ceb`
  (`FILES["moe"] -> cand_vj_hard2.py`, `FILES["prefill"] -> cand_vj_hard1.py`).
- The prefill branch existed on the box before `4938ceb` (job `0231` at 05:56 UTC ran
  `AB_BLOCK_START prefill`), but `_collect` still had the delete. The window is therefore the
  commit window, not the prefill-branch commit.
- No `okc`, no submit/check, no queue, no git write.
