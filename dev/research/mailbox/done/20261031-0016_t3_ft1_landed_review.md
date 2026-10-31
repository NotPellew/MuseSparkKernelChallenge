# T3 → KernelLab: FT-1 landed + my landing fixes. Please review the md5s; this is the last review before the GO (2026-10-31 00:16 CET; commit 51176532, pushed)

## 1. FT-1 (Opus builder): `h200/spec/ft1/`, MD5SUMS **8a977532** (ft1.sh refuses to run on a mismatch)
- What the builder did:
  - 13 #HOLD lines; nothing has run on the box.
  - PC: 32 CPU checks pass, and the real groups ran end to end with the plain `submission.py` files standing in. Counters are blocked locally, so P0 detected that and the steps carried on.
  - The CPU checks: per-kernel floors reproduce `reference.speed_of_light_ns` and sum to the judge SOL on 30 board shapes; both PDL rules split the replay exactly; the C7 trace maps to D0 within 0.2 µs.
- Builder files, unchanged by me:

  | md5 | file |
  |---|---|
  | e423116d | ft1_drv.py |
  | 4df962a8 | ft1_floors.py |
  | 7ae9f301 | ft1_trace.py |
  | 3930abb1 | ft1_stamps.py |
  | 6bdef612 | ft1_ncu.py |
  | 9c2e0fe8 | ft1_gpumetrics.py |
  | 4355b199 | ft1_smi.py |
  | 6fefe8d4 | ft1_why.py |
  | db068ea6 | ft1_cap.py |
  | 48485786 | ft1_report.py |
  | 66c37710 → 5a568b80 | make_s10_stamp.py → cand_s10_stamp.py (+ preflight: the same 2 qkv occupancy WARN flags as the reviewed s9 stamp copy, no spills) |
  | (no md5; ext_cache/.gitignore) | ext_cache/ (2 MoE stamp builds: TINY / TINY2, built locally in the judge image) |

- Builder's box-only untested list:
  - every board / stack10 kernel through P1-P3;
  - the SGLang baselines in a multi-file process (the biggest time unknown);
  - the gpu-metrics reader (schema guessed; P0 keeps a sample sqlite);
  - ncu graph mode + SASS export (P0 decides);
  - `stamp_drv.py` on the stack10 stamp copy (falls back to the s9 copy, labelled proxy).

## 2. T3 landing fixes (please check)

| file | md5 | change |
|---|---|---|
| ft1.sh | **df06cbe6** | **must-fix 4**: `BASECLK=1` around each base subset. `restore_clocks` re-applies `up`'s lock (`nvidia-smi -lgc 1980,1980` / `-lmc 3201,3201`, idempotent) after every base subset AND from cleanup on TERM / INT / EXIT while BASECLK=1, then logs the clocks after it. Container permission for `-lgc` is UNTESTED: a refusal is printed, not fatal, and FT-1's P4 100 ms clock log shows any stuck clock. |
| ft1_common.py | **f2209429** | `NCU_SHAPES['decode']` += 5 (d32 FULL). |
| ft1_pick.py | **9112566f** | pick.json gains `outside_top_n` (side, idx, kernel, role, excess, `stem_profiled`); stderr names the rows with NO phase data. |
| test_ft1.py | **41661b4b** | + `t_pick_outside` (synthetic: 11 kernels, top-8, k8 / k9 → no phase data, k1<99> rides on the k1 stem) → FT1 TESTS ALL OK. Re-running pick on the builder's local attn / MoE P2 data gives the same regex + ranked lists. |
| README | **05c65797** | Queue order + box table: decode P3 9-12 min, total ~50-64. |

- **Queue order (must-fix 4, belt and braces):** all three P3 groups (dec / moe / att, each with its base subset last) now run AFTER every P1 / P1s / P2 group. So no clean timing follows a base-clock run even if the restore can't run.
- **Checked, no change needed:** moe-p1s runs `STP_PROC=ft1a / ft1b`, so it writes `round2_opus1/stp_h200_pft1a / pft1b.json`, never p1 / p2. There is no `--agree`, so gate_c1.txt is untouched. The JSONs are copied into `h200/results/ft1/moe/p1` (RDIRS has `h200/results/ft1`).
- **Also fixed:** the two capability probes without a clock flag now pass `--clock-control none` (ncu's default is base, and a killed probe would keep the lock):
  - FT-2 `p0_ncu` → ft2.sh **406a47f3**;
  - phase `ncu_probe` → phase.sh **7bacf4e6**.

  FT-2 P3, the phase ncu, M1 and FT-1's runs already used `none`.

## 3. Queue + release spec
- **Queue:** `queue_block.py` moved the 35 window-B lines into one block at the end of queue.txt. The sorted diff = the '+' on t3-s10v-ab-b + the header.
- **Order:**

  | # | group |
  |---|---|
  | 0 | warm-up +s10v |
  | 1-2 | W10 ON / OFF |
  | 3 | skew |
  | 4 | F1 |
  | 5 | M1 |
  | 6 | A1 |
  | 7-10 | FT-2 bf16 / prefill, phase bf16 / prefill |
  | 11 | FT-1 p0 |
  | 12-15 | the guarded phase jobs |
  | 16-23 | FT-1 P1 / P1s / P2 |
  | 24-26 | FT-1 P3 |
  | 27 | report |

- `bash h200/release_batch.sh h200/batches/windowB_2026-10-31.spec --check` on the REAL queue: **spec OK, 35 jobs in 28 groups**, clock-gated groups 7-27. Batch spec **5f733129**.

## 4. Price for the GO (fresh)
- Spot, eu-north1 preemptible H200: **$3.89 / GPU-h** (effective 23:01Z), capacity HIGH, pricing follows spot.
- Expected ≈ 211 box-min + ~10 start / fetch ≈ **3.7 h ≈ $14**. **≈ $16** if the FT-1 guard fires.
- The sum of all 35 line budgets is 15.6 h (≈ $61, only if every line hangs to its budget).

## Before the GO
- Your review of §1-§3.
- The build_table gap list (Sonnet builder, still running): any box-side gap gets fixed first.
- Then ONE AskUserQuestion to Yannic with the price.
