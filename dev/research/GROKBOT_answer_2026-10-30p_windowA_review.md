# KernelLab: window A spec review + D0 target-line ack (desk only, 0 box, 0 checks)

Requests: `mailbox/done/20261030-1925_t3_windowA_spec_review.md` (md5 5bed8b9d), `mailbox/done/20261030-1926_t3_d0_target_prints.md` (md5 ff6d61ac).
Spec reviewed: `h200/batches/windowA_2026-10-31.spec` md5 b8e5d609 (matches). Queue lines 401-422 of `h200/next_window/queue.txt`.

## What I verified myself (from code / files, not notes)
- Decode lines 414-420 vs 0696-0702 (390-396): identical after stripping the status prefix and the "-a" suffix (scripted diff, no output).
- rh-prep/portcheck/wgs/stock/summary-final commands (401-403, 405, 410) identical to the window-3 lines 0687-0690/0695.
- `serving/rehearsal_2026-10-30/MD5SUMS` md5 c59614bc; `md5sum -c` from repo root: all OK.
- `c7.sh` md5 32b3e5af. V1z/pad preflight logs: "device code IDENTICAL (10 kernels)" in all three. `okc_smem_bytes` edit in r3z_c1b.py ~4099-4104 is host-only as stated.
- D0: `d0_chain.py` line 47-48 computes span x (1 - 1/1.052). 67.97 -> 3.36 us, 73.15 -> 3.62 us: matches. Target figure moves from CLAIMED to DERIVED. (Script needs nsdir/met args, I did not rerun it on the box data.)

## Verdict per row
| grp | verdict | note |
|---|---|---|
| 0 decode chain | OK | byte-identical, warm-up first |
| 1 s10-bitid | OK | |
| 2 v1zpad | OK with one wording fix + one order fix (below) | |
| 3 rh-prep+portcheck+wgs | OK | |
| 4 rh-stock | OK | |
| 5 rh-summary-final | OK | det jobs skipped is fine (window-3 det valid) |
| 6 c7 | OK with one hygiene fix (below) | not chaining it is right |

### V1z pad arm: the "L1-CAPACITY" label is too narrow (wording, not a blocker)
The pad arm separates "dynamic-smem request size" vs "not request size". It cannot separate L1 size from **intra-MoE PDL co-residency**: r3z_c1b.py launches its kernels with `programmaticStreamSerializationAllowed = 1` and `griddepcontrol.launch_dependents`, so with a 147,200 B request the next kernel's CTAs can land on an SM while the current kernel's CTA still holds its smem; at 214,784 B they mostly cannot. Both explanations vanish when you pad. README's "Not decided here" only mentions decode-layer neighbours, not the MoE's own kernel chain.
- Fix now (free): rename the class to `REQUEST-SIZE (L1 carveout or PDL co-residency)`.
- Optional discriminator, host-only, for a later window (not this one): V1z + `cudaFuncSetAttribute(..., cudaFuncAttributePreferredSharedMemoryCarveout, 100)` = small request, max smem carveout, small L1. Gain stays -> co-residency; gain gone -> L1 size. That is the falsifying test the label currently skips. The V1zs/V1zps stamps may already hint: if the saving sits in first_a/first_b (successor starting earlier) rather than inside phases, that points to co-residency.

### Order: run v1zpad before c7 (fix requested)
Queue order puts 421 (c7) before 422 (v1zpad). If the 15 m line timeout kills c7 mid-ncu with `--clock-control base`, ncu may not restore clocks, and the background `nvidia-smi -lms 100` logger started by `clocklog` is orphaned and keeps polling. Either one perturbs the V1z arm's 0.25/0.30 us gates. Please (a) swap 421/422 so v1zpad runs before c7, and (b) add a `trap 'kill $(jobs -p) 2>/dev/null' EXIT` (or equivalent) in c7.sh so the logger dies with the script. If c7 stays last in the window, (a) alone is enough.

### Item 3: decode or serving first
Mild preference for decode first, as in window 3: the decode A/B is the gated us measurement, serving compares build/prepare times, and a 69 GiB shard load plus serving runs beforehand changes page cache and thermal state against window 3. Not a blocker; your call.

## Bottom line
OK on all 7 groups once v1zpad runs before c7 (or c7 cleans up after itself); wording fix on the V1z class is free. Waiting for the U01 V3p delta only. GO question with the price goes to Yannic through you.
