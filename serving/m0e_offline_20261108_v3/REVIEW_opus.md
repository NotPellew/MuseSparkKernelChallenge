FIX FIRST

# Independent Opus 5.5 re-check: M0e offline v3 H200 packet

**Review time:** MEASURED `2026-11-08 13:10:23 UTC` (`date -u` immediately before writing).

**Scope.** This reviews the sealed bytes of `serving/m0e_offline_20261108_v3/` and the v2 → v3 diff. It is not a serving-stage verdict and not a patch-quality verdict. The builder is Sol; this is the cross-vendor check.

**What was not used:** no GPU (every run had `CUDA_VISIBLE_DEVICES=` empty), VM, vmctl, okc, Docker, network, weight fetch, git mutation or messages to other threads.

**How it ran.** Every script ran on copies of the packets and their pinned inputs, in two managed sessions:

- `20261108T122931-m0e-offline-v3-opus-review-0d5c04f28905`
- `20261108T124651-m0e-offline-v3-opus-suites-1360a150a120`

My scripts and outputs are under `artifacts/opus/` in each session (`/home/yannic/.local/state/dev-job/jobs/<id>/artifacts/opus/`). Only this file was added to the packet.

**A note on my own part in this.** The v3 construction is exactly the variant the v2 Opus review proposed (`cand_pos_gate_upper_half_hot_scales`, `REVIEW_opus_v2.md`, fix step 1). That review checked only that every answer is nonzero. It did not check that a nonzero answer still depends on the decoded magnitudes. Finding 1 below is the cost of that omission.

## Blocking findings

### 1. In the SC6 family every known answer is the constant ±8.0, so decode-ka can no longer see any magnitude decode error there

**Where:**

- construction: `qualify_offline.py:118-126` moves the hot scale bytes into the upper half of each family's range. For SC6 that is bytes 95..126, i.e. scale values 30..448;
- inputs: `qualify_offline.py:146` (one-hot magnitude 256) and `:149` (route weight 0.125);
- the norm that erases magnitude: `serving/m0_20261103/box/m0_box.py:780-782`. The weight-first post-expert norm is applied per route: `z = y*eff; z = z*rsqrt(mean(z^2) + 1e-8)`;
- scorer: `summary.py:105` (`nz == t`, `diff == 0`);
- claims: `REPORT.md:1` ("nonvacuous answers"), `PREREG.md:32`.

**Mechanism.** Each token's route output has exactly one nonzero element `z`. The norm turns it into `z / sqrt(z^2/4096 + 1e-8)`. Once `|z|` is above about 0.1, that rounds to exactly `±sqrt(4096) = ±64` in BF16. After the route weight the answer is `±8.0`, whatever `|z|` is. The gain `eff` cancels as well. In v3 SC6 the smallest `|z|` is 52, so every SC6 token sits deep in that regime. Its answer carries only the sign and the position of the product.

**MEASURED, CPU, on the producer's own construction (no replica).**
Script: `sc6_fullref_crosscheck.py`. Outputs: `sc6_fullref_T32.json`, `sc6_fullref_T64.json` (session `…0d5c04f28905`).
Method: the v3 `synthetic_layer` and `configure_decode_ka` are taken from the sealed source via AST. The whole pinned `m0_box.ref_reference(..., torch.float64, stock_first=True)` (md5 `65a867d7…`, the PINS value) is rerun after each mutation of the layer tensors.

| v3 SC6 | T32 | T64 |
|---|---|---|
| distinct answer values | {-8.0, +8.0} | {-8.0, +8.0} |
| tokens changed by down global scale ×2 | 0/32 | 0/64 |
| tokens changed by the hot gate scale byte one E4M3 step off | 0/32 | 0/64 |
| tokens changed by the hot down scale byte one E4M3 step off | 0/32 | 0/64 |
| tokens changed when every scale comes from the next expert | 0/32 | 0/64 |

**MEASURED, full mutant matrix.**
Script: `ka_fast_sensitivity.py`. Output: `ka_fast_sensitivity2.json` (session `…1360a150a120`).
Method: an exact scalar replica of the one-product chain, built only from the pinned module's own helpers. It equals the pinned reference **bit for bit on every element of all 12 (version, family, T) cases**. It matches the producer's tensors (AST) and an independent hand replication. Then 16 to 18 mutants per case:

| family, T | v2: zero / saturated ±8 / magnitude-sensitive tokens | v3: zero / saturated ±8 / magnitude-sensitive tokens |
|---|---|---|
| lut 32 / 64 | 3/0/29, 6/0/58 | 0/0/32, 0/0/64 |
| prmt 32 / 64 | 2/0/30, 3/0/61 | 0/0/32, 0/0/64 |
| **prmt_sc6 32 / 64** | 10/19/8, 20/36/16 | **0/32/0, 0/64/0** |

In v3 SC6, **every** one of the following changes **0 of 96 tokens**:

- ×2 before the norm;
- the up rows using the up global column (the "distinct gate/up global scales" property) or the gate rows using it;
- the gate, up or down block-scale byte one step off;
- the gate, up or down scale read from the next block;
- an FP4 magnitude one step off on gate, up or down;
- the norm gain one BF16 step off;
- the wrong expert's scales;
- an SC6 6-bit field read without its top bit (gate or down).

Only the gate and up sign flips are seen (96/96).

**Consequence.** The SC6 case cannot see any error smaller than a factor of about 500 (52 / 0.1) in its scale, global-scale or FP4 decoding, scale layout or expert selection. It sees only a missing product, a wrong position, a wrong sign or a nonfinite value. So for SC6 it fails the goal decode-ka exists for: "a GPU misreading of a layout the inverse proves lossless" (`serving/m0e_20261105_v4/DESIGN_m0e_selftest.md:127`).

This is a regression against v2. v2 SC6 had 24 magnitude-sensitive tokens. Byte coverage drops from 6 nonvacuous byte values per role to 0 (`ka_byte_coverage.log`). The family is the one the v2 review called the most used by real weights (CLAIMED there).

The new `nz == t` rule cannot see this, because ±8 is nonzero. LUT and PRMT are fine: every v3 token there detects nearly every mutant.

**Reproduction.**

```
python -I sc6_fullref_crosscheck.py --repo <copy> --family prmt_sc6 --T 32 --out x.json
```

This shows `answer_values [-8.0, 8.0]` and all four counts 0.

**Smallest fix (MEASURED to work on CPU).** In `check_decode_ka`, use a one-hot magnitude of 2^-4 instead of 256 for `prmt_sc6` only. Keep LUT and PRMT at 256, and keep every comparator and bound.

With x = 2^-4 the full pinned reference gives:

- exactly one nonzero element per token;
- 31 distinct answers at T32 (`sc6_fullref_x2m4_T32.json`, `_T64.json`);
- all four full-reference mutants above detected on 32/32 and 64/64 tokens;
- in the replica, all eight standard mutants (×2, up global column, gate/up/down byte, gate/up/down FP4) on 32/32 and 64/64 tokens (`ka_fix_constant.log`; 2^-5 and 2^-3 leave 1 to 2 tokens out).

Add a CPU fixture beside `tests/ka_reference.py` that requires, for every family and T and every token, a changed pinned-reference answer under:

- a one-step gate, up and down scale byte;
- an up-global-column swap;
- a ×2.

It must fail first on v3: SC6 0/96. Stage 2 below folds into the same change.

### 2. Moving the hot scale bytes drops all nonvacuous coverage of the E4M3 subnormal scale bytes, which are the LUT family's own decode range

**Where:**

- `qualify_offline.py:118-126`: hot bytes below `mid` are shifted up, so LUT reads only bytes 32..63 and PRMT 36..63;
- the family predicate: `patch.diff:3884-3890`. PRMT is exact only for 0x08..0x7E, so bytes 0x01..0x07 are the reason the LUT build exists;
- the disclosure: `REPORT.md:63` says low-end bytes "are not exercised as nonzero KA products", but does not say that v2 did exercise them.

**MEASURED.** Script: `ka_byte_coverage.py`, log `ka_byte_coverage.log`. A (role, byte) pair counts as covered when some token reads that byte and its answer changes if only that byte is read one step away.

| LUT | v2 covered, bytes below 0x08 | v3 lowest covered byte |
|---|---|---|
| gate | 1, 2, 4, 5, 7 | 32 |
| up | 4, 6 | 33 |
| down | 6 | 32 |

PRMT loses its bytes 8..35 the same way. No family in v3 reads a subnormal scale byte with a product. A defect in the subnormal branch of the device scale decode (exponent field 0, m × 2^-9) therefore passes decode-ka in every family. The brief asked whether reachable bytes lose coverage because they moved: they do.

**Smallest fix (MEASURED to work on CPU).**

- Drop the upper-half move at `:118-126`. Keep only the endpoint writes to block 255.
- Keep positive gate codes.
- Give each token its own power-of-two one-hot magnitude 2^k. Choose it deterministically on CPU from the pinned reference, so that the token's answer is nonzero and reacts to the mutants above.

Result (`ka_fix_fullrange.py` / `.log`):

- all 288 tokens have exactly one nonzero element;
- all 288 detect all eight mutants;
- bit-exact against the pinned reference;
- LUT subnormal bytes are covered again: gate 1..7, up 4..6, down 1, 3, 6, 7.

This also fixes finding 1.

**Caveat (CLAIMED):** the chosen k reached 2^19 for LUT tokens with subnormal scales. The builder should bound x to what the kernel contract and realistic activations allow. One alternative is to pair a subnormal byte on one role with high bytes on the other two. I did not measure that. If x stays bounded, the same fixture must still show which bytes below 0x08 are covered.

## The requested checks

1. **Construction, rebuilt on CPU and fed to the packet's own independent reference (MEASURED).**
   - The packet's `tests/ka_reference.py`, run on copies, gives v3 0/288 zero tokens, rc 0, and v2 44/288, rc 1. Per-case counts and producer SHA256 equal Sol's receipts.
   - My hand replication equals the producer's tensors in all six (version, family) cases.
   - Every token is nonzero in lut, prmt and prmt_sc6 at T32 and T64. In v3 the smallest |GEMM2 accumulator| is at least 35.8× the flush threshold 2^-15, so there is a wide CPU/GPU margin.
   - **Exactly one product per GEMM output:** yes. Every code row of every expert has exactly one nonzero nibble, at column row % 4096 (`ka_products.log`). Each token's GEMM1 hot rows are exactly {c, 4096+c} and its GEMM2 hot row is c.
   - **What decode-ka is meant to prove:**
     - **Both builds:** kept (T32 small, T64 main, `summary.py:105` with `launch_path`).
     - **Distinct gate/up global scales:** still distinct (`qualify_offline.py:20`). Visible on 32/32 and 64/64 tokens in LUT and PRMT, but on **0** in SC6 (finding 1).
     - **Scale-family coverage:** family selection still works. Measured tensor min/max equal the endpoints: lut [1,63], prmt [8,63], sc6 [64,126]. The endpoint bytes sit at [0,0,255] and [0,1,255] in both tensors. But SC6 magnitudes are invisible (finding 1), and the low half of every range is no longer read (finding 2).
     - Negative gate SiLU is no longer exercised in any family (note N-b).
2. **"Exactly T nonzero per row" (`summary.py:105`).**
   - **It cannot reject a correct kernel.** Because `diff == 0` is also required, a passing output equals the reference bit for bit. The reference's non-hot elements are +0 by construction: `index_add_` onto a +0 buffer turns -0 into +0 (MEASURED: the replica only matched after modelling exactly that).
   - **-0:** `got != 0` treats -0 as zero. A stray -0 already fails `diff == 0`. A -0 answer at a hot element cannot occur in v3, where no answer is zero.
   - **It can still accept a vacuous output:** the saturated ±8 answers (finding 1). The rule tests nonzero, not magnitude dependence.
   - Sol's four scorer fixtures pass on v3 and three of them fail on v2 (MEASURED).
3. **N1 and N5 (MEASURED by code reading and fixture runs).**
   - **N1, fuse (`box/operator/emergency_stop.py:13-33`).** A failed restore is logged and fetch, stop and status still run. Log writes are best effort and cannot stop the loop. The order date → fetch → stop → status and the S+1800 clip are unchanged (`bounded.py` and `stop_plan.py` byte-identical to v2).
   - **N1, session (`session.py:139-186`).** A restore failure is caught and logged. The stop sequence still runs. `CLEANUP_COMPLETE` and the fuse disarm now also require `hold_restored`. On STOPPED without a verified restore, the fuse stays armed and fires a second restore, fetch and stop at S+1680. vmctl stop on a stopped VM only calls the provider's stop (`h200/vmctl.sh:70-72`). A signal during the restore is now caught there instead of skipping the stop.
   - No new fail-open and no new command past S+1800: the added `mark`/`event` calls use the same budget-clipped `date`.
   - Residual, pre-existing: N-e.
   - **N5 (`session.py:77,81`).** `.tmp` is skipped before `is_file()`/`stat()`, so a vanishing temp file cannot raise. Symlinks, including `.tmp` symlinks, are still refused. Durable non-metadata suffixes and files over 200 MB are still refused. The rsync filter never transfers `.tmp` (`:79`, `fuse_fetch.sh:9,19`), so the safety skip opens no transfer path.
     - A file literally named `.tmp` has an empty Python suffix and is refused (fail-safe).
     - The final inventory's `find ! -name '*.tmp'` matches the transfer filter.
   - Fail-first (MEASURED): round3 on v2 passes 1/6 (3 FAIL with PASS≠FAIL; 2 ERROR with PermissionError injected), on v3 6/6. Transient on v2 passes 2/4 (2 ERROR, SAFETY_REFUSED), on v3 4/4.
4. **Other behaviour changes in the diff.**
   - Runtime paths v2 → v3 in `session.py:150,269`, `detached.sh`, `run_offline.sh`, `prepare_operator.py`. `seal.py` and `audit_packet.py` pin v2 and exclude `DECISIONS.log`.
   - `fixtures.py` valid count 10 → t, as stated.
   - `fix_round.py` and `ka_index.py` now search the whole module for the assignment, needed because the construction moved into `configure_decode_ka`.
   - No v2 path remains in runtime code (grep).
   - `idle_guard.sh`, `bounded.py`, `stop_plan.py`, `fuse_fetch.sh`, `host_memory.sh`, `remote_preflight.sh`, `watchdog.py`, `plan.py`, `real_items.py`, `fetch_plan.json`, `make_overlay.py` and `patch.diff` are byte-identical to v2.
   - One change is unexplained: `xargs -r` (N-c).
5. **Deadlines, one start, price, fetch-before-stop (MEASURED by diff and reading).**
   - The start block (v3 `session.py:214-265`) is identical to v2.
   - One `must('start')` (`:251`).
   - The price gate is `v.is_finite() and 0 <= v < 3` with USD and GPU hour (`:235`). Refused at 3, NaN, ∞, negative, wrong unit or currency.
   - Fetch precedes restore and stop in cleanup (`:142-146`) and in the fuse (`emergency_stop.py:23-26`).
   - Deadline constants are unchanged (`stop_plan.py` identical; `BOX_HARD_END` 1380, `RECOVERY_END` 1500, `FUSE_AT` 1680, `CONFIRM_END` 1800).
   - The deadline fixtures pass 9/9, including the S+1795..1801 cleanup sweeps.
   - The fixes in findings 1 and 2 are CPU-side construction changes and do not touch the budget.
6. **Fixtures, seals, device proof (MEASURED).**
   - All packet suites on a copy: 25 + 5 + 3 + 6 + 7 + 9 + 12 + 6 + 4 = **77/77**. Schema sweep **1100/1100**. Reference fixture 6/6.
   - Fail-first on v2 as in item 3.
   - **Seals:**
     - v3: PREREG `7e3cc817…`, PINS `44fbf4db…`, MD5SUMS `0c1d7bcb…`, patch `6afbe2f6…`. **57/57** PINS rows verify from the root and **117/117** MD5SUMS rows from inside. The only files outside MD5SUMS are `MD5SUMS`, `SEAL.json` and `DECISIONS.log`.
     - v1 and v2: SEAL.json values match, and PINS and MD5SUMS verify.
   - **Device proof:**
     - The 11 `muse_spark_wgs/` files extracted from v3's `patch.diff` match `tree_m0e.md5` (11/11).
     - The pinned v4 `prove_device_code.py` gives **IDENTICAL** (`device_code_proof_opus_v3.json`).
     - This proves identity of source and build inputs, not of SASS.

## Notes (not blocking)

- **N-a. The recorded scale endpoints are the producer's constants, not read back from the tensor** (`qualify_offline.py:155`: `scale_min=s_lo, scale_max=s_hi`). So `summary.py:108-109` checks an echo. The family defines and the `sc6` flag do derive from the real tensors. I measured the real min/max equal to the endpoints on CPU. Recording `int(b.min())`/`int(b.max())` would make the check real.
- **N-b. Negative gates were dropped in every family, but only SC6 underflowed.** v2's LUT and PRMT zero tokens came from flushing, not from SiLU. The kernel's SiLU on negative arguments is no longer in decode-ka. It is covered only by the Gaussian checks. With per-token input magnitudes, negative gates could be restored in LUT and PRMT.
- **N-c. `xargs -r` was added to the final SHA256 inventory (`session.py:81`) and is not mentioned in REPORT.** It is benign: without it an empty inventory would hash stdin and record a bogus `-` entry. It is still an unexplained change.
- **N-d. Cosmetic.**
  - `session.py:182-186` prints "fuse remains armed" also when the failure happened before the fuse was armed.
  - The comment at `:188` ("HOLD_START is restored") is wrong when the restore failed.
- **N-e. The session's own stop path still depends on writes to the ops directory** (pre-existing). `mark('cleanup.started')` (`:140`), `event(...)` inside the except at `:146`, and `cmd`'s stdout/stderr writes (`:150`) can raise and skip the session's stop sequence. Since v3 the fuse no longer shares that dependency, so both paths no longer fail together. Cheap hardening: the same best-effort wrapping v3 gave the fuse.
- **N-f. REPORT's title "nonvacuous answers" overstates.** Nonzero is not nonvacuous (finding 1).
- **Retained, as stated by REPORT:** N2 (`bounded.py:24`, unbounded `communicate()` after `killpg`), N3 (idle guard OWNER read-back), N4 (`1e999` literal), N6 (a malformed row hides a same-check FAIL). The code is byte-identical to v2. I did not re-measure.
- **Preconditions, not defects.**
  - `owner_go` and `numerics_only_confirmed` default to false.
  - `DECISIONS.log` lies outside the seal by design.
  - RUN_TEMPLATE item 14 (KernelLab review) and the hour spacing from the main job remain operator gates.

## Not verified

- Any H200 output, timing or memory peak. Whether the kernel really reproduces the reference bits.
- My mutants emulate decode errors on the reference. They show what the bit comparison can and cannot see. They do not run the kernel.
- CPU-vs-GPU equality of the FP64 reference (CLAIMED: zero decisions have ≥35× margin in v3; with x = 2^-4 in SC6 some answers are as small as 0.0019 and I did not measure their margin).
- Whether a one-hot magnitude of 2^19 (the finding 2 variant) stays inside the kernel's numeric contract.
- Real SSH, systemd timer firing, provider stop latency, transport of `.tmp`-bearing result trees.
- The 20 GPU-min estimate remains CLAIMED.
- I did not review the patch's kernel code.
