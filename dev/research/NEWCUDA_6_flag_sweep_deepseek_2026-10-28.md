# NEWCUDA_6 — compiler/assembler flag sweep for the judge's CUDA 13.0 toolchain

Team NotPellew, 2026-10-28. DeepSeek sub-agent report. Scope: options we can set **from inside our own files**
(`extra_cuda_cflags` in `load_inline`), screened for SASS effect at the judge's toolchain and then measured with the
team A/B protocol. No `okc` calls, no candidate file was modified (patched copies only, `h200/spec/newcuda6/patched/`).

Judge toolchain, MEASURED (box job `0257-newcuda6-help`, CPU lane): `nvcc` release **13.0, V13.0.88** and `ptxas`
**13.0.88** inside the judge image (`lmsysorg/sglang:dev-muse-spark-open`). Local dev machine: CUDA **13.4.92**.

---

## 1. Table first — option | SASS effect | abstat verdict per problem

SASS column = MEASURED at **nvcc 13.0.88 / sm_90a**, same source, same `-D`, only the option differs
(`h200/results/spec/newcuda6/sass/*.json`, tool `h200/spec/newcuda6/np6_sass.py`, driver `screen.py`).
"changed" = kernels whose instruction count or register count moved. Instruction counts are static, not time.

| option (as passed in `extra_cuda_cflags`) | SASS effect at 13.0 (MEASURED) | MoE `moe_fused<false>` | Attention | Decode chain |
|---|---|---|---|---|
| `-Xptxas -O3` (explicit; already the default) | **none** — identical instruction and register count on every kernel | – | – | – |
| `-Xptxas --allow-expensive-optimizations=true` | **none** (already on at `-O3` per ptxas help) | – | – | – |
| `-DNDEBUG` | **none** | – | – | – |
| `-Xptxas -dlcm=cg` (global loads bypass L1) | **none** — 0/2 and 0/20 kernels changed | – | – | – |
| `-Xptxas -dlcm=ca` | **none** | – | – | – |
| `--extra-device-vectorization` (nvcc/cudafe) | **none** | – | – | – |
| `-lineinfo` **off** (moe + decode pass it today) | **none, bit-identical**: sha256 of the instruction stream `b0fb6dbf5b5d3766` with and without `-lineinfo` (13.4, MoE source) | – | – | – |
| `--split-compile=8 --threads 8` (compile-time only) | −24 instr on 1 of 2 MoE kernels (0.06 %), otherwise identical | not measured (inside noise) | – | – |
| `-Xptxas --register-usage-level=3` (=0) | **yes**: MoE hot kernel 19698→19450 instr (−248), 255→250 regs, 0 spills; attention **+1269** instr over all 20 kernels (6321→6409 on the hot one); decode's MoE source −256 | **REAL LOSS** 1.0103 [1.0074, 1.0132] (job 0280) | **REAL LOSS** 1.0090 [1.0008, 1.0173] (job 0281) | **REAL LOSS** 1.0159 [1.0144, 1.0175] (job 0282) |
| `-Xptxas --register-usage-level=8` (=10) | **yes**: MoE +104 instr and **spills appear in both kernels**; attention +8 instr on 4 kernels | **NOISE** 0.9985 [0.9973, 0.9996], below the ±0.57 % A/A band (job 0280) | **NOISE** 1.0018 [0.9998, 1.0037] (job 0281) | NOISE 1.0088 [1.0064, 1.0111], 6/12 shapes flagged LOSS (job 0282) |
| `--maxrregcount=232` / `=168` | **none** — 0/2 and 0/20 kernels changed: our `__launch_bounds__` already fixes the register count, so the flag is dead here | – | – | – |
| `-Xptxas --minnctapersm=2` | **none** — ignored for entry functions that already carry launch bounds | – | – | – |
| `-Xptxas -O2` (instead of the default -O3) | **none** — identical code | – | – | – |

A/B verdicts are from the batched box jobs (§4); they follow `dev/tools/abstat.py` (REAL WIN = the 95 % CI entirely
below 1 **and** the effect larger than the A/A band; ratio is B/A, so < 1 means B is faster).
**Net result: no flag in this sweep is adoptable.** The only one that changes code loses.

---

## 2. Toolchain diff, 13.0 vs 13.4 (step 1)

Text diff (`nvcc --help`, `ptxas --help`, both dumped in `h200/results/spec/newcuda6/help/`):

* **ptxas option inventory: 53 in 13.0, 58 in 13.4.** Added in 13.4: `--apply-controls`, `--enable-func-clone-sc`,
  `--jobserver`, `--list-arch`, `--verbose2`. **Nothing was removed.** None of the additions is a codegen lever we can
  use from the judge's 13.0 (`--apply-controls` is a controls file, and it does not exist at 13.0).
* **Every knob in this report exists in 13.0** — verified by name in `help/ptxas_names.txt`, MEASURED:
  `--allow-expensive-optimizations`, `--register-usage-level`, `--def-load-cache`, `--maxrregcount`,
  `--device-function-maxrregcount`, `--minnctapersm`, `--split-compile`, `--opt-level`, `--generate-line-info`,
  `--warn-on-spills`, `--optimize-float-atomics` (forbidden: FP-precision-changing).
* Stated defaults are identical in both versions where they are printed: `--opt-level` default **3**,
  `--register-usage-level` default **5** (BETA), `--fmad` true, `--pic` false, `-m` 64.
* `--ofast-compile` exists as an nvcc option at 13.4 but **not** in ptxas 13.0's list: not usable, and it only trades
  optimization away for compile speed, so it is not a candidate anyway.

**Defaults that did change, measured in SASS rather than in help text** (MEASURED, this machine's 13.4 vs the judge's
13.0, same source/flags, `sm_90a`, MoE `moe_fused<false>`):

| build | regs | instructions | spills |
|---|---|---|---|
| nvcc **13.0** (judge) default | 255 | 19698 | 0 |
| nvcc **13.4** default | 255 | 19608 (−90) | 0 |
| nvcc 13.0 + `--register-usage-level=3` | 250 | 19450 (−248) | 0 |

The 13.4 default is 0.46 % smaller than the 13.0 default on this kernel (−21 NOP, −21 IMAD, −9 BRA/BSSY/BSYNC, +16
PLOP3). The attention file shows only small per-kernel differences between the two compilers (13.0 vs 13.4:
6313/6321, 3388/3391, 3352/3347 instructions for its three largest kernels), no systematic direction.
**Consequence: there is no 13.0 flag that reproduces "13.4 defaults".** The only 13.0 knob that buys more than the
13.4 default on the MoE is `--register-usage-level` (19450 < 19608).

---

## 3. What was screened and how

* `h200/spec/newcuda6/np6_sass.py` — extracts the `CUDA_SRC` blob from a candidate by AST (no torch import), compiles
  it for `sm_90a` with the file's own flags (`-O3 -gencode=arch=compute_90a,code=sm_90a -lineinfo -DOKC_NS=…
  -DOKC_FNST=… -DOKC_NSF=…`), `-std=c++20`, records `ptxas -v` registers/spills/stack plus a per-kernel instruction
  histogram from `cuobjdump -sass`.
* `h200/spec/newcuda6/screen.py` — runs the variant matrix in parallel (6–10 procs) on the box's CPU lane
  (compile only, no GPU lock). Runtime 109 s for 39 builds, 75 s for the 18-build follow-up.
* Sources screened: `problems/moe_w4a16/rebase/cand_vj_hard3.py:CUDA_SRC`,
  `problems/attention_decode/rebase/cand_vj_hard3.py:CUDA_SRC`,
  `problems/decode_layer/rebase/cand_vj_np2b.py:MOE_CUDA_SRC` (needs `-DOKC_NS=3 -DOKC_FNST=4 -DOKC_NSF=3`, the same
  conditional defines its own `load_inline` call adds).
  Not screenable with this method: decode's `bfp_CUDA_SRC`/`olayer`/`sk2` sources are assembled programmatically at
  build time. They are still covered end-to-end by the decode A/B.
* `-lineinfo` on/off was additionally verified as **bit-identical device code**, not merely equal counts: sha256 of the
  instruction stream `b0fb6dbf5b5d3766` both ways (13.4, MoE source, `cuobjdump -sass` with the addresses stripped).

### 3.1 What the one live knob actually does (MEASURED, 13.0, MoE `moe_fused<false>`)

`-Xptxas --register-usage-level=3` on the MoE source: 19698 → 19450 instructions, 255 → 250 registers, **0 spills
before and after**. Opcode deltas: `IMAD` −227, `R2UR` −178, `LEA` +44, `ULEA` +36, `UIADD3` +33, `UMOV` +25,
`S2UR` +24. The MMA and memory traffic are untouched (`HMMA` 2368 → 2368, `LDS` 1274 → 1275, `STS`/`LDG`/`STG`/`BAR`
identical), so the change is purely scalar/address bookkeeping moving out of the vector datapath into the uniform
path. On the same source rules 8 and 10 go the other way: 255 registers **plus 8 bytes of spill stores/loads in both
kernels**, +104 instructions.

Attention is the opposite direction: `--register-usage-level=3` changes **all 20** `attn_kernel` instantiations,
+1269 instructions in total (hot instantiation 6321 → 6409), registers unchanged; rules 8/10 change only 4 of 20
kernels (+8 instructions). So the knob is not a win for the attention file either (and §4 measures it: it loses).

---

## 4. A/B measurements

Protocol: `h200/spec/newcuda6/np_ab.py`, a copy of the team's `dev/tools/vj_ab.py` block logic extended to the decode
problem (that shared file was left untouched). One process = one block; both variants built and prepared in the same
process; CUDA-graph replay; a 256 MB read as the L2 flush before every replay; cuda events with the empty-graph cost
subtracted; the two sides alternate which goes first every rep and the blocks alternate order. A = frozen candidate
(`cand_vj_hard3.py` / `cand_vj_np2b.py`, untouched), B = `h200/spec/newcuda6/patched/*.py`, a copy that differs only in
`extra_cuda_cflags` and the extension name. A/A = the same patched copy with **no** extra flag, so it isolates
build/placement noise. Verdict by `python3 dev/tools/abstat.py`.

Jobs (all `excl` lane, ≤20 min, one batched job per problem, queued 07:24 UTC):
`0280-newcuda6-2-ab-moe`, `0281-newcuda6-2-ab-attn`, `0282-newcuda6-2-ab-decode`
(the first attempt, `0267/0268/0269`, died in 0 s on a sub-command argv bug in my driver — nothing ran, nothing
measured; the fix is in the driver and the jobs were re-queued).

Each job runs, per problem: A/A (5 blocks), then `--register-usage-level=3` (5 blocks), then `=10` (5 blocks), with the
block order alternating AB/BA. Block JSONs land in `h200/results/spec/newcuda6/ab/<problem>/`, and
`python3 h200/spec/newcuda6/summarize.py` re-runs `abstat.py` over every variant so the verdicts can be reproduced
without the box. `abstat` is fed with equal per-shape weights (the judge's per-shape weights differ; the MoE shapes
carry 1/16/32/8/128/256 tokens with load weights, so an equal-weight geomean is an approximation — the per-shape lines
are printed too and should be read for the big shapes, which dominate).

### 4.0 MoE — MEASURED, job `0280-newcuda6-2-ab-moe` (excl lane, 9m55s, rc=0)

6 scored shapes, 5 blocks per side, 20 paired reps per block, block order AB/BA alternating, A/A = the same patched
copy with no extra flag. A/A control: 5 blocks, band **±0.57 %** (A/A geomean 0.9972) — i.e. this experiment can
resolve ~0.6 %.

| variant | geomean B/A | 95 % CI | verdict | per-shape REAL LOSS |
|---|---|---|---|---|
| `--register-usage-level=3` | **1.0103** | [1.0074, 1.0132] | **REAL LOSS** | bs8 **+3.2 %**, bs16 +1.1 %, bs128 +0.8 % |
| `--register-usage-level=10` | 0.9985 | [0.9973, 0.9996] | **NOISE** (0.15 % effect < 0.57 % band) | none |

Detail for `=3`: bs1 1.0120 [0.9990, 1.0251] NOISE · bs8 1.0320 [1.0288, 1.0353] LOSS · bs16 1.0078 [1.0055, 1.0101]
LOSS · bs32 1.0018 [0.9989, 1.0048] NOISE · bs128 1.0082 [1.0030, 1.0134] LOSS · bs256 1.0002 [0.9956, 1.0050] NOISE.
`=10`: only bs1 moves (0.9902 [0.9875, 0.9930]); that is the 1-token shape the KB flags as launch-jitter dominated
(CV 3–4 %), and the geomean verdict is NOISE, so it is not adoptable.

**This is the important negative result of the sweep: the knob that removes the most instructions and 5 registers
makes the MoE ~1 % slower, and 3.2 % slower at bs8.** Static instruction count is the wrong objective here — the
−227 `IMAD` / −178 `R2UR` are replaced by uniform-datapath traffic (`+44 LEA +36 ULEA +33 UIADD3 +25 UMOV +24 S2UR`),
which on a persistent warp-specialized kernel costs issue slots on the critical path of the producer/consumer handoff.
Do not adopt `--register-usage-level` on the MoE.

### 4.1 Attention — MEASURED, job `0281-newcuda6-2-ab-attn` (excl lane)

12 scored shapes, 5 blocks per side, 20 paired reps, A/A band **±0.43 %** (A/A geomean 1.0018).

| variant | geomean B/A | 95 % CI | verdict | per-shape REAL LOSS |
|---|---|---|---|---|
| `--register-usage-level=3` | **1.0090** | [1.0008, 1.0173] | **REAL LOSS** | 5 of 12 shapes: b1 full +1.8 %, b1 full q8 +1.1 %, b1 sliding +4.2 %, b16 sliding q8 +2.2 %, b32 full +0.8 % |
| `--register-usage-level=10` | 1.0018 | [0.9998, 1.0037] | **NOISE** (0.18 % < 0.43 % band) | 3 shapes, mixed sign |

`=3` has the same sign as the SASS prediction (+1269 instructions over the 20 `attn_kernel` instantiations) and as the
MoE result; every shape that moves, moves the wrong way. Do not put `--register-usage-level` on the attention
extension. `=10` is statistically flat but still carries three per-shape REAL LOSS flags, so there is nothing to win
there either.

### 4.2 Decode — MEASURED, job `0282-newcuda6-2-ab-decode` (excl lane, 9m20s, rc=0)

12 scored shapes, 5 blocks per side, 10 paired reps, A/A band **±0.91 %** (A/A geomean **1.0073** — a
build-name-only change made the identical code 0.7 % slower, which is the decode placement lottery from the KB, and it
is why this problem's band is wider than MoE's 0.57 % and attention's 0.43 %).

| variant | geomean B/A | 95 % CI | verdict | per-shape |
|---|---|---|---|---|
| `--register-usage-level=3` | **1.0159** | [1.0144, 1.0175] | **REAL LOSS** | 9 of 12 shapes REAL LOSS, worst b16 sliding verify +2.5 %, b32 sliding verify +2.3 %, b1 sliding verify +2.4 % |
| `--register-usage-level=10` | 1.0088 | [1.0064, 1.0111] | NOISE (inside the 0.91 % band) | 6 of 12 shapes flagged REAL LOSS, none flagged a win |

The flag was applied to all five decode extensions (attention, MoE, bf16/sk2 projections, ATT7, o-layer), matching what
a naive port would do. The loss is the sum of the two component losses plus the wider placement noise: attention and MoE
alone already account for ~1 %, and the `sk2`/`gq` projections were never screened (their sources are built
programmatically), so part of the remaining 0.6 % is unexplained but has the same sign.

### 4.3 Cross-check of the three problems

| problem | A/A band | `=3` | `=10` |
|---|---|---|---|
| MoE (`0280`) | ±0.57 % | REAL LOSS 1.0103 | NOISE 0.9985 |
| Attention (`0281`) | ±0.43 % | REAL LOSS 1.0090 | NOISE 1.0018 |
| Decode (`0282`) | ±0.91 % | REAL LOSS 1.0159 | NOISE 1.0088 |

Three independent problems, three independent A/A controls, one direction. The knob is not a candidate on this
toolchain, and the strongest evidence is that the *static* metric (fewer instructions, fewer registers, no spills)
predicted the opposite.

### 4.4 Status at handback (07:48 UTC, dev-box cap)

All three batched jobs ran to completion inside the window (`0280` 9m55s, `0281` ≈4m, `0282` 9m20s, all rc=0), each
with 5 blocks and its own A/A control. Nothing is left half-measured. The queue was saturated by four other agents' jobs from
06:30, which cost ~25 min of waiting and one wasted submission round (the 0-second `0267/0268/0269` argv bug), but no
measurement.

---

## 5. Reading and recommendations

1. **Nothing in the "newer CUDA turns it on by default" category is reachable from our files.** The judge compiles at
   nvcc/ptxas 13.0.88. 13.4's defaults do produce slightly better code on the MoE (19608 vs 19698 instructions), but no
   13.0 flag reproduces it — the closest thing is `--register-usage-level`, which goes further (19450).
2. **Every candidate except `--register-usage-level` is a no-op on our kernels** (MEASURED, 13.0, three sources):
   explicit `-O3`, `-O2`, `--allow-expensive-optimizations`, `-DNDEBUG`, `-dlcm=cg`, `-dlcm=ca`,
   `--extra-device-vectorization`, `-lineinfo` off (bit-identical), `--maxrregcount` 232/168, `--minnctapersm=2`.
   Nobody needs to spend another minute on them, and dropping `-lineinfo` buys nothing in SASS (it only makes profiler
   line tables vanish, which we want to keep).
3. **`__launch_bounds__` beats `--maxrregcount` and `--minnctapersm`.** Both flags are silently inert on these kernels
   (0 of 22 kernels changed at either register cap). Register pressure has to be steered from inside the kernel
   (`__launch_bounds__`, `setmaxnreg`) or with `--register-usage-level`.
4. **The single live lever, `-Xptxas --register-usage-level=3` (identical to `=0`), is a measured regression on all
   three problems: MoE REAL LOSS 1.0103 [1.0074, 1.0132] (job 0280, −3.2 % at bs8 alone), attention REAL LOSS 1.0090
   [1.0008, 1.0173] (job 0281), decode REAL LOSS 1.0159 [1.0144, 1.0175] with 9 of 12 scored shapes flagged (job
   0282).** It is also the knob with the best-looking static
   numbers (MoE −248 instructions, 255 → 250 registers, zero spills, MMA/memory traffic unchanged). The lesson is worth
   more than the flag: on these persistent warp-specialized kernels, pushing scalar/address work from the vector
   datapath into the uniform datapath (`IMAD` −227, `R2UR` −178, `+44 LEA +36 ULEA +33 UIADD3 +25 UMOV +24 S2UR`)
   lengthens the producer/consumer critical path even though it shrinks the kernel. **Do not adopt; do not port.**
5. **Do not use `=8`/`=10`.** They introduce spills in *both* MoE kernels (+104 instructions, 8 B spill stores/loads)
   where the base has none. That is the one configuration the screen rejects outright.
6. `-Xptxas --warn-on-spills` is worth keeping in the *development* build only (it is what surfaced the base
   `moe_fused<true>` 8-byte spill and the rule-8/10 regressions). It changes no code.
7. Forbidden / not applicable: `--use_fast_math` (precision), `--optimize-float-atomics` (its own help says it may
   affect FP precision), `--ofast-compile` (does not exist in ptxas 13.0 and only disables optimizations anyway).
   `--split-compile` is compile-time only and is not bit-exact (−24 instructions on 1 of 2 MoE kernels), so there is no
   reason to ship it: the judge compiles once, untimed.
8. **No port, and the decode measurement closes the question**: applying the flag to all five decode extensions is a
   REAL LOSS of 1.6 % (job 0282), with 9 of 12 scored shapes flagged. Only one variant remains unmeasured — the flag on
   the decode MoE `load_inline` site *alone* (`h200/spec/newcuda6/ab_decode_moe.sh`, `patched/dec6moe.py`, listed in
   `h200/next_window/queue.txt`) — and since that same flag on the same kernel is a REAL LOSS in the standalone MoE
   problem (1.0103), it is not worth a box slot unless someone wants the last 0.6 % explained.
9. Where to look next, given this sweep: the compiler will not give us free wins on this toolchain — the eleven knobs
   span every documented codegen lever that is legal under the precision rules, and nine are no-ops, one is
   compile-time-only, and the last one regresses. Further gains have to come from the source (scheduling, tile shapes,
   fence placement), not from `extra_cuda_cflags`.

---

## 6. Files

| path | what |
|---|---|
| `h200/spec/newcuda6/np6_sass.py` | single-file SASS screen (AST extract → nvcc → ptxas -v + cuobjdump) |
| `h200/spec/newcuda6/screen.py` | parallel driver for the whole variant matrix |
| `h200/spec/newcuda6/np6_cmp.py` | compare two screen JSONs (normalises anonymous-namespace mangling) |
| `h200/spec/newcuda6/make_copies.py` | generates the patched copies (asserts each anchor is unique) |
| `h200/spec/newcuda6/patched/{moe6,attn6,dec6}.py` | the copies used as B (env: `NP_XFLAGS`, `NP_XDROP`, `NP_XTAG`) |
| `h200/spec/newcuda6/np_ab.py` | paired graph-replay A/B block + batched run with a shared A/A |
| `h200/spec/newcuda6/ab_{moe,attn,decode}.sh` | the three batched jobs |
| `h200/results/spec/newcuda6/help/` | `nvcc --help` / `ptxas --help` from the judge image (13.0) |
| `h200/results/spec/newcuda6/sass/` | one JSON + log per (source, variant) |
| `h200/results/spec/newcuda6/ab/<problem>/` | block JSONs, abstat input and output |
