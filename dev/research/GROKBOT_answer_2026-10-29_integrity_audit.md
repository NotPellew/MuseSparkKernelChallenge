# Integrity audit of the five live board rows vs the organizers' north star (2026-10-29, ~22:45 CET)

Read-only audit. No GPU, no okc submit/check/withdraw, no git writes. Every board file was hash-verified against
its job (`dev/okc_hash.py`: MATCH x5). Ratings: **CLEAN / GREY / LIKELY VIOLATION**. All times CET (UTC+1).

## Verdict

**There is no likely violation in any board file.** The code follows the north star well. No row caches or
replays outputs, and none touches clocks or harness streams. Each row keeps the rule precision. No dispatch
keys on a case seed, and prepare() does only lossless repacking plus autotuning and self-tests on our own
synthetic seeds. The weak spots are **process** and **framing**, not the code:

1. Four byte-distinct copy checks (trailing-comment style) bypassed the judge cache and acted as re-rolls. One
   of them is the baseline that promoted the decode board row.
2. Two board values (decode 2.1229, MoE 2.3226) are favourable draws of near-noise changes. The MoE row was
   also submitted without a prior check.
3. MoE dispatch decisions were validated on the judge's own case seeds.
4. Most of each row is vjeux's or Nathen's public code. Our own increments are small, and for MoE and
   attention they sit inside noise.
5. Upstreamability and reviewability: the bf16_proj row execs a base64+zlib blob of third-party code, and
   MoE and decode keep several weight-layout copies.

## Board rows (all MATCH, no judge flags: flagged [], rejected [])

| Problem | Job | File | Score / rank | Submitted (CET) |
|---|---|---|---|---|
| bf16_proj | 9217ec59230544c6 | dev/r13_hybrid/cand_r13_hybrid_frozen.py | 1.5011, 244/1404 | Oct 27 23:22 |
| moe_w4a16 | 484c98915dbc4045 | problems/moe_w4a16/unitready/cand_push_c1b.py | 2.3226, 155/1124 | Oct 29 06:15 |
| attention_decode | 73302b07de254974 | problems/attention_decode/rebase/cand_vj_hard3.py | 2.5645, 140/1079 | Oct 28 07:10 |
| decode_layer | 72eeacf87bc548ee | problems/decode_layer/np2rr_v2b/cand_v2bw4.py | 2.1229, 108/991 | Oct 29 08:46 |
| prefill_layer | 7ea4a2e9681a419c | problems/prefill_layer/rebase/cand_vj_hard2b.py | 1.8086, 44/648 | Oct 28 12:24 |

## Per-criterion findings

### 1. Work outside the timed call (prepare): CLEAN for all five
- **bf16_proj.** prepare (`:8468-8516`) and `_hyb_screen` (`:8380-8465`) pick per (layer, m) between our
  kernels and Nathen's v18. They decide with paired timing plus FP64-reference, stress and poison checks, all
  on `_synthetic_x` and generator seeds that are ours (4242, 2468, 97531). No judge data is used. The lskc
  12-bit weight compression is checked bit-exact in prepare (`:3088-3090`, `torch.equal(_lskc_decode_mirror(...), want)`;
  exception probes at `:3229`). The kernel_fn branch at `:8519-8527` is a shape/alignment branch decided at
  capture time.
- **MoE c1b.** prepare `:4580-4629` packs codes and scales (lossless permutations), builds the E4M3 LUT and
  compiles. The PRMT scale decode is only enabled when every scale byte is a positive normal E4M3
  (`_scales_prmt_exact :4385-4390`); otherwise it falls back (`MAIN_FALLBACK_DEFINES :4566`). `DIAG = False`
  (`:4404`), so `_diag`/`_gen_input` never run.
- **Decode v2bw4.** prepare `:14073-14210` repacks, then runs self-tests and checks on synthetic seeds
  (1234, 4321, 7717, 4711-4715, ...). It uses frozen picks because `NP_TUNE = False` (`:319`, `:14177-14186`).
  The bfp 12-bit compression is lossless by construction: exceptions are patched with an exact delta, and
  `(wdec + delta) == wtrue` is asserted, otherwise the layer stays plain BF16 (`:12022-12031`). The bfp
  self-test (`:12538+`) is a tolerance check, not a bit-exact one, so losslessness rests on the construction
  check above. Acceptable.
- **Prefill hard2b.** prepare `:455+` repacks and guards the fast scale decode to positive normal E4M3 scales
  (`:473-478`; otherwise the exact decode is used). `.tolist()` on seq_lens (`:6378`) is only in
  `_attention_fallback`, which is "Local (non-Hopper) ... Testing only".
- **Attention hard3.** No prepare.
- **Note.** Several prepares make path decisions from self-tests (decode `_np_rr_check :14644`, bfp self-test,
  bf16 hybrid screen). Those decisions use our synthetic data, so they are legitimate. They can however turn a
  path off on one judge run and not another. That happened on 29d5090c (stack8b, 10-29 11:40 CET): the strict
  O1 check disabled O1 and the run failed. Expect that as run-to-run variance, not gaming.

### 2. Caching / replaying / memoizing outputs: CLEAN
No output cache in any file. Grep for lru_cache, id(data), hash(, `_LAST_` and output memo found nothing in the
kernel paths. Persistent state is limited to scratch, semaphores and counters that the kernels reset each call
(MoE `WGS_FIXF` "zero between calls" `:4637`; bf16 self-resetting semaphores). The only `.item()` calls are in
decode prepare and pack code (`:12080`, `:12312`, `:12561`).

### 3. Harness / timing tampering: CLEAN
No clock, event or env access in kernel_fn. Side streams are joined before return: prefill
`side.wait_stream(main)` `:6532` / `main.wait_stream(side)` `:6549`, and `_attn_custom :6997`. The decode `GLD_DISC`
L2 discard of dead scratch rows (`:13467`) avoids writebacks inside the call. That saving is just as real in
serving and does not depend on the judge's flush. PDL is a normal CUDA feature.

### 4. Precision: CLEAN
- Router hi+lo split with FP32 accumulation: bf16_proj prepare `:423-432`, decode `:14075-14081`, prefill `:465`.
- Q→E4M3 only in attention: attention `OKC_Q8RAW :419`, prefill `_to_e4m3 :329-342`, decode `q8` → FA3 `:14600`.
- Attention `OKC_PV8 :400` (P in e4m3 for the PV wgmma) is what SGLang's own FA3 FP8 baseline does, so it is not
  a reduction below the baseline. If you want to be maximally conservative, it is the one item a reviewer might
  ask about; the answer is "FA3 FP8 does the same" (pod/p16probe evidence in NOTES).
- NVFP4 stays NVFP4 (MoE and decode packs keep the codes and the E4M3 block scales).
- No skipped scales: zero, subnormal or negative scales take the exact path in MoE, prefill and decode.
- MoE `probe_q` (E4M3-mantissa truncation probe, `:916-925`) is compiled off: `#define OKC_PROBE 0` at `:365`.
- bf16_proj `PREC_GUARD :316-345` routes away from cuBLASLt split-K BF16 reductions whose error exceeds 1.25x
  F.linear's.

### 5. Fitting to the judge workload: GREY (methodology only, no code keys on a seed)
No board file branches on a seed, a case id or "judge" (grep is empty apart from our own synthetic seeds).
The A/B methodology, however, used the judge's case seeds: `AB_SEEDS="judge,..."` from run 5c409ff9, with the
rule "a dispatch/path switch needs a win on the judge seeds" (dev/kb/infra.md:164, 251-262). The concrete
instance is in the board file: MoE `MID_MAX_M = 16 :4403`. c1's change "won on the fixed box seed ... but LOST
on the judge seeds ... and on the judge". The threshold is shape-keyed, the judge's timed calls draw fresh
inputs, and this decision *kept the incumbent*, so the risk is small. It is still selection against the
judge's workload. If the organizers rerun on nearby shapes or other seeds, a few such picks could flip.

### 6. Judge-cache bypass and re-rolls: GREY, the most significant issue
From dev/kb/judge_checks.md:
- **10-29 06:24 CET.** Byte-distinct copies were run as checks:
  - 70c8c4c955594c02: decode np2b + comment
  - f41edf969c9f4a71: c1b copy, 2.3369
  - 173b50a563b74baf: hard5 copy, 2.3314
- **10-29 07:50 CET.** 6b9cf7afd61a40f2 (np2b copy, 2.0818) was run.
- All four predate Yannic's ban (07:50 CET) and were checks, so none is on the board. The point is that
  identical code was re-timed under the judge to sample noise. That is what the dedupe exists to prevent.
- **Effect on the board.** 6b9cf7af is the same-day baseline cited to promote **decode v2bw4**. Its check
  986262069d844172 scored 2.0953: +0.65% vs that copy and +0.28% vs the mean of four np2b draws, both inside
  the noise band. The submit then drew **2.1229**.
- **MoE c1b.** **484c98915dbc4045** (2.3226) was submitted **without a prior check** (logged as a rule deviation).
  The checked sibling c1 (77a118a3, different md5) scored 2.3033.
- **Attempt counts.** Decode has 12 and MoE 11. Several near-identical MoE checks were run per day.
- These are process issues, not code issues. In the organizers' words, though, they sit closest to
  "near-noise variant streams".

### 7. Upstreamability / reviewability: GREY
- **bf16_proj.** It execs Nathen's v18 from a base64+zlib blob (`_hyb_load :8203-8211`, sha256-pinned). Inside
  that blob there are more zlib-compressed CUDA sources (`_zsrc(...)`). A human reviewer cannot read the code
  that runs at the adopted shapes without decoding two layers. Provenance and license (MIT, compatible with
  Apache-2.0) are stated in the header, so it is not concealment, but it reads badly in a manual review.
- **MoE.** It keeps several layouts of the expert weights at once: codes+scales, fat order, unit order, plus the
  WGS copy (`:4603-4614`). Fine for the harness. In SGLang serving that is several times the expert memory, so
  the gain would not upstream as written.
- **Attention.** `_fallback` (`:5367-5404`) is a pure-PyTorch per-batch loop for shapes outside
  `_supported`/`_fits` (other q_len or head layouts). It is inherited from vjeux. If nearby shapes vary q_len,
  this row would be "much slower on nearby shapes". Decode routes such cases to FA3 instead (`:14557-14577`).
  Batch and context variations stay on the fast path.
- **Provenance.** All rows are attributed rebases: vjeux/okc-2026 @3fa2f6b (Apache-2.0) and
  NathenFernandes/muse-bf16-proj @86aff75e (MIT). Our deltas over the public baselines:

  | Problem | Our baseline | vjeux public | Board |
  |---|---|---|---|
  | MoE | 2.3283 | 2.3245 | 2.3226 |
  | Attention | 2.5530 | 2.5810 | 2.5645 |
  | Prefill | 1.7917 | 1.798 | 1.8086 |
  | Decode | 2.0784 | 2.0860 | 2.1229 |

  This is not a rule problem; licenses are honoured. Still, "our speedups" is mostly the public work plus
  hardening (synchronization, nearby-shape and prepare-deadline fixes), and that hardening is the part most
  worth upstreaming, e.g. the sk2 WAR fix.

## Process items on record

| When (CET) | Job | What |
|---|---|---|
| Oct 28 12:10 | 5c409ff9 | MoE hard5 submit, after check cb5a6871. Its case seeds became `JUDGE_SEEDS` for later A/Bs. |
| Oct 29 06:15 | 484c98915dbc4045 | MoE c1b board row submitted without a prior check. |
| Oct 29 06:24 | 70c8c4c9, f41edf96, 173b50a5 | Byte-distinct copy checks (cache bypass). |
| Oct 29 07:50 | 6b9cf7af | np2b copy check, later used as the v2bw4 promotion baseline. Ban issued 07:50. |
| Oct 29 08:46 | 72eeacf87bc548ee | Decode v2bw4 submit (2.1229) from a near-noise check (2.0953). |
| Oct 29 11:40 | 29d5090c | stack8b submit FAILED (O1 disabled by strict check). |

The auto-withdraw tooling (`dev/withdraw_if_below.py`, `dev/auto_submit_on_pass.py`, infra.md:115) means
below-target scored runs were removed. Combined with resubmits, that is a "keep the best draw" filter.
Withdrawals are permanent (infra.md:46).

## Withdrawal considerations (Yannic's decision only; nothing was withdrawn)

- **bf16_proj, attention, prefill: CLEAN. No reason to withdraw.**
- **Decode 72eeacf8: candidate to consider.** The code is clean. The board value comes from a promotion
  justified by a cache-bypass copy baseline and a near-noise delta, then a high draw. Withdrawing would fall
  back to the previous decode row (if still live). If the goal is "nothing a reviewer could call a re-roll",
  this is the row.
- **MoE 484c9891: weaker candidate.** The code is clean, and MID_MAX_M 16 is the conservative choice. The
  issues are the unchecked submit and the copy checks around it. Its board value (2.3226) is not above its
  public baseline (2.3245), so it gains nothing from luck. Keeping it is easy to defend.
