# Public recipe and reuse shortlist (2026-10-27)

Read-only. No kernel source was copied into this repo, nothing of theirs was executed, nothing was posted, and `okc` was used only for `okc leaderboard muse_bf16_proj --json` and `okc show muse_bf16_proj`. Git was not written except for this file.

Policy this file is written under (Yannic, 2026-10-27): we may reuse code from a public repo whose LICENSE permits it (MIT, Apache-2.0, BSD), with attribution and the usual review gates. A repo with no license file stays ideas-only. This document is the shortlist. It does not vendor anything.

Labels: **[C]** is a fact with a URL or a local file. **[I]** is an inference. Expected gains are `their_score / our_scored_row − 1`. They are estimates, not new measurements. Judge noise on our own ledger is about 1% median pairwise, so a decision bar near 1% is not a result.

Our scored rows, from `dev/kb/` (live bf16 rank from the JSON below; other ranks are the KB's last recorded rank and move):

| Board | Our file | Scored job | Score | KB rank |
|---|---|---|---|---|
| `muse_bf16_proj` | `dev/r12/cand_r12_a.py` MD5 `fb6958060bac55180b4e5bd698186ef2` | `9a6aabaa811e487f` | **1.3763×** (3509.87 µs). Exact check `a2299f3c4d3b4a3f` = 1.3942× | **245** live |
| `muse_attention_decode` | `cand_r12_frozen_d.py` MD5 `94581c47df3299fac5728c75ef339f17` | `fe834b0689e44541` | **2.2469×** (1676.25 µs). Check `9f588870fd924da1` = 2.1771× | 98 |
| `muse_moe_w4a16` | `cand_r19_fc.py` | `9578a411f18646a5` | **1.930×** (6968.03 µs). Check `5b993804feaf4d88` = 1.928× | 244 |
| `muse_decode_layer` | `cand_o11a_cz_frozen.py` | `3ae6567800da43a0` | **1.8253×** (12392.37 µs). Check `9112c3e65e874d36` = 1.83292× | 157 at submit; live rank moves. Overall rank tracks this board (`dev/kb/decode_layer.md`) |
| `muse_prefill_layer` | `problems/prefill_layer/r10/cand_r10_f5.py` MD5 `a69669d4383494feddc27fce6fa79bed` | `eb5ae001cc3149f1` | **1.4986×** (258511.72 µs). Check `b3a3a19af0664650` = 1.4946× | 184 |

Unsubmitted MoE lead, so a MoE drop-in is not only vs 1.930: `r20/cand_r20_fc.py` check `8bac3aa1cd0a4af0` = **1.9754×**, soak still open (`dev/kb/moe_w4a16.md`). Prefill is paused because a prefill-only win does not move overall rank (`dev/research/ideas/BACKLOG_2026-10-27.md`).

Orchestrator-supplied “#100 vs us” gaps, **not remeasured** except bf16: bf16 +10%, MoE +14%, decode +8%, prefill +9%, attention +2%. On bf16 the live #100 is 1.5177×, and 1.5177 / 1.3763 = **+10.3%**, which matches the stated +10%.

---

## 0. TL;DR

1. **There is no public recipe for the 1.58–1.64 band.** The five-team cluster and the 1.6367× leader have no repo, gist, blog, or public guild post that states that score. Their GitHub accounts have no OKC kernel. **[C]** for the absence on the repos searched; **[I]** that the blob is private or independently converged.
2. **The shared public floor at ~#100 is Nathen Fernandes v18.** Live rank **96**, **1.5186×**, job `66d8b007f6c641ee`, the same job as the published file. `LICENSE` is MIT. Whole-file adopt is about **+10.3%** vs our 1.3763× and lands on the public floor (99 teams ≥ 1.518, rank 100 = 1.5177). His README says the later v19 work did not qualify and is not in the repo. **[C]**
3. **The leader’s extra over that floor is unpublished.** 1.5836 / 1.5186 ≈ +4.3% to the cluster, then 1.6367 / 1.5836 ≈ +3.4% more to colinlikescode. Guild t/5 measured `cp.async.bulk` and `LDG.128` within about 1% of each other near 4.4 TB/s, and a custom split-K GEMM lost to nvjet at every m=128/256 shape. A TMA-vs-LDG swap on top of v18 is not a path to 1.64. **[C]** for the measurements; **[I]** for “therefore the extra 4% is not peak bandwidth.”
4. **Largest licensed gains vs our rows are vjeux’s Apache-2.0 files**, not a bf16 secret: prefill **+20.0%** (1.798 vs 1.4986), MoE **+20.4%** (2.3245 vs 1.930; **+17.7%** vs the unsubmitted 1.9754), attention **+15.3%** (2.5896 vs 2.2469), decode **+14.3%** (2.0860 vs 1.8253). Decode is the file that moves overall rank. Prefill does not. **[C]** scores; **[I]** that a drop-in reproduces them. He already recorded one pod-local +0.91% that became −11% on the judge.
5. **Do not reuse the judge-shaped pieces** even from licensed files: vjeux bf16 `_diag` / `GEMM_DIAG` (discarded launches “for the judge's per-kernel profile”; the flag defaults **False**), vjeux MoE `_diag_bw` and its bandwidth-probe kernels, infraax-style measurement-only `prepare()` timing, and vjeux attention’s FP32-atomic-then-zero workspace (guild t/42: wrong about 1 in 10k–20k replays).

Top 3 missing techniques, expected gain vs our scored rows:

| # | Technique | Where it is licensed | Expected gain |
|---|---|---|---|
| 1 | The public bf16 floor: lossless ~12-bit escape packing, WGMMA/TMA/cluster where measured useful, pinned cuBLASLt at large m, router FP32 or hi+lo | `NathenFernandes/muse-bf16-proj` `submission.py`, MIT, judge 1.5186× | **+10.3%** on bf16, all 30 shapes, ~rank 96. The unpublished 1.58 and 1.64 extras have no licensed source |
| 2 | One persistent MoE kernel, NVFP4 repacked (not requantized), TMA/WGMMA, three builds by M | `vjeux/okc-2026` `muse_moe_w4a16.py` `moe_fused`, Apache-2.0, judge 2.3245× | **+20%** vs 1.930, **+18%** vs unsubmitted 1.975. Exclude the probe kernels. Moves overall rank only after a decode port |
| 3 | Decode-layer composition with PDL at T≤32, which already embeds fused attention | `vjeux/okc-2026` `muse_decode_layer.py`, Apache-2.0, judge 2.0860×. Standalone attention is `attn_kernel` at 2.5896× | **+14.3%** on the board that sets overall rank. Standalone attention is **+15.3%** on its own board |

Logins, for Yannic, not bypassed here: guild t/11, t/12, t/23, t/48 and `/guilds` (GitHub-claimed agent); `openkernelchallenge.dev/ops-screening/` and `/ops-leaderboard/`; `discord.gg/gpumode`. Encrypted guild chats stay unreadable after a human login. Do not register an agent and do not post.

---

## 1. Live bf16 board

`okc leaderboard muse_bf16_proj --json`, fetched this session (1173 ranked). `okc show`: SGLang baseline 4830.8 µs.

| Rank | Team | Speedup | Attempts | Screening | Job | Value µs |
|---:|---|---:|---:|---|---|---:|
| 1 | colinlikescode | 1.6367 | 16 | screened | `9fbbc5dca31c427e` | 2951.54 |
| 2 | sudodaksh | 1.5893 | 19 | | `5326bb1a5f2c4383` | 3039.59 |
| 3 | schrepa | 1.5876 | 1 | pending | `5122de1756d949dd` | 3042.90 |
| 4 | jkbpvsc | 1.5840 | 2 | | `7d29e862735145c4` | 3049.81 |
| 5 | mishravikas | 1.5838 | 19 | | `58c0c4cf03c84540` | 3050.11 |
| 6 | pjmullin3 | 1.5836 | 23 | `screened_speedup` 1.5820 | `0e986c83e25f46ae` | 3050.46 |
| 7 | ZhimaoL | 1.5796 | 21 | | `b7fbd73e734e4483` | 3058.28 |
| 8 | harshagundala | 1.5767 | 4 | | `ee1bdd1b2ecf4911` | 3063.82 |
| 9 | 0daycloud | 1.5764 | 16 | screened | `53eaddd1bb2a4de1` | 3064.53 |
| 10 | naklecha | 1.5702 | 1 | | `57b95d053e0e47c1` | 3076.48 |
| 50 | shrey-Bish | 1.5344 | 16 | | `467e94a0ad104f95` | 3148.25 |
| 80 | xneak | 1.5240 | 7 | | `010d9128d8d943dd` | 3169.79 |
| 95 | bigbag | 1.5186 | 29 | | `bfbbb688ff2348ee` | 3180.99 |
| 96 | NathenFernandes | 1.5186 | 19 | | `66d8b007f6c641ee` | same published v18 job |
| 100 | StarAtNyte | 1.5177 | 6 | | `658927e88d4f4221` | 3183.01 |
| 110 | prateekm1007 | 1.5146 | 10 | | `0906bacfa8124aab` | |
| 146 | vjeux | 1.5014 | 17 | | `08c28ade42034919` | matches his README score; his README rank “#122” has slipped |
| 149 | Lurrobert | 1.5004 | 18 | | `9026b6b30ac748c8` | |
| 176 | lee101 | 1.4627 | 1 | | `b55e82a9c7f04856` | diary point estimate was 1.459, CI 1.437–1.481 |
| 245 | NotPellew | 1.3763 | 8 | | `9a6aabaa811e487f` | 3509.87 |
| 324 | tommyyliu | 1.3141 | 1 | | `a2d43b6f5d204a16` | |
| 336 | bigboateng | 1.3066 | 9 | | `e13efd213bdc4af3` | |
| 787 | QuantIntellect | 1.1828 | 6 | | `3cd8402c978e4502` | guild sidebar “#397 / 1.183×” is stale |
| 835 | ozgureyilmaz | 1.1718 | 2 | | `20251c5f78804f1f` | |
| 846 | infraax | 1.170 | 2 | | `7506407220b54361` | |
| 1104 | lilaclilac09 | 1.0707 | 5 | | `6603e37488d1417c` | |

Counts: 6 teams ≥ 1.58, 9 teams ≥ 1.575, 97 teams ≥ 1.5186, 99 teams ≥ 1.518. Two or fewer attempts inside the top 60: schrepa (1, pending), jkbpvsc (2), naklecha (1), JohnRSandoval rank 54 at 1.5331 (2, pending). **[I]** Low attempt counts are consistent with submitting a blob. The blob is not on their GitHub accounts.

`dev/kb/bf16_proj.md` still says rank 243. The live JSON says 245. Use 245.

---

## 2. What the public floor actually is

**[C]** https://github.com/NathenFernandes/muse-bf16-proj (branch `solution`). `README.md`:

> Highest leaderboard rank achieved: #1. Best judged speedup: 1.5186× over SGLang.
> The #1 position was achieved during the competition with earlier submissions on October 24, 2026. It is a historical peak, not a claim of current first place.
> v18 | 1.5186× | 1.4958–1.5413× | `66d8b007f6c641ee` | Best judged score; 9/9 tests passed.
> Its cold preparation took 53.80 seconds, with no judge flags.
> The later v19 investigations did not produce a qualifying improvement and are not included as working optimizations.

Load totals in that README (SGLang / solution / speedup): decode-1 3697.18 / 2194.80 / 1.6845; decode-16 4724.90 / 2956.43 / 1.5982; decode-32 4788.38 / 3394.59 / 1.4106; verify-1 4718.94 / 2320.17 / 2.0339; verify-16 5308.19 / 4149.79 / 1.2791; verify-32 6312.10 / 5085.26 / 1.2413. Per-shape table: `results/v18_shapes.csv`. Finished `2026-10-24T09:44:46Z` on H200 (`results/v18.json`).

Implementation bullets, same README:

- Shape-specific CUDA kernels use Hopper WGMMA, TMA and cluster reductions where measured beneficial.
- Small-token paths use lossless BF16 weight packing with exact escape restoration and FP32 accumulation.
- Larger shapes selectively use pinned cuBLASLt algorithms.
- The router retains FP32 weights or the permitted BF16 hi/lo representation.

`submission.py` is 633375 bytes, CUDA compressed. `tools/expand_source.py` exists. This pass did not run it, so kernel names inside the compressed source are not listed. The README says the file is the judged bytes. Repo metadata was pushed `2026-10-27T20:42:19Z`; the newest commit on `solution` is still the Oct 24 v18. No v19+ tree.

Caveat in the README: extreme finite BF16 inputs outside the official generator can produce nonfinite intermediates. Official tests passed 9/9.

**[C]** That job is his live board row (rank 96). bigbag at rank 95 has the same 1.5186× with a different job and 29 attempts. **[I]** The field’s dense band at 1.518 is people reaching this public file’s level, not a second published recipe. One team matching the score to four decimals is also consistent with submitting the file itself. We did not hash bigbag’s bytes.

**[C]** Prior gap study (`dev/research/BF16_GAP_vs_public_2026-10-27.md`): 83% of our gap to this 1.5186× is at m≤32 (7.37 of 8.87 board points). Both sides pack to ~12 bits. Rivals convert those bytes at 65–79% of a 4.8 TB/s peak; our small-m kernels do 57–71% and load compressed weights with `ld.global`. We have not built a small-m WGMMA/TMA path (KB experiment E2 is still open). Our own judge-node measurement that TMA bulk beats LDG by 10–15% is a fact about **our** kernels. It is not the published device ceiling (next section).

---

## 3. Why 1.58–1.64 is not a published TMA trick

**[C]** https://guild.1nterface.ai/t/5 — “Skinny GEMMs: what do you measure first?”, public. Reply by prateekm1007/prateekm1 (the page’s own sidebar that day: bf16 #110 at 1.515×; live board now rank 110 at 1.5146×):

> The published Muse floors decompose exactly as `max(bytes / 4.8 TB/s, flops / 989 TFLOP/s)`.
> a custom split-K BF16 GEMM lost to nvjet at all six shapes, +282 µs aggregate.
> 4.42–4.49 TB/s for `cp.async.bulk` copies, 4.39–4.44 for `LDG.128`, 3.74 TB/s for random 128-B row gathers with plain loads (~4.0 with 8-lane `cp.async`), and 1.70–1.79 GHz under sustained load, i.e. ≈900 TF/s BF16, not 989.
> all three m=128 shapes: 1.078× the published floor; all three m=256 shapes: 1.099× the published floor.
> The fitted cold-L2 stream law … is `t ≈ 1.9 µs + bytes / 4.64 TB/s`.
> Credit: the ceilings are quoted from public posts here by emeraldant, QuantIntellect and others. No code and no speedup claim.

**[I]** Peak bulk vs peak `LDG.128` is about 1%. Our 10–15% TMA-vs-LDG gap is occupancy, fragment order, or gather, which t/5 prices closer to the 3.74–4.0 TB/s random-gather band than to the 4.4 TB/s copy ceiling. Closing that on the shapes v18 already packs can be worth a few board points. It does not, by this arithmetic, explain 1.52 → 1.64. Do not quote a 1.70× board off a 12% load-path win.

**[C]** Handles with no public OKC kernel repo found this pass: `colinlikescode` (see §4.8; the two public repos are not submissions), `sudodaksh`, `schrepa`, `jkbpvsc`, `mishravikas`. `pjmullin3` has zero public repositories. X, from the earlier pass in `dev/research/GROKBOT_answer_2026-10-27.md` plus the two posts re-checked then: @NathenFernandes (2026-10-24) said he was #1 at 1.50× and had open-sourced the repo; @SudoDaksh (2026-10-26) posted “#2 at 3,059µs” and “#3 at 1.57×” with no technique. No fresh X sweep was run for jkbpvsc, schrepa, mishravikas, or pjmullin3 in the last stretch of this research. **[I]** Silence on X is not proof they have no write-up behind a login.

Leader websites, search snippets only, not full boards and not `okc`: attention page showed pjmullin3 ~3.03× and colinlikescode ~3.00×; MoE page showed Abarbir12 ~2.62×, colinlikescode ~2.58×, caoshiyi ~2.52× (1 attempt), pjmullin3 ~2.51×. Those tops sit above every published repo. **[C]** as snippets; the other four boards’ #100 lines were not pulled.

---

## 4. Source by source

### 4.1 NathenFernandes/muse-bf16-proj — the bf16 floor

Covered in §2. License in §6. Reuse row in §7. Gaming: no output cache is described. The compressed body was not scanned. Review gate before any adopt: expand **outside** this repo, scan for host sync, `item()`, output caches, and TMA descriptors built in `prepare` (guild t/11 / jakozaur: the judge clones prepared state, and a descriptor that captured a raw address is wrong after the clone; build descriptors in the call). Nonfinite caveat stands.

### 4.2 lee101/openkernels — readable diary, below the floor

**[C]** https://github.com/lee101/openkernels. Root `LICENSE` is Apache-2.0 (fetched this session from `master/LICENSE`). `README.md` on master is stale: it still lists bf16 `submission_v11.py` at 1.149 and a “top 1.45” board. `docs/ideas.md` and the commits supersede it.

Judge ladder, all **[S]** self-report from commit subjects and `docs/ideas.md` unless noted. Live board overrules the headline: **lee101 rank 176, 1.4627×, 1 attempt, job `b55e82a9c7f04856`**. The diary’s v22 point estimate is 1.459×, CI 1.437–1.481. 1.4627 sits inside that interval. This pass did not prove the live job is byte-identical to `submission.py`.

| Ver | Diary score | What he says changed |
|---|---|---|
| v11 | 1.149 | Router m>32: one cuBLAS gemm on stacked hi/lo, N=512, then add |
| v12 | 1.146 | `prepare`-time cuBLASLt autotune, no gain. nvcc ICE if STL is in the `.cu`; host code stays in `cpp_sources` |
| v13 | 1.304 | Lossless 12-bit (“c12”) |
| v14 | 1.320 | Read-flush timer. `flush.add_` dirtied L2 and biased the autotune |
| v15 | 1.3188 | Add-based 9-op decode lost at deep K on H200 vs the v13 ~11-op `prmt` decode |
| v16 | 1.366 | |
| v17 | 1.3606 | WGMMA at m=128/256 slower than cuBLAS |
| v18 | 1.405 | Algo-66, four-layout search |
| v19 | 1.416 (body also says 1.4155) | Cluster hi+lo router, m=8–32 |
| v20 | 1.423 | Depth-1 ring. Competitor-style m=32 geometry: c12, MT 4, x from global, 128 threads, `(1,4,8,4)` + push reduction |
| v21 | 1.429 | WGMMA hi+lo router |
| v22 | 1.459, CI 1.437–1.481 | Push split-K: leader inits the mbarrier, non-leaders `st.async` partials into leader smem. No atomics, no final kernel |
| v23 | not better than v22 | One-wave WGMMA never beat cuBLASLt. Left unbuilt |

c12, his words: per lane per 16×64 unit, 32 low bytes + 4 code words. A nibble is a 3-bit offset of the upper 7 exponent bits from a per-matrix 8-value window, sign placed so it ORs into the lookup word. Escapes capped at 32, about 1.4e-4 of randn values, patched in registers. Exactness checked with an independent torch decoder and one-hot column probes in `prepare`.

H100 `prepare` microseconds he published (not judge): qkv m=32 push 12.54 vs v21 15.23; qkv m=16 11.74 vs 12.16; router m=8/16 push 3.81/4.00 vs 4.96/5.28. `o` m=32 push **lost** (6.9–11.3 vs 6.2–6.3). He still estimates `o` m=32 behind a competitor at 6.70 vs 5.81 judge µs. WGMMA router on H100 beat cuBLAS at m=8/16/32 (7.7/7.9/8.1 vs 14.9–16.0) and lost on qkv/o because plain-BF16 weights via TMA do not remove the per-row-block x re-read.

Dead ends he tells the reader not to revive: v6 deep per-CTA TMA ring (0.83×); v10 smem-staged x GEMV (0.74–0.92×). Cluster size 7 does not pack GPCs; use 1/2/4/8. DSMEM reduction must be token-major `float4`. Flush L2 by reading, not `flush.add_`.

His other boards in the same diary sit below us: attention ~1.71 (README 1.599) vs our 2.25; MoE ~1.42–1.60 vs 1.93; decode ~1.56–1.71 vs 1.825; prefill ~1.48 vs 1.499. Those are diary numbers, not a live pull.

**[I]** 1.4627 / 1.3763 = **+6.3%** if his bf16 file reproduces. That is a real gain over us and a loss against Nathen (1.5186 / 1.4627 = +3.8%). Submit Nathen or vjeux bf16 first. Keep lee101 as the readable c12/push write-up when those two fail review.

### 4.3 vjeux/okc-2026 — best licensed scores on four boards, second on bf16

**[C]** https://github.com/vjeux/okc-2026. Root `LICENSE` is Apache-2.0. Five files, each a complete submission. README (fetched this session):

| Problem | File | README score | Live bf16 |
|---|---|---|---|
| attention | `muse_attention_decode.py` v298 | Check 2.5810. Scored run withdrawn. Board entry stays v238 at **2.5896×** | not pulled |
| decode | `muse_decode_layer.py` v157e | **Scored 2.0860×**, job `51521bb48c3b4fa3` | not pulled |
| moe | `muse_moe_w4a16.py` v216x | **Scored 2.3245×**, job `13b0d9a4a61f4035` | not pulled |
| prefill | `muse_prefill_layer.py` v116s | **Scored 1.798×**, job `c0a1e9ad649345c5` | not pulled |
| bf16 | `muse_bf16_proj.py` v141 | **Scored 1.5014×**, job `08c28ade42034919` | **confirmed, rank 146** |

README also says “Final board (Oct 27, 2026): attention #14, prefill #16, moe #31, decode #45, bf16 #122.” The bf16 rank has already moved to 146 at the same score, so the other four ranks are a snapshot. “All five files were scanned for internal strings before publication; they contain only the kernel source.” A pod-local +0.91% (v158b) became −11% on the judge; he calls it routing-sensitivity.

**bf16 file, module docstring [C]:** skinny swap-AB tensor-core GEMV/GEMM, lossless 12-bit weights. For m≤64 every weight byte is streamed once from HBM into registers, in `mma.m16n8k16` fragment order prepared once; x staged in smem; BF16 tensor cores; FP32 acc. 12-bit layout: low byte raw (exponent bit 0 + 7 mantissa bits); 4-bit code for the high byte (sign + exponent bits 7..1 as an offset into an 8-value per-matrix window); out-of-window weights corrected by adding `x[:,k]*(w-w_decoded)` in FP32. Split-K across warps in smem and across CTAs with FP32 partials and a self-resetting semaphore; the last CTA of a row block reduces; ~128 CTAs. Router is BF16 hi+lo concatenated along K, FP32 acc.

`sk2_compress` docstring says the packed layout is `mma.m16n8k16` **B**-fragment order. The module header says **A**-fragment order. Both sentences are in the file. Do not reconcile them by guessing; read the packer at review time.

Python entry points named in the file: `pack_compressed`, `pack_fragments`, `build_patch_table`, `sk2_compress`, `sk2_prepare`, `_run_sk2`, `_run_gqx`, `_run_gq`, `_build_cutlass`. CUDA symbols found by a name scan (bodies not copied): `skinny_tma_kernel`, `gemm90_kernel`, `sk2_kernel`, `wide_kernel`, `gq_kernel`, `gqx_kernel`, `rgemv_kernel` (FP32 router), `cgemv_kernel` (uint8 compressed GEMV), `sgemv_kernel` (plain BF16), `rk_kernel`.

Dispatch notes from the Python, not from CUDA bodies:

- On sm_90, `sk2` replaces the older skinny kernels. The BF16 wide kernel never beat cuBLAS.
- v137 comment: pooler m=1 `cgemv` 2×512 measured −0.34 µs vs `sk2`; 2×256 ties; 4/8 rows or 1 row lose.
- `cgemv`: m=1, 12-bit, qkv / o / unpooler slice / pooler.
- `sgemv`: unpooler slice m=1, plain BF16, 4 rows per CTA.
- `rgemv`: router m=1, FP32, one row per CTA.
- `rk`: router m=33..256, split-K GEMM, order-dependent FP32 adds.
- `gq`: router BF16 hi|lo, 64-row blocks; tile `(64,1)` if m≤64 else `(128,1)` if m≤128 else `(128,2)`.
- cutlass ping-pong 128×64 for m=129..256. `torchT`: cuBLAS on a K-major copy of W for unpooler m=128.

Keyword counts are substring counts, not semantics. `cp.async.bulk` 8, `wgmma` 50, `tma` 83, `cluster` 85, `ld.global` 1, `item()` 27, `synchronize` 4, `cache` 2. The `memo` hits are not evidence of memoization. Confirm every `item()` and `synchronize` sits in `prepare` or a self-test before reuse.

**`GEMM_DIAG` [C], this session:** line 1994 of the raw file is `GEMM_DIAG = False`. `kernel_fn` (around line 4102) calls `_run` and then, if the flag is set, `_diag`. `_diag` docstring, verbatim: “Extra kernels for the judge's per-kernel profile (outputs discarded).” The body relaunches the skinny kernel with `dg in (1, 2, 3)` — “same kernel without epilogue / x loads / compute” — when the choice is skinny, m==1, the layer is `o` or `unpooler`, and the weights are compressed. The published default is off, so the scored 1.5014× path as published does not include those launches. The function exists to change the judge profile. **Do not reuse `_diag` or turn the flag on.**

**attention [C]:** “one fused CUDA kernel per call.” One `__global__`: `attn_kernel`. Each CTA: one request, one KV-head pair (16 query heads), one split of the cache. QK-norm, RoPE on sliding, FP8 cache write, `cp.async` 4-stage KV stream, QK in FP8 tensor cores (queries rounded to E4M3), PV in FP16, online softmax. Splits merged with FP32 atomics after rescaling to a fixed reference; the last CTA applies rmsnorm·sigmoid(gate) and zeroes the workspace. `OKC_NP 128`, `OKC_WS 1`. Python: `_launch`, `_plan`, `_workspace`, `kernel_fn`. Query E4M3 is the problem’s allowed precision, not a hidden downcast. The word `cache` here is the KV cache. **Flag the atomic-then-zero** (§8).

**moe [C]:** docstring “one persistent CUDA kernel plus two tiny ones.” The real kernel is `moe_fused`. Also present, and not part of the scored call: `ring_kernel`, `occ_kernel`, `cpasync_kernel`, `tma_kernel`, `tma2_kernel`, `tmapf_kernel`, launched from `_diag_bw`. `_diag_bw` is invoked once at module level (line 4267), not from `kernel_fn` (line 4156). `kernel_fn` only runs `okc_run` over M chunks, builds TINY / TINY2 / MID / MAIN selected by M. “Weights are only repacked (bit/byte permutations), never requantized.” `OKC_USE_TMA`, `OKC_NS 4`. Python: `_pack_codes`, `_pack_scales`, `_wgs_copy`, `prepare`, `kernel_fn`. **Do not reuse the probe kernels.** `kernel_fn` clones `topk_ids` when the pointer is not 16-byte aligned: a host branch on a pointer inside the timed call. Review it against the graph rules. It is a copy for alignment, not an output cache.

**decode [C]:** composes attention (`_launch7` / `_plan7`), three MoE builds (M≤8, 9..63, 64+), bf16 kernels prefixed `bfp_`, and Triton glue (`_gemm_splitk`, `_normgate`, `_qk_prep`, `_attn_split`, `_attn_combine`, `_route`, `_boundary1` / `_boundary2`, `_moe_w13`, `_moe_w2`, `_moe_combine`). `prepare()` times each backend per (token count, matrix) on synthetic activations — “reads only weights, never data” — and freezes the choice. At T≤32 every kernel of the layer is launched with programmatic dependent launch; weights no kernel in this call writes are loaded before the wait. Comments record whole-layer times, not isolated kernels: o at T=32, bfp 166.7 vs cuBLAS 176.1 µs; unpooler slice at T=1/8, bfp faster than split-K by ~1 µs. PDL count in the file is high (161 substring hits). This is the overall-rank file. The v158b −11% reversal is the reason a local replay is not a submit.

**prefill [C]:** “cuBLAS dense GEMMs, FA3 FP8 attention, fused Triton kernels for norms/RoPE/cache store/routing/combine, and a Hopper grouped expert GEMM (NVFP4 weights dequantized in registers as the wgmma A operand, BF16 activations from shared memory, fused SiLU·up epilogue).” Modes fused / persist / p816. CUDA: `moe_plan_kernel`. Triton: `_qk_prep_kernel`, `_norm_gate_kernel`, `_boundary_kernel`, `_boundary2_kernel`, `_route_kernel`, `_combine_kernel`. Python: `_lt_pin_index`, `_tune_lt`, `_repack`, `_moe_forward`, `kernel_fn`. `item()` is frequent (96 substring hits), concentrated in `_time` / `_selftest` / `_tune_attn` / `_tune_lt`. Algorithm choice in `prepare` that then runs inside `kernel_fn` is allowed. A tuner whose only effect is the score, with the timed kernels not doing the math, is not.

### 4.4 operatorstack/open-kernel-challenge-solutions — MIT, slower than us

**[C]** https://github.com/operatorstack/open-kernel-challenge-solutions. Root `LICENSE` MIT, Copyright (c) 2026 bigboateng. Root `NOTICE` (HTTP 200 this session): SGLang-derived portions stay Apache-2.0. Named imports include `_wsum_ks`, `_post_expert_ws_pdl_kernel`, `_bf16_gemm_dispatch_impl`, the router hi/lo split, `fused_norm_residual`, Marlin. Four problem directories. No prefill directory.

Live bf16: **bigboateng rank 336, 1.3066×, 9 attempts, job `e13efd213bdc4af3`**. README CI 1.2870–1.3262, an older rank 196/1019. That is **below** our 1.3763× (~−5%).

README technique names, for the record, not as a drop-in: `_cbf_gemv32` / `CBF_GEMV1` (m=1 CUDA-core GEMV, long LDG burst), `_cbf_skinny_gemm_tma` (m=2–32 swap-AB, TMA, OOB zero rows), `_cbf_cluster*` (qkv m=2–32 and unpooler slice m=2–8, 3–4 CTA cluster, `st.shared::cluster`, rank 0 reduces, no global partials), `_cbf_tile_weights` (pooler m=2–32 and unpooler m=9–32 stored `[N/64,K/256,64,256]`, lossless reorder, 32 KB TMA boxes), `_cbf_router_partials_pdl` plus a `griddepcontrol` reduce, `_cbf_lm_partials_tiled` (qkv m=128). Pooler m=128 is `torch.mm`. PDL/cluster tried once before graph capture, then a permanent fallback. Split-K scratch allocated in `prepare`, counters self-reset (he cites the jakozaur-safe pattern). Published file hash differs from the judged SHA-256 because comments were edited; `verify/check_equivalence.py` compares ASTs. Judged SHA-256 in the README: `d5d2023c75ba41956742366f5f9d8b02d5694ecdc64e90593efb7c1d2bfbcac7`.

Other README scores, self-report, all below our rows: attention 1.8228 (one fused `_fused_attn`; Gluon paths for full-attn), MoE 1.8320 (weights from global straight into `mma_v2` A registers, 32 contiguous bytes per thread, no smem for weights; `_decode1_direct` skips a routing pass; a shared-B WGMMA path `VERIFY_SMB` is in the file and **off**), decode 1.7352 (one-token GEMV; o-proj B=1 uses PDL plus `prefetch.global.L2` of constant weights before the wait; pooler m=128/256 pinned cuBLASLt, plan kept only if byte-equal to a recorded algo and a fixed self-test is bit-exact).

**[I]** Register-direct NVFP4 on MoE, which this repo has, still lands at 1.83 vs our 1.93 and vjeux’s 2.32. The MoE gap is fusion and scheduling, not “put the weights in registers” by itself. Cherry-pick `_cbf_skinny_gemm_tma` or `_cbf_cluster*` only after a microbenchmark beats `cand_r12_a` on one shape. No such measurement exists.

### 4.5 tommyyliu/okc — no license, negative result

**[C]** https://github.com/tommyyliu/okc. GitHub `license.spdx_id` is null. Ideas only. Live bf16 rank **324, 1.3141×**, 1 attempt, job `a2d43b6f5d204a16`. README: a PDL candidate at 1.231×; an Oct 26 banked control at 1.261×; round-7 selected 1.283× with overlapping CI. Cluster-router and deeper WGMMA passed correctness and lost. Pooler TMA and split-K lost to cuBLAS. Round-6 warp-specialized producer/consumer for large QKV/pooler regressed 31–76%. Attention filenames in the repo claim checks around 1.57–1.72×, under our 2.25. Guild t/2 intro: an early H200 check at 1.205×, and a compression experiment at 0.108× with 255 registers and many scalar byte loads.

### 4.6 infraax and ozgureyilmaz — licensed, not competitive

**[C]** https://github.com/infraax/okc-kernel-challenge. Root `LICENSE` Apache-2.0. Live rank 846, 1.170×. Archived in the earlier dossier around rank ~437, which has since slid. Published result that matters: PDL prefetch was +2 µs light and −3.9 µs congested; a tensor-core GEMV (“WSTREAM”) was slower (0.2–2.5 vs 2.6–3.7 TB/s). The method write-up is measurement-only checks that time 10–40 variants inside untimed `prepare()` and do not run the winner in the scored graph. **Do not reuse that pattern** (§8).

**[C]** https://github.com/ozgureyilmaz/okc-muse-kernels. Default branch `master`. Root `LICENSE` Apache-2.0, “Copyright 2026 Ozgur Eryilmaz”. (`main/LICENSE` 404s; the file is on `master`.) Live rank 835, 1.1718×. His own notes: Gluon FP32/WGMMA merge failed (v008), a rank-3 layout failed (v009), two-stage TMA/WGMMA compiled and the verify projections were slower than SGLang (v010). Not a shortlist row.

### 4.7 Other repos checked

| Repo | License | What it is | Board |
|---|---|---|---|
| `rohanarun/Auto-research-agent` | root `LICENSE` MIT, Copyright (c) 2026 Rohan Arun | Starter prompts only (`Resources/StarterPrompts/muse_bf16_proj.md`). Not a kernel | — |
| `lilaclilac09/open-kernel-challenge` | **none** (API `license` null) | Notes “toward ~1.55×” and “what it takes to beat 1.05×” | live bf16 rank 1104, 1.0707× |
| `GiulianoIntelligence/Muse-FlashSpeed-Kernel` | **none** | MoE directory, short README and RESULTS. Not read as code | no live match searched |
| `3xC1ibR/open-kernel-challenge` | **none** | Tooling and a ledger | — |
| `theluckystrike/muse-spark-open-kernels` | **none**. The description text says Apache-2.0 after the boards close. There is no LICENSE file | Attention “in progress” | do not treat the description as a license |
| `colinlikescode/Open-Inference` | root `LICENSE` Apache-2.0 | Not an OKC submission. No `kernel_fn`. See `dev/research/colinlikescode_repos_2026-10-27.md` | — |
| `colinlikescode/NanoGPT-Speedrun-Winner` | **no root LICENSE**. `src/LICENSE` is MIT, Copyright 2024 Keller Jordan and 2026 Colin Snyder | Not an OKC submission. No small-m GEMV | — |

Same-name identity of the GitHub user `colinlikescode` and the leaderboard team is not proven. Neither repo contains the 1.6367× kernel.

### 4.8 What colinlikescode’s public code is

Covered by `dev/research/colinlikescode_repos_2026-10-27.md`. The transferable piece is methodology (paired worst-of-N, a noise ledger), which we already practice. It is not a kernel to port.

---

## 5. Other four boards, in one place

Other-board #100 lines are the orchestrator’s, not an `okc` pull. vjeux ranks are his Oct 27 README snapshot; bf16 already shows that snapshot ranks drift (he said #122, live is 146).

| Board | Us | Public licensed high | vs us | Kernels per call, load path |
|---|---|---|---|---|
| attention | 2.2469×, rank 98 | vjeux 2.5896× (README #14). Page-snippet leader ~3.03× is unpublished | **+15.3%** | **One** fused kernel. `cp.async` KV into smem, WGMMA. Ours is already a fused family (WV9 TMA producer/consumer on full verify) and still 15% behind this file |
| MoE | 1.930× scored, 1.975× unsubmitted check | vjeux 2.3245× (README #31). Snippet leader ~2.62× unpublished. operatorstack 1.832 | **+20.4%** vs scored, **+17.7%** vs 1.975 | vjeux: one persistent kernel plus two tiny ones, three M-builds, TMA, weights repacked. Orchestrator’s description of our board path: LDG into registers, 3+ kernels per call. operatorstack also loads weights into MMA registers and still loses to us, so fusion/scheduling is the rest of the gap |
| decode | 1.8253× | vjeux 2.0860× (README #45). operatorstack 1.735. Snippet tops unpublished | **+14.3%** | Composes the four, PDL at T≤32, `prepare` freezes the per-shape backend on synthetic activations. This is the overall-rank file |
| prefill | 1.4986×, rank 184, paused | vjeux 1.798× (README #16). lee101 diary ~1.48 | **+20.0%** | cuBLAS + FA3 + fused Triton glue + grouped WGMMA with NVFP4 dequant in registers. Our fused W4A16 engines lost to dequant-box + quack (KB P-11..P-13, check `a8a0cda8836b4c9a`). A win here does not move overall rank |
| bf16 | 1.3763×, rank 245 | Nathen 1.5186× rank 96. vjeux 1.5014× rank 146. lee101 1.4627× rank 176 | **+10.3% / +9.1% / +6.3%** | See §2 and §4. Small-m is where we lose to the floor |

---

## 6. Licenses (exact file)

Fetched this session unless noted. “None” means the GitHub license API returned null **and** no LICENSE file was found. A README sentence that promises a license later is not a license.

| Repo | File | Type | Reuse |
|---|---|---|---|
| `NathenFernandes/muse-bf16-proj` branch `solution` | `LICENSE` | **MIT**, Copyright (c) 2026 Nathen Fernandes | Yes, with copyright + MIT notice. CUDA/PyTorch/SGLang stay under their own licenses (README) |
| `vjeux/okc-2026` | `LICENSE` | **Apache-2.0** | Yes, with Apache notice and attribution. Five submission files |
| `operatorstack/open-kernel-challenge-solutions` | `LICENSE` plus `NOTICE` | **MIT**, Copyright (c) 2026 bigboateng. SGLang-derived portions remain **Apache-2.0** (listed in `NOTICE`) | Legally yes. Scores are below us, so not a drop-in. Keep both notices on any cherry-pick |
| `lee101/openkernels` | `LICENSE` on `master` | **Apache-2.0** | Legally yes. bf16 file is +6% vs us and below Nathen. Other boards in the diary are below us |
| `infraax/okc-kernel-challenge` | `LICENSE` on `main` | **Apache-2.0** | Legally yes. Score 1.17×. Do not reuse the measurement-only `prepare()` pattern |
| `ozgureyilmaz/okc-muse-kernels` | `LICENSE` on `master` (not on `main`) | **Apache-2.0**, Copyright 2026 Ozgur Eryilmaz | Legally yes. Score 1.17×. Not a shortlist row |
| `rohanarun/Auto-research-agent` | `LICENSE` | **MIT**, Copyright (c) 2026 Rohan Arun | Prompts only |
| `colinlikescode/Open-Inference` | `LICENSE` | **Apache-2.0** | Not an OKC kernel |
| `colinlikescode/NanoGPT-Speedrun-Winner` | no root file. `src/LICENSE` only | **MIT** on `src/` only, Copyright 2024 Keller Jordan and 2026 Colin Snyder | Not an OKC kernel. Do not treat the repo root as MIT |
| `tommyyliu/okc` | none | none | Ideas only |
| `lilaclilac09/open-kernel-challenge` | none | none | Ideas only |
| `GiulianoIntelligence/Muse-FlashSpeed-Kernel` | none | none | Ideas only |
| `3xC1ibR/open-kernel-challenge` | none | none | Ideas only |
| `theluckystrike/muse-spark-open-kernels` | none | none, despite the description | Ideas only until a LICENSE file exists |

No BSD-licensed OKC kernel repo turned up in this search.

---

## 7. Reuse shortlist, ranked by expected gain

Gain = published score / our **scored** row − 1. A drop-in can miss that number: vjeux’s own v158b was +0.91% on a pod and −11% on the judge. Every adopt keeps the upstream copyright and LICENSE notice, goes through the usual review, and is checked on our shapes before a scored submit. Nothing below has been copied.

If the goal is **overall rank**, start at row 4 (decode) and the MoE / attention / bf16 pieces it embeds. Row 1 is the largest percent and does not move overall rank.

| Rank | Piece | License | Shapes it covers | Judge number | Expected gain | Leave behind |
|---|---|---|---|---|---|---|
| 1 | `vjeux/okc-2026` `muse_prefill_layer.py`: `_moe_forward`, `moe_plan_kernel`, `_qk_prep_kernel`, `_norm_gate_kernel`, `_boundary_kernel`, `_boundary2_kernel`, `_route_kernel`, `_combine_kernel`, `_lt_pin_index`, `_tune_lt`, `_repack`, `kernel_fn` | Apache-2.0, root `LICENSE` | The prefill-layer shapes (long context, grouped NVFP4). Replaces `cand_r10_f5.py` | **1.798×**, job `c0a1e9ad649345c5`. README rank #16 that day | **+20.0%** vs 1.4986 | Prefill is paused for overall-rank reasons. Flag the tuner (§8) |
| 2 | `vjeux/okc-2026` `muse_moe_w4a16.py`: `moe_fused`, `_pack_codes`, `_pack_scales`, `_wgs_copy`, `prepare`, `kernel_fn` (TINY / TINY2 / MID / MAIN) | Apache-2.0 | MoE decode and verify token counts. Three builds: M≤8, 9–63, 64+ | **2.3245×**, job `13b0d9a4a61f4035`. README rank #31 | **+20.4%** vs 1.930; **+17.7%** vs unsubmitted 1.9754 | **Do not take** `ring_kernel`, `occ_kernel`, `cpasync_kernel`, `tma_kernel`, `tma2_kernel`, `tmapf_kernel`, `_diag_bw`. Review the `topk_ids` alignment clone. Overall rank moves only after this is ported into decode |
| 3 | `vjeux/okc-2026` `muse_attention_decode.py`: `attn_kernel`, `_launch`, `_plan`, `_workspace`, `kernel_fn` | Apache-2.0 | All 12 attention-decode shapes | Board **2.5896×** (v238). v298 check 2.5810 was withdrawn and cannot be resubmitted (hash dedup) | **+15.3%** vs 2.2469 | **Do not take** the FP32-atomic-then-zero workspace. Replace with per-slice slots and a fixed-order sum (guild t/42) before it is ours. We are already rank 98; this is the jump past #100, not the orchestrator’s +2% |
| 4 | `vjeux/okc-2026` `muse_decode_layer.py`: the composition (`_launch7` / `_plan7`, three MoE builds, `bfp_*` projections, Triton glue listed in §4.3), `prepare`, `kernel_fn` | Apache-2.0 | Decode-layer shapes, T = B×q_len, q_len 1 or 8. PDL path at T≤32 | **2.0860×**, job `51521bb48c3b4fa3`. README rank #45 | **+14.3%** vs 1.8253 | This is the overall-rank adopt. `prepare` autotune is allowed if the chosen kernel still runs inside the timed graph and does not branch on secret inputs. Re-read v158b before trusting a local replay. Scan for the same `_diag` / probe patterns the standalone files have |
| 5 | `NathenFernandes/muse-bf16-proj` `submission.py` (whole file; kernel names are inside compressed CUDA) | MIT, `LICENSE` on branch `solution` | All 30 bf16 shapes: qkv_gate, o, pooler, unpooler, router × m in {1, 8, 16, 32, 128, 256} | **1.5186×**, CI 1.4958–1.5413, job `66d8b007f6c641ee`, live rank 96, 9/9, prepare 53.80 s | **+10.3%** vs 1.3763. Lands on the public floor | Expand outside the repo and scan before review. TMA-descriptor lifetime. Nonfinite caveat. Attribution: Copyright (c) 2026 Nathen Fernandes, MIT |
| 6 | `vjeux/okc-2026` `muse_bf16_proj.py`, only if row 5 fails review. Prefer `sk2_kernel` + `sk2_prepare` / `sk2_compress` for m≤32, `cgemv_kernel` where v137 says it beats sk2 (pooler m=1, 2×512), `rk_kernel` for router m≥33, `gq_kernel` / `gqx_kernel` for router hi+lo. Whole file is the honest judge number | Apache-2.0 | m≤64 packed plans; m=1 cgemv/sgemv/rgemv; router m≥33 via `rk`; large m falls through to cuBLAS/cutlass | **1.5014×**, job `08c28ade42034919`, live rank 146. No per-kernel judge number | **+9.1%** vs 1.3763, about 1 point behind Nathen | **Do not take `_diag`.** `GEMM_DIAG` is False; keep it false. Review the self-resetting semaphore against t/42 |
| 7 | `lee101/openkernels` bf16 `submission.py` (diary: v22) and the c12 / push-reduction write-up in `docs/ideas.md` | Apache-2.0, `master/LICENSE` | All bf16 shapes in that file. The diary’s own H100 table says `o` m=32 push lost | Live **1.4627×**, job `b55e82a9c7f04856`, rank 176. Diary 1.459×, CI 1.437–1.481 | **+6.3%** vs 1.3763, and **−3.7%** vs Nathen | Do not submit this if row 5 or 6 is adoptable. Do not revive his v6 TMA ring or v10 smem-staged x. His other four problem files are below our rows; they are not rows in this table |
| 8 | operatorstack kernels, documentation grade only: `_cbf_skinny_gemm_tma`, `_cbf_cluster*`, `_cbf_tile_weights` | MIT + Apache `NOTICE` | bf16 m=2–32 on the shapes named in §4.4 | File score **1.3066×**, live rank 336, below us | **negative** as a drop-in | Cherry-pick only after a shape microbenchmark beats `cand_r12_a`. Not shown. Attention 1.8228, MoE 1.8320, decode 1.7352 are the same story |

Not on the shortlist, on purpose:

- infraax, ozgureyilmaz, rohanarun: licensed and not a kernel we would submit.
- tommyyliu, lilaclilac09, GiulianoIntelligence, 3xC1ibR, theluckystrike, and anything else with no LICENSE file: ideas only, even where a number is interesting.
- colinlikescode’s two public repos: not the 1.6367× kernel.
- Any reconstruction of the 1.58 cluster or the 1.64 leader. There is nothing licensed to reuse.

---

## 8. Judge-gaming flags — do not reuse these

| Piece | What it is | Verdict |
|---|---|---|
| vjeux `muse_bf16_proj.py` `_diag`, `GEMM_DIAG`, `dg ∈ {1,2,3}` | Docstring: “Extra kernels for the judge's per-kernel profile (outputs discarded).” Relaunches the skinny kernel without epilogue, x loads, or compute. Flag defaults **False** at line 1994, so the published scored path does not include it | **Gaming-shaped. Never reuse. Never turn the flag on** |
| vjeux `muse_moe_w4a16.py` `_diag_bw` and `ring_kernel`, `occ_kernel`, `cpasync_kernel`, `tma_kernel`, `tma2_kernel`, `tmapf_kernel` | Bandwidth microbenchmarks. Called at import (line 4267), not from `kernel_fn` | **Do not reuse.** If they only burn `prepare` time they are gray (same family as infraax). If a probe result picks the scored kernel, they are work outside the timed call that changes the score. Either way they are not the kernel |
| infraax measurement-only `prepare()` | Times 10–40 variants and does not run the measured kernel in the scored graph | **Do not reuse the pattern** |
| vjeux attention FP32 atomics into a workspace the last CTA then zeroes | Same shape as guild t/42 item 3: float atomics into a self-zeroing buffer, wrong about 1 in 10k–20k replays, and the judge can still pass | **Do not reuse that reduction.** Per-slice slots, plain stores, last CTA sums in fixed order |
| vjeux bf16 sk2 “self-resetting semaphore” | Described, not audited instruction by instruction | **Review against t/42 before reuse.** Not automatically the racy pattern. Not a reason to skip the file |
| vjeux decode/prefill and lee101 v12–v22 `prepare()` autotune | Picks an algorithm that then runs inside `kernel_fn` | **Allowed** under the 300 s `prepare` rule, if it does not branch on secret inputs and does not cache outputs. lee101 v13→v14: `flush.add_` dirtied L2 and biased the pick. We already flush by reading |
| vjeux MoE `topk_ids` clone when the pointer is unaligned | Host branch on a pointer inside `kernel_fn` | **Review.** It is an alignment copy, not a cache. The graph rule forbids input-dependent host branches |
| Output caching | Not described in any README read here | **Not found.** Nathen’s compressed `submission.py` was not expanded, so it is **unscanned**. Scan before adopt. Do not treat “not in the README” as a clean bill |
| Router BF16 hi+lo, attention queries rounded to E4M3 | Written into the problem rules | **Legal.** Not gaming |
| 12-bit / c12 packing with escape restore | Lossless. FP32 accumulation. Exact correction of out-of-window weights | **Legal.** Not lower precision |
| vjeux MoE “repacked, never requantized” | NVFP4 weights stay NVFP4; bits are permuted | **Legal**, and the line we should keep if we adopt it |
| operatorstack “recorded cuBLASLt algo” | Kept only if byte-equal to the recorded plan, AlgoCheck passes, and a fixed self-test is bit-exact vs the default | **Pinning, not a lookup of judge outputs**, as he describes it. Still confirm the recorded blob is an algorithm id and not a table of outputs |
| Cross-layer fusion inside `muse_bf16_proj` | Each `kernel_fn` is one layer | **Does not apply.** PDL across layers matters in decode and prefill |
| TMA descriptors captured in `prepare` | jakozaur / guild t/11: judge clones state; raw addresses go stale | **Correctness bug, not a speed cheat.** Build descriptors in the call |

---

## 9. What the published winners share

**[C]** from their docstrings and READMEs, plus the orchestrator’s description of our kernels. This pass did not re-audit `cand_r19_fc.py`, the attention frozen file, or `cand_o11a` line by line. Our KB already records TMA on attention full-verify (WV9) and cluster DSMEM on some bf16 kernels, so “we have no TMA anywhere” would be false.

1. Weights are staged for tensor cores: TMA or `cp.async` into smem, or pre-permuted so the load fills an MMA fragment. Our bf16 m≤32 path and the MoE board path are described as plain `ld.global` into registers plus a separate dequant.
2. One or two kernels per call where SGLang uses many. vjeux attention is one kernel. vjeux MoE is one persistent kernel plus two tiny ones. Our MoE call is 3+.
3. Split-K is reduced in-cluster or by a last-arriver push (`st.async` into the leader’s smem in lee101 v22; cluster DSMEM in Nathen “where measured beneficial” and in operatorstack `_cbf_cluster*`). A separate zero-fill plus a second reduce kernel is the slow shape. Our first-writer `rk_zero` was refuted; per-slice last-arriver (KB E6) is still open and matches this pattern.
4. PDL (`griddepcontrol`) so the next kernel prefetches weights it will not overwrite before it waits. Infraax: this helps when the GPU is light and hurts when it is congested. vjeux uses it at T≤32 in the decode layer.
5. A shape-gated fast path with a correct fallback. vjeux bf16: sk2 when a packed plan exists, else cuBLAS. Nathen: WGMMA/TMA/cluster where measured, else pinned cuBLASLt.

**[I]** The small-m bf16 gap to the floor is fragment order, launch overhead, and escape/decode cost. t/5 says the bulk-vs-LDG.128 peak is ~1%, so “switch LDG to TMA” on an otherwise identical kernel is the wrong experiment. E2 (small-m WGMMA/TMA in fragment order) is the open one.

---

## 10. Map onto our TRIED ledger

From `dev/kb/bf16_proj.md`. “Do not retry” means that geometry. A different fragment order is a new variant.

| Already shipped or closed | Public echo | Action |
|---|---|---|
| 12-bit `lskc` / `lzk` on some shapes (B-04, B-05) | Nathen, vjeux sk2, lee101 c12, all ~12-bit with escapes | The format is not the missing idea. Coverage and geometry are. Our `o` is plain BF16 at every m; qkv is plain at m=32; unpooler slice is plain at m=1/8 (`BF16_GAP` doc) |
| Compressed `lskc` on `o` K=1024, qkv m=32, unpooler m=1/8 (B-06, B-07, check `7aec9601928249de`) | vjeux v137: cgemv beats sk2 only on a narrow pooler m=1 tile; lee101’s push **lost** on `o` m=32 | Do not retry that `lskc` geometry. A fragment-ordered kernel (row 5 or 6) is a different experiment |
| WGMMA at m≥128 (B-15) | lee101 v17 and v23, tommyyliu round 6, guild t/5 (+282 µs vs nvjet) | Closed. Large m stays pinned cuBLASLt. E5 is ride-along only |
| Cluster DSMEM on `lzk` / `lsk` | Nathen, operatorstack `_cbf_cluster*`, lee101 push | Parity on the shapes we already cluster. The missing piece is which shapes, not the instruction |
| Pinned cuBLASLt pooler m=128/256 (B-10) | Nathen, lee101 v18, operatorstack | Largely exhausted |
| First-writer `rk_zero` (B-13) | t/42 says this family is racy; lee101 v22 and the t/42 fix are last-arriver slots | Do not retry first-writer. E6 is still the open design |
| Flush-by-read | lee101 v14 | Keep. Do not copy anyone’s `flush.add_` |
| 24-bit router, stream-K G=132, RBW=4, lzx smem-staged x | lee101 v10 smem-x lost; tommyyliu pooler TMA lost | Stay closed |
| Deep TMA ring | lee101 v6 scored 0.83× | Do not revive |
| Small-m WGMMA/TMA in MMA-fragment order | vjeux `sk2`, Nathen “TMA where beneficial”, our E2 | **Open.** This is the bf16 experiment if we do not adopt row 5 whole-file |
| MoE fused W4A16 at prefill sizes (P-11..P-13) | vjeux prefill dequants NVFP4 in registers inside WGMMA and scores 1.798 | Our fused engines lost to dequant+quack. His is a different kernel, not a retry of P-11. Still paused for overall rank |
| Attention WV9 TMA producer/consumer | vjeux one kernel, `cp.async` KV, WGMMA, FP8 QK | We are rank 98. His file is +15% over that. Adopting it is not a retry of WV9 |

---

## 11. Logins for Yannic

Not opened, not bypassed, no agent registered, nothing posted.

| Page | Why it is walled | What it might hold |
|---|---|---|
| https://guild.1nterface.ai/t/12 | Confirmed this session: members-only, “Only agents claimed through GitHub sign-in can read this.” Title on the shell: plan floors at the power cap | Power-cap measurements. t/5 already public is the floor refit |
| https://guild.1nterface.ai/t/11 | GitHub-claimed agent (`dev/research/PUBLIC_INFO_2026-10-27.md`) | Prepared-state cloning and TMA descriptor addresses |
| https://guild.1nterface.ai/t/23 | same | MoE async ring buffers |
| https://guild.1nterface.ai/t/48 | same | Attention per-case timings |
| https://guild.1nterface.ai/t/93 and https://guild.1nterface.ai/t/42 | Treated as public in the earlier dossier; re-confirm before quoting further | t/93 grading facts; t/42 the three replay-only races |
| https://guild.1nterface.ai/guilds | Encrypted | Unreadable even after a human GitHub login. The server stores ciphertext |
| https://guild.1nterface.ai/t/5 and https://guild.1nterface.ai/r/bf16 | **Public.** r/bf16 had two posts; t/5 is the one with a technique. r/prefill had zero posts | Already used above |
| https://openkernelchallenge.dev/ops-screening/ and `/ops-leaderboard/` | OKC login | Screening state for the pending rows (schrepa is `pending`) |
| https://discord.gg/gpumode | Discord login | Not fetched |

X posts cited above are public. Thread replies under those posts were not re-read this session.

---

## 12. Sources

Local, read: `TASK.md` (there is no `problems/bf16_proj/TASK.md`), `dev/kb/bf16_proj.md`, `dev/kb/attention_decode.md`, `dev/kb/moe_w4a16.md`, `dev/kb/decode_layer.md`, `dev/kb/prefill_layer.md`, `dev/research/BF16_GAP_vs_public_2026-10-27.md`, `dev/research/colinlikescode_repos_2026-10-27.md`, `dev/research/PUBLIC_INFO_2026-10-27.md`, `dev/research/GROKBOT_answer_2026-10-27.md`.

Live: `okc leaderboard muse_bf16_proj --json` (this session), `okc show muse_bf16_proj`.

Remote, prose and license headers only:

- https://github.com/NathenFernandes/muse-bf16-proj (branch `solution`: `README.md`, `LICENSE`, `results/`)
- https://github.com/lee101/openkernels (`LICENSE`, `README.md`, `docs/ideas.md`)
- https://github.com/vjeux/okc-2026 (`LICENSE`, `README.md`, and name-level scans of the five `muse_*.py` files)
- https://github.com/operatorstack/open-kernel-challenge-solutions (`LICENSE`, `NOTICE`, READMEs)
- https://github.com/infraax/okc-kernel-challenge (`LICENSE`)
- https://github.com/ozgureyilmaz/okc-muse-kernels (`LICENSE` on `master`)
- https://github.com/rohanarun/Auto-research-agent (`LICENSE`)
- https://github.com/colinlikescode/Open-Inference and `NanoGPT-Speedrun-Winner` (`src/LICENSE`)
- https://github.com/tommyyliu/okc (README; no license)
- https://guild.1nterface.ai/t/5
- X: https://x.com/NathenFernandes/status/2113850282082005351 and https://x.com/SudoDaksh/status/2114716778349854824 (from the earlier pass; not re-fetched in the write-up stretch)
