# Judge checks log (okc check / run): purpose and numbers

Rules:
- Yannic, 2026-10-29 06:17 CET: use spare checks for data (judge-noise baselines, judge double-checks of box wins, judge profiles).
- Yannic, 2026-10-29 ~05:22 UTC: an okc check of the exact file ALWAYS runs before a submit.
- Keep ~3 checks per problem per day for promotions.
- Identical code returns its cached result (TASK.md), so noise baselines use byte-distinct copies in dev/judge_checks/copies/ (one trailing comment line). They are never submitted.
- Per-shape numbers live in the profile .txt/.json written beside the checked file (`<file>.<job>.txt`). This log only keeps the purpose and the headline.

| date (UTC) | job | kind | problem | file (md5) | purpose | result |
|---|---|---|---|---|---|---|
| 10-28 11:28 | cb5a68718d314a0d | check | moe | rebase/cand_vj_hard5.py (b5569bc7) | promotion check of hard5 | 2.3197x; bs1 median 27.31 us |
| 10-28 12:10 | 5c409ff9d51f4248 | run | moe | rebase/cand_vj_hard5.py (b5569bc7) | submit (board row until 10-29) | 2.3197x; bs1 median 28.93 us |
| 10-28 20:08 | 95fec00015464680 | check | decode | gemm_largeT/cand_gld_h.py | promotion data for gld_h | 2.0960x |
| 10-29 05:01 | 77a118a30d1847dd | check | moe | unitready/cand_push_c1.py (91fa031c) | promotion check of c1 | 2.3033x [2.2688, 2.3379]; bs16 1.876x (the WGS switch is judge-negative); bs1 median 32.29 us |
| 10-29 05:15 | 484c98915dbc4045 | run | moe | unitready/cand_push_c1b.py (832a2eae) | submit WITHOUT a prior check (rule deviation, see okc working agreement) | 2.3226x [2.2877, 2.3574], new board row; bs1 median 27.97 us |
| 10-29 05:24 | 1bc9e712fa4b4b96 | check | decode | gemm_largeT/cand_gld_hw2.py (408fee1e) | data for Yannic's gld_hw2 freeze decision (never checked before) | 2.0928x [2.0614, 2.1242], 13/13. Same-day np2b baseline 2.0957, so no judge-visible gain (box A/B +0.4 %); above the board row 2.0813 (a low np2b draw) |
| 10-29 05:24 | 70c8c4c955594c02 | check | decode | copies/cand_vj_np2b__n20261029a.py (73a029ad = np2b board file + comment) | same-day judge baseline for gld_hw2 / decode noise | 2.0957x [2.0643, 2.1272], 13/13. np2b judge draws so far: 2.0813 (run e617b3e2), 2.0987 (check 11b90b2d), 2.0957 |
| 10-29 05:24 | f41edf969c9f4a71 | check | moe | copies/cand_push_c1b__n20261029a.py (750ce516) | MoE judge noise: c1b repeat | 2.3369x; bs1 median 27.1 us |
| 10-29 05:24 | 173b50a563b74baf | check | moe | copies/cand_vj_hard5__n20261029a.py (ca281574) | MoE judge noise: hard5 repeat, same day as c1b | 2.3314x; bs1 median 32.7 us |

## Observations

- Judge bs1 (MoE) per-run spread is large for the same code: c1 and c1b share a byte-identical bs1 build (TINY sass 19cf26d2195cc141), yet read 32.29 vs 27.97 us. hard5 read 27.31 / 28.93 us. One judge reading cannot confirm or refute a ~3 % bs1 effect.
- Box wins can fail to transfer when they depend on the routing draw: c1's bs16 win existed only on the default vj_ab seed (see infra.md, "vj_ab seed trap").
- MoE judge draws (score; bs1 median us):
  - hard5: 2.3197 (27.3 / 28.9 over two runs), 2.3314 (32.7);
  - c1b: 2.3226 (28.0), 2.3369 (27.1);
  - c1: 2.3033 (32.3).
  bs1 looks bimodal (~27-29 vs ~32-33 us) per judge run. The same-day pair c1b - hard5 is +0.24 %, inside noise but consistent with the box (+0.45 % on judge shapes).
- Decode judge draws for np2b: 2.0813 / 2.0987 / 2.0957, spread ±0.4 %. gld_hw2 2.0928 shows no judge-visible gain over the same-day np2b (−0.14 %), against the box A/B's +0.4 %.
