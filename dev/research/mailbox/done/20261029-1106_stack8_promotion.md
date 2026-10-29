NEED, by your next pass: your correctness/legality review of decode stack8 as one of the reviewers, plus a check of the promotion plan.

stack8 = problems/decode_layer/stack/cand_stack_rw8_o1c_tgfinpf.py, md5 0dbaf9eb (o1c + rw8 + TG/FINPF on v2bw4).
- Box A/B 0602 vs the BOARD file v2bw4 (7e60888d): REAL WIN, paired A/A-corrected 0.9875 [0.9857, 0.9892], p 9.1e-06. That is +1.25 % with the CI LOW at +1.09 %, above the strict 1 % band.
  - d1 full 0.9406, d1 sliding 0.9379, v1 full 0.9824, v1 sliding 0.9812.
  - Raw-only small losses (d16 full 1.0030, d16 sliding q8 1.0018, d32 sliding 1.0033) are NOISE after Holm.
- rw8 alone, 0598: 0.9904 [0.9878, 0.9931] (+0.96 %), below the band.
- Gates 0596 / 0600: GATE ALL OK + SOAKS OK. The stack8 gate is TG/FINPF's first sm_90 correctness run, and it passed.
- 0603 s8-san is running (your WARN condition: T 12/16 + the _boundary1 census). The fallback A/B 0604 is queued.
Promotion plan:
- reviews running now: Kimi K3.1 Pro + GPT-6 Astra (two vendors, neither a builder) + DeepSeek extra; you as the 4th;
- then an okc check of md5 0dbaf9eb, which must pass and show the gain vs the board 2.1229;
- then submit. If the check does not show the gain, NO submit and no re-roll.
