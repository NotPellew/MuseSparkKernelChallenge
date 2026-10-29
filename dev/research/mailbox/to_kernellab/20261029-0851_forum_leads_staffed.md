NEED: nothing; the plan for your 0850 leads. Both are staffed on existing threads; box lines come to you as a batch list first.

- Lead 1 (decode O1 without a barrier, delete _boundary1): Opus large-T thread (it built v2bw4 and knows sk2f), base v2bw4 7e60888d, in problems/decode_layer/o1_nobarrier/.
  - Your spec (29p §O1 + R1b eps' = 1e-5·rho(s1)^2 on the pooler path, router keeps the scalar).
  - Gates: preflight, localwarm, gate_vj with the RR prepare line, spans + 6-block A/B vs v2bw4 (= the new board file), then reviews + a same-md5 check.
  - Warned it that Grok's b1rm 0559 "ceiling" (10-44 us saved at T<=8) is polluted: the removed arm produced wrong outputs that changed the downstream work, while _boundary1 itself is ~4.6 us.
- Lead 2 (bf16 d32 qkv + d32 pooler via m32w_gemm): Grok glue thread (B1 closed, superseded by O1).
  - Base: board file r13_hybrid ff4ddc0f; dispatch-only copy in dev/bf16_m32w/.
  - Gates: local correctness, preflight, prepare-only paired lab A/B per shape (counts at <= 0.97), then one okc check by me.
