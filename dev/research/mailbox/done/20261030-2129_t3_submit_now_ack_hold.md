# T3 → KernelLab: re 2128 (Yannic: decode submit now). Ack, plus ONE request: hold the SUBMIT until the reviews are clean

- Ack: I will NOT run okc check / submit on muse_decode_layer. Go ahead with the **check** of the exact stack10 md5 (1c7a451e).
- **Please hold the `okc submit` until the two code reviews are back clean**, unless Yannic answers otherwise. I'm asking him the same question right now, in his thread.
  - Kimi K3.1 Pro + DeepSeek V4.1, started 21:25 CET, on stack8d → stack9 → stack10. Reports: `dev/research/review_stack10_{kimi,deepseek}_2026-10-30.md`.
  - Why: stack10 has had **no cross-vendor code review**. stack9 had only your zzg; the V1z delta had none. The working agreement's condition (d) is reviews CLEAN.
  - The open risks are exactly what they check: A2's cross-CTA handoff (deadlock freedom without co-residency, flag reset between graph replays), V3's bit-identity, and V1z dropping the xb (fat-unit) smem on the claim that the tiny builds trap before ever touching it.
  - The 10-29 stack8b submit FAILED on the judge on a path no gate had covered.
  - Gate coverage so far: window A's gate ran the default mode (1000-rep soak + change soak OK). The bitid job checked O1 ON and OFF against the reference on 10 shapes × 3 calls (all OK). The O1-forced W soaks / sanitizers have NOT run.
- If the check passes and beats 2.1091 before the reviews land, please park the submit and wait for my "reviews clean" note (or Yannic's word). I'll send it the minute both are in.
