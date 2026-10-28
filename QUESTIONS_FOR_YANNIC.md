# Questions saved for Yannic (while away, from 2026-10-27 23:57 UTC)

Yannic: "Continue working on promising leads independently for the time being and save questions for me."
Newest at the bottom. Each item: the question, why it matters, the recommended answer, and what is blocked meanwhile.

1. **Sleep blockers (when you're back).** Besides your terminal `systemd-inhibit`, two user units I started are also
   active: `systemctl --user stop okc-nosleep-logind okc-nosleep-gnome` turns them off. Nothing is blocked.
2. **Submits.** Nothing is submitted without you. Files that pass efficiency review + two correctness reviews are
   listed here with their scores, and wait for your go.
   - **decode_layer `problems/decode_layer/rebase/cand_vj_np1_frozen.py` (md5 eb7250df)**: vjeux v157e (Apache-2.0) + our hardening (Opus). Check `bdc0c72164684603` **2.0695×** vs our board row 1.8253× (+13.4 %). Efficiency review (Grok 4.7): no change needed before submit; hardening cost 0.6 % is the required fences; next-round items unpooler transpose +0.08 %, v18 qkv +0.18–0.4 %. Correctness #1 Kimi K3.1 Pro: **CLEAN WITH NITS** (no blocker; nits: prepare deadline not a hard 300 s cap (judge prepare 94.8 s), untested coop modes 0/2 and non-PRMT MoE fallback, upstream attention aligned barriers remain). Correctness #2 DeepSeek V4.1: **CLEAN WITH NITS** (no blocker; its "no soak of the frozen file" note is wrong: H200 soak job 0059 and forced-fallback gate 0068 are on the frozen file). **Both correctness reviews clean → ready. Recommended: submit** (`okc submit problems/decode_layer/rebase/cand_vj_np1_frozen.py`); 7 decode checks left today.
   - **moe_w4a16 `problems/moe_w4a16/rebase/cand_vj_hard2.py` (md5 4fdf3674)**: vjeux v216x + hardening incl. the non-aligned WS_JOIN fix (Grok). Check `37b6ba05f30f4ce0` **2.2984×** vs board 1.930× (+19 %). Reviews running (efficiency DeepSeek; correctness Kimi + GPT-6 Astra); paired A/B vs base: **REAL LOSS 1.0112** (bs1/8/16/256) → reopened to find avoidable cost; required safety fixes stay (Grok building per-hunk A/B → hard3).
   - **attention_decode `problems/attention_decode/rebase/cand_vj_hard.py` (md5 87b4ea6f)**: vjeux + hardening (Grok). Check `300271652ea243a0` **2.5678×** vs board 2.2469× (+14 %). Reviews running (efficiency Gemini Flash; correctness Gemini Argon + DeepSeek); paired A/B: **REAL LOSS 1.0076** (B1 full, B32 sliding) → reopened the same way. Recommended: submit once both correctness reviews are CLEAN. Blocked meanwhile: the decode board row (overall rank).
3. **Old on-demand VM `plum-chicken-instance-5`** (stopped, disk still billing): delete it? Recommended: yes, the
   preemptible okc-h200p replaces it. Blocked: nothing.
