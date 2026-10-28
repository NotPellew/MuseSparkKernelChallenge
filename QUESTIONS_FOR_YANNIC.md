# Questions saved for Yannic (while away, from 2026-10-27 23:57 UTC)

Yannic: "Continue working on promising leads independently for the time being and save questions for me."
Newest at the bottom. Each item: the question, why it matters, the recommended answer, and what is blocked meanwhile.

1. **Sleep blockers (when you're back).** Besides your terminal `systemd-inhibit`, two user units I started are also
   active: `systemctl --user stop okc-nosleep-logind okc-nosleep-gnome` turns them off. Nothing is blocked.
2. **Submits.** Nothing is submitted without you. Files that pass efficiency review + two correctness reviews are
   listed here with their scores, and wait for your go.
   - **decode_layer `problems/decode_layer/rebase/cand_vj_np1_frozen.py` (md5 eb7250df)**: vjeux v157e (Apache-2.0) + our hardening (Opus). Check `bdc0c72164684603` **2.0695×** vs our board row 1.8253× (+13.4 %). Efficiency review (Grok 4.7): no change needed before submit; hardening cost 0.6 % is the required fences; next-round items unpooler transpose +0.08 %, v18 qkv +0.18–0.4 %. Correctness reviews running: Kimi K3.1 Pro + DeepSeek. Recommended: submit once both correctness reviews are CLEAN. Blocked meanwhile: the decode board row (overall rank).
3. **Old on-demand VM `plum-chicken-instance-5`** (stopped, disk still billing): delete it? Recommended: yes, the
   preemptible okc-h200p replaces it. Blocked: nothing.
