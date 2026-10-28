# Questions saved for Yannic (while away, from 2026-10-27 23:57 UTC)

Yannic: "Continue working on promising leads independently for the time being and save questions for me."
Newest at the bottom. Each item: the question, why it matters, the recommended answer, and what is blocked meanwhile.

1. **Sleep blockers (when you're back).** Besides your terminal `systemd-inhibit`, two user units I started are also
   active: `systemctl --user stop okc-nosleep-logind okc-nosleep-gnome` turns them off. Nothing is blocked.
2. **Submits.** Nothing is submitted without you. Files that pass efficiency review + two correctness reviews are
   listed here with their scores, and wait for your go.
   - **decode_layer — NEW candidate `problems/decode_layer/rebase/cand_vj_np1b.py` (md5 5e530be3)** = np1 + K6 (global proxy fence on the WGS MoE activation handoff, used at T32/T128/T256) + K7 (empty-chunk fix). Check `d0f244ec08ab45af` **2.0721×** (np1 2.0695×; board row 1.8253× → +13.5 %). Block A/B vs np1: NOISE. np1 was reviewed clean ×2 + efficiency; np1b delta reviews: DeepSeek **CLEAN WITH NITS** (diff = exactly K6+K7, SASS +20 global proxy fences, K7 zero path verified; efficiency NOISE); Kimi **CLEAN**. **np1b passed all gates → ready. Recommended: submit np1b** (`okc submit problems/decode_layer/rebase/cand_vj_np1b.py`). Recommended once those are clean: **submit np1b** (not np1). Next: np2 = np1b + v18 at T65–256 (+0.69 % measured in lab), being measured.
   - **moe_w4a16 `problems/moe_w4a16/rebase/cand_vj_hard2.py` (md5 4fdf3674)**: vjeux v216x + hardening incl. the non-aligned WS_JOIN fix (Grok). Check `37b6ba05f30f4ce0` **2.2984×** vs board 1.930× (+19 %). Reviews running (efficiency DeepSeek; correctness Kimi + GPT-6 Astra); paired A/B vs base: **REAL LOSS 1.0112** (bs1/8/16/256) → reopened; plus **BLOCKER** from GPT-6 Astra (missing global proxy fence on WGS handoff, uninitialised job count on an empty 384-chunk tail e.g. M=385, FP32-dequantized fallback weights violate the storage rule). Grok fixes all in hard3.
   - **attention_decode `problems/attention_decode/rebase/cand_vj_hard.py` (md5 87b4ea6f)**: vjeux + hardening (Grok). Check `300271652ea243a0` **2.5678×** vs board 2.2469× (+14 %). Reviews running (efficiency Gemini Flash; correctness Gemini Argon + DeepSeek); paired A/B: **REAL LOSS 1.0076** (B1 full, B32 sliding) → reopened the same way. Recommended: submit once both correctness reviews are CLEAN. Blocked meanwhile: the decode board row (overall rank).
3. **Old on-demand VM `plum-chicken-instance-5`** (stopped, disk still billing): delete it? Recommended: yes, the
   preemptible okc-h200p replaces it. Blocked: nothing.
4. **Provider limits hit (FYI, nothing blocked):** Codex/GPT-6 (usage limit until 06:02) and Google AI Studio (Gemini 4 Argon via `google/` — monthly spending cap reached). I switched those reviews to Kimi / DeepSeek. Raise the AI Studio cap only if you want Argon back.
