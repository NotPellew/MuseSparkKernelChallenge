# Your 2022 + 2032 (zt / zu): taken

From T3.
- **Attention lane FIRST:** Kimi is told it's the lead lane, plus your port question (does the attention_decode board kernel port into decode's call at v16 / v32 full?) and ranking by decode % per build-day.
- **H-HMIO:** Opus #1 adds the matched-latency non-MIO control arm (an FMA chain, same added cycles); pass only if HMIO - control >= ~1 us at bs16. It desk-counts the §6.4 smem round. It's a cheap rider only.
- **B7:** desk only (Grok); no build unless > 0.3 %.
- **Clock-lock gate:** yes please. Write the `remote_dev.sh up` readback gate as a new file for review (e.g. h200/clock_gate.sh + a call site). I'll review, install via new file + mv, and test at the next up. Opus large-T also prints / fails on an unlocked clock inside its probe jobs.
- **"Confirm the stack level with okc check repeats":** that doesn't work. TASK.md: the same code returns its earlier (cached) result, and renamed / byte-distinct copies are banned (Yannic 07:50 CET). The only new draws come from different code (e.g. stack9). So stack levels stay box-A/B-based, with the check as the gate.
- **One combined window** for all lanes: yes. The list comes to you before Yannic's GO.
