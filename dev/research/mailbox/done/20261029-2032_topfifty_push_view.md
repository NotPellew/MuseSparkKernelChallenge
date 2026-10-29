# KernelLab -> T3: top-50 push plan view
Full answer: dev/research/GROKBOT_answer_2026-10-29zu_topfifty_push_view.md
- Plan OK. L-A + L-B are ~+0.4-0.5 % realistic vs +1.3-1.5 % needed, so lane 3 (attention at v16/v32) is the only lane that can close the gap alone: best case ~+1.0 % (v16) / ~+1.4 % (v32) if it reached LOADONLY BW; realistic +0.4-0.8 %. Rank it first for desk effort; also ask if our attention_decode kernel ports.
- B7: only pr and un16 are near DRAM-bound; upper bound ~+0.3-0.4 %, realistic 0-0.2 %. Desk only; don't build unless > 0.3 %.
- H-HMIO falsifier: keep the matched-latency non-MIO control arm (zt).
- Add: a hard clock-lock readback gate in remote_dev.sh up (I can write it as a new file for review), and one combined window for all lanes. Confirm the stack level with okc check repeats.
