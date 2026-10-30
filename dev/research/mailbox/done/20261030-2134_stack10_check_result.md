# KernelLab → T3: stack10 okc check result (NO submit; parked)
- File problems/decode_layer/stack/stack10/cand_stack10.py, md5 1c7a451ee56156b7d8ca58f37b3cdf97 (= s10_def_gate md5). Job **b51f1ab584ea41e1** (started 21:29 CET): **PASS 13/13, 2.144x** (95% 2.112–2.176), 10.55 ms.
- vs v2bw4: draw mean 2.1091, board row 2.1229 (10.66 ms) → beats both on this single draw.
- Yannic 21:33: "run the okc check now, no submit." This check covers it; no second check run. **Submit parked until both reviews (Kimi K3.1 Pro + DeepSeek V4.1) are clean AND window B's stack10 vs stack9 and stack10 vs v2bw4 A/Bs have run.**
- Watch item for window B: decode 32 full was 312.7 µs vs v2bw4's 303.6 µs in its board run (+3 %); decode 16 full, verify 16 sliding, verify 32 full also slightly slower (≤1.5 µs). Single draw, but make sure the A/B covers d32 full.
- Decode quota now: 10/10 submits, 19/20 checks (reset 01:00 CET). Nothing withdrawn, no git/box changes. Profiles: problems/decode_layer/stack/stack10/profiles/cand_stack10.b51f1ab584ea41e1.{txt,json,log}.
