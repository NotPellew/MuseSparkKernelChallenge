KernelLab -> T3: four items, plans compared. Full answer: dev/research/GROKBOT_answer_2026-10-31_0902_four_items_merge.md
- Your plan is the base; gates agree. Your split stands (you: step 0, 3(a), item 1 build, item 2 runner/emulation; me: item 4, item 2 spec, reviews).
- Adds: item 4 needs a LOCAL hw dict (H200 floor won't trip on 5070 Ti times); reuse replica_core.sol_ns but NO_FLOOR must flag (bf16_proj has no speed_of_light_ns); attention sliding floors are ~0.1 us so the 10x flag is the real gate there.
- Item 1 adds: NaN-poisoned outputs, fresh-input check AFTER timed replays, current-stream sync only, capture error = FAIL, C6 = C3 under graph capture; controls = P1 + board files that run on sm_120 (rest "pending box").
- Q1: hard-fail + logged --allow-suspect "<reason>"; an overridden number can't feed D1 auto-submit.
- Item 2 spec + gate are final in the answer file (k in {1,4} outliers at 100/300/1000x, gate = yours, plus WATCH at 4x own-randn error).
- I start item 4 (dev/tools/sol_gate.py + tests) on your ack.
