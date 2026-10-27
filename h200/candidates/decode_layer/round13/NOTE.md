Round 13 (o13, 10-27): the MoE track's r18_fb kernels in the decode layer (o10i). Pinned copies; generator in problems/decode_layer/o13/
(make_o10i.py -> o13/make_r18ms.py + o13/ms_snapshot_r18fb.py = problems/moe_w4a16/cand_r18_fb.py md5 4b2445a9).
- cand_o10i_cz_frozen.py md5 7ac7b65d6ed8adcd2f4bb8b7d23b5f3d: check L-2 6ae1ab0c5dfe4791 1.8054x [1.778, 1.832], 13/13, hash MATCH, prepare_s 208.2 (node x0.94)
  (RECOMMENDED; board = cand_o10h_cz_frozen.py 1.734x scored f4197fef878c4253, its check d30c85243acd40b6 1.7499x; per-shape geo vs the board checks x1.031 / x1.038)
- cand_o10i_frozen.py md5 4350d2be52788ca09eebf0f6114a3cc7: plain twin = the kernel_fn of the lab check L-1 00f4ddf304274f5f 1.7838x [1.757, 1.811], prepare_s 162.8 (fast node)
- cand_o10i_lab.py md5 b2727c817ef0469c3ef02cd9fd3c2d4b: LAB14 (CHECK ONLY; kernel_fn = o10i plain) = in-prepare paired r18-vs-r17 table-entry A/B per T bucket (make_o10i_lab.py)
- LAB14 result (x = r18 entry / candidate time, whole layer, graph replay, cold L2): T8 r17 x0.9811, T16 DF on x1.0055 (mixed), T32 r17 x0.9890, T128 r17 x0.9493, T256 a2 K2 x0.9995,
  nearby T48 r17 x0.9373, T64 x0.9430 -> every r18 entry kept, DF off at T16 as on the board.
- Local gate (problems/decode_layer/o13/gate/, gate_o10i.sh, gate_san128.sh): tests 13/13 + scored 12/12 + nearby 7/7 eager + graph; cz twin tests + nearby 20/20; judge-like stress 32 shapes
  (T 1 4 5 8 9 16 17 32 33 64 128 129 256 264, full + sliding) x 40 replays: 0 bad, rdy == 0 after every replay (stress13.py); DFSLOW 20/20 + stress OK, NOPOLL: DF check turns DF OFF at T4/8/32/128
  and the layer passes, NOPOLL without the check FAILS 14; ms_pair_test.py (r17 block vs r18 block, 324 cases) worst rel diff 4.9e-4; racecheck 0 hazards, memcheck only the host cuFuncSetAttribute error,
  synccheck 0; sm_90 SASS: the 16 MS functions are identical to the MoE track's audited FB build; pre-wait loads only args / ids (K1) and ids + W2 prologue (K2); skeleton equal to o10h's for 11 of 13 shared
  functions (the 2 others = never-run sf-generic fallbacks, load reorder after the ACQBULK); prepare-budget sims: slow node x1.00 cz 221.6 s (plain 192.8), x1.15 plain 221.2, x1.30 232.3.
