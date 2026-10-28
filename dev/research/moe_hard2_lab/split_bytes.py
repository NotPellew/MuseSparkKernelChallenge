"""Bytes actually streamed per scored shape, as dispatched (read-only, no kernel build).

Why this exists: the efficiency review's first byte table counted every touched expert once, which
under-counts the MID band. MID is the only build with OKC_SPLIT=1, and a split job re-streams the
expert (cand_vj_hard2.py line 766), so an expert with > SK_T = 8 routed tokens costs two passes.
At bs16 exactly two experts exceed 8 (histogram [16, 10, ...]) => 11 passes for 9 experts =
+22 % bytes. That, not a stall, is why bs16 looked 40 % off its own bandwidth trend.

usage: OKC_MEM=6G dev/gpurun .venv/bin/python dev/research/moe_hard2_lab/split_bytes.py
"""

import sys

sys.path.insert(0, "problems/moe_w4a16")
import torch  # noqa: E402
import reference  # noqa: E402

WB = 8192 * 4096 / 2 + 8192 * 256 + 4096 * 4096 / 2 + 4096 * 256  # w13+w2 codes+scales, bytes/expert
SK_T = 8  # cand_vj_hard2.py OKC_SKT: max tokens of a skinny job
STAGE_B = 36864  # 32 KiB codes + 4 KiB scales
SCORED = [(1, "decode 1"), (8, "verify 1"), (16, "decode 16"),
          (32, "decode 32"), (128, "verify 16"), (256, "verify 32")]

print(f"bytes/expert {WB / 1e6:.2f} MB ; stages/expert {WB / STAGE_B:.0f}")
for bs, load in SCORED:
    d = reference.generate_input(bs, "ep8", seed=4242 + bs, dist="normal")
    ids = d["topk_ids"]
    loc = ids[(ids >= 0) & (ids < 32)]
    cnt = torch.bincount(loc, minlength=32)[:32]
    tou = cnt[cnt > 0]  # tokens per touched local expert
    mid_passes = int(((tou + SK_T - 1) // SK_T).sum())  # split jobs, each re-streaming
    print(f"bs={bs:3d} {load:9s} experts={tou.numel():2d} slots={int(tou.sum()):4d} "
          f"hist={sorted(tou.tolist(), reverse=True)} "
          f"main_MB={tou.numel() * WB / 1e6:7.1f} mid_MB={mid_passes * WB / 1e6:7.1f} "
          f"main_stages/CTA={tou.numel() * WB / STAGE_B / 132:6.1f} "
          f"mid_stages/CTA={mid_passes * WB / STAGE_B / 132:6.1f}")
