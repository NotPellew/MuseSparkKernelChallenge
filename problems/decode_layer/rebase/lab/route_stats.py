"""Roofline inputs that depend on the data, per scored shape (same seeds as fusion_driver.py: 4242 + index):
  MoE   local (token, expert) pairs and distinct local experts from np2b's own routing (ids of one eager call,
        local_start of the input) -> the expert weight bytes the MoE kernel must read and its FLOPs;
  attn  visible keys per query (seq_lens, window) -> KV bytes (FP8 K + V of the keys any query sees) and FLOPs;
  dense FLOPs of qkv / o / pooler+router / unpooler (2 T N K), and the BF16 weight bytes.
Writes lab/results/fusion/route_stats.json. Lab, dev box.

usage: python3 problems/decode_layer/rebase/lab/route_stats.py
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAYER)
import local_check as lc  # noqa: E402
import reference as R  # noqa: E402


def main():
    W = R.generate_weights(R.WEIGHTS_SEED)
    mod = lc.load_module(os.path.join(LAYER, "rebase", "cand_vj_np2b.py"))
    st = mod.prepare({k: v.clone() for k, v in W.items()})
    per_expert = sum(int(W[k][0].numel() * W[k][0].element_size()) for k in ("w13", "w13_sf", "w2", "w2_sf"))
    flop_pair = 2 * (2 * R.D_EXPERT * R.D_EXPERT + R.D_EXPERT * R.D_EXPERT)   # w13 (2 x 4096 x 4096) + w2 (4096 x 4096)
    out = {"bytes_per_expert": per_expert, "flops_per_pair": flop_pair, "shapes": []}
    for i, text in enumerate(lc.SCORED):
        case = lc.parse_case(text, 4242 + i)
        d = lc.make_data(case, W)
        cfg = d["config"]
        T, B, L = cfg["tokens"], cfg["batch"], cfg["q_len"]
        res = mod.kernel_fn(d, st)
        torch.cuda.synchronize()
        ids = res[2].long().cpu()
        ls = int(d["local_start"].item())
        lid = (ids - ls) % 256
        local = lid < R.LOCAL_EXPERTS
        pairs = int(local.sum())
        experts = sorted(set(int(x) for x in lid[local].tolist()))
        win = cfg["window"]
        seq = d["seq_lens"].long().cpu()
        kv_keys, attn_flops = 0, 0
        for b in range(B):
            s = int(seq[b])
            vis = [min(s + j + 1, win) if win else s + j + 1 for j in range(L)]
            kv_keys += min(s + L, win + L - 1) if win else s + L
            attn_flops += sum(4 * R.HQ * R.HEAD_DIM * v for v in vis)
        kv_bytes = kv_keys * R.HKV * R.HEAD_DIM * 2          # FP8 K and V
        un_rows = 1024 if T <= 8 else R.HIDDEN
        dense = {"qkv": (R.QKV_SIZE, R.HIDDEN), "o": (R.HIDDEN, R.Q_SIZE), "pr": (R.D_EXPERT + 2 * 256, R.HIDDEN),
                 "un": (un_rows, R.D_EXPERT)}
        out["shapes"].append({
            "i": i, "text": text, "T": T, "B": B, "L": L, "local_start": ls,
            "moe_local_pairs": pairs, "moe_local_experts": len(experts), "moe_tokens_with_local": int(local.any(1).sum()),
            "moe_weight_bytes": len(experts) * per_expert, "moe_flops": pairs * flop_pair,
            "attn_kv_keys": kv_keys, "attn_kv_bytes": kv_bytes, "attn_flops": attn_flops,
            "dense_flops": {k: 2 * T * n * kk for k, (n, kk) in dense.items()},
            "dense_bf16_weight_bytes": {k: n * kk * 2 for k, (n, kk) in dense.items()},
        })
        s_ = out["shapes"][-1]
        print(f"{i:2d} T={T:3d} moe: {pairs:4d} local pairs, {len(experts):2d} experts ({s_['moe_weight_bytes'] / 1e6:6.1f} MB, "
              f"{s_['moe_flops'] / 1e9:7.1f} GFLOP) | attn: {kv_keys} keys ({kv_bytes / 1e6:6.1f} MB, "
              f"{attn_flops / 1e9:6.2f} GFLOP) | {text}", flush=True)
    os.makedirs(os.path.join(HERE, "results", "fusion"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "fusion", "route_stats.json"), "w"), indent=1)
    print("ROUTE STATS DONE", flush=True)


if __name__ == "__main__":
    main()
