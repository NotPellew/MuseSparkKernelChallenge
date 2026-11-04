"""analyze.py --replay (8xH200 node, judge image, one GPU, after the servers stopped; report only): per (EP offset,
layer) whose weights were verified, stock Marlin and the candidate module are rebuilt from those exact weights and run
on every arm's captured inputs, so stock / candidate / exact model O / stock-scale model Os meet on IDENTICAL inputs.
The stand-in layer, post-expert norm and stock wrapper are box/m0_box.py's (make_layer / make_norm / marlin_stock, the
qualification batch's own); the candidate is loaded by path from out_<variant>/overlay. The candidate needs SM90."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refmath as R  # noqa: E402


def _box():
    sys.path.insert(0, str(HERE.parent))
    import m0_box
    return m0_box


def _candidate(variant: str):
    path = HERE.parents[1] / f"out_{variant}/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py"
    spec = importlib.util.spec_from_file_location(f"msfm_replay_{variant}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _box_weights(t: dict, dev) -> dict:
    """m0_box's weight dict (local experts) from the verified tensors."""
    w, gs = t["weights"], t["gs"]
    u8 = lambda k: w[k].contiguous().view(torch.uint8).to(dev)  # noqa: E731
    return {"w13": u8("gate_up_proj"), "w13_sf": u8("gate_up_proj_weight_scale").view(torch.float8_e4m3fn),
            "w13_gs2": gs["gate_up_proj_weight_scale_2"].float().to(dev), "w2": u8("down_proj"),
            "w2_sf": u8("down_proj_weight_scale").view(torch.float8_e4m3fn), "w2_gs": gs["down_proj_weight_scale_2"].float().to(dev)}


def _compare(stock, cand, o, os_, captured) -> dict:
    out = {"stock_vs_O": R.bit_share(stock, o), "stock_vs_Os": R.bit_share(stock, os_), "rel_stock_vs_O": R.rel_l2(stock, o)}
    d_o = stock.view(torch.int16) != o.view(torch.int16)
    d_os = stock.view(torch.int16) != os_.view(torch.int16)
    out["recovery_stock"] = int((d_o & ~d_os).sum()) / int(d_o.sum()) if int(d_o.sum()) else None
    out["stock_replay_vs_captured"] = R.bit_share(stock, captured)
    if cand is not None:
        out.update(cand_vs_stock=R.bit_share(cand, stock), cand_vs_O=R.bit_share(cand, o), cand_vs_Os=R.bit_share(cand, os_),
                   rel_cand_vs_stock=R.rel_l2(cand, stock), row_cand_vs_stock=R.worst_row(cand, stock),
                   cand_replay_vs_captured=R.bit_share(cand, captured))
    return out


def run(kept: dict, *, variant: str) -> dict:
    """kept: (arm, process dir, layer) -> analyze.py's tensors for that (process, layer)."""
    B = _box()
    dev = torch.device("cuda")
    mod = _candidate(variant) if torch.cuda.get_device_capability() == (9, 0) else None
    groups = {}
    for (arm, _proc, L), t in kept.items():
        groups.setdefault((t["offset"], L), []).append((arm, t))
    res = {"variant": variant, "candidate_built": mod is not None, "layers": {}}
    for (offset, L), entries in sorted(groups.items()):
        t0 = entries[0][1]
        w = _box_weights(t0, dev)
        pn = t0["postnorm"]
        eff = pn["eff_bf16"].to(dev)
        stock = B.marlin_stock(w, eff, offset)
        cand, cand_note = None, None
        if mod is not None:
            norm = B.make_norm(pn["weight"].to(dev), eps=float(pn["eps"]))
            if not torch.equal(norm._get_effective_weight().detach().to(torch.bfloat16), eff):
                cand_note = "rebuilt post-expert norm differs from the captured effective weight"
            else:
                fast = mod.prepare_layer(B.make_layer(w, offset, norm), group_size=16)
                cand = (lambda x, ids, tw: mod._run(fast, x, ids, tw)) if fast is not None else None
                cand_note = None if fast is not None else "candidate prepare_layer fell back to stock"
        per_arm = {}
        for arm, t in entries:
            x, ids, tw = t["x"].to(dev), t["ids"].to(dev), t["tw"].to(dev)
            ys = stock(x, ids, tw).cpu()
            yc = cand(x, ids, tw).cpu() if cand is not None else None
            per_arm[arm] = _compare(ys, yc, t["O"], t["Os"], t["out"])
        res["layers"][f"off{offset}/L{L:02d}"] = {"arms": per_arm, "candidate": cand_note or "ran"}
        print(f"REPLAY off{offset} L{L}: " + "; ".join(f"{a}: cand~stock {v.get('cand_vs_stock')}, stock~O {v['stock_vs_O']:.4f}, "
                                                      f"stock~Os {v['stock_vs_Os']:.4f}" for a, v in per_arm.items()), flush=True)
        del stock, cand, w
        torch.cuda.empty_cache()
    return res
