#!/usr/bin/env python3
"""L59.r2 analysis, part 2 (CPU only, real weights of layer 59 / global expert 81 = rank 2 local 17; no GPU, no sm_90a).
  OKC_NOLOCK=1 OKC_MEM=8G dev/gpurun .venv/bin/python -I serving/m0_20261104_gate/l59r2/trace_l59r2.py --weights /var/tmp/l59r2_w_XXXX
1. Rebuilds the self-test's iso32 input row 17 (seed 7032, CUDA generator) with philox.py, and its slot-0 weight.
2. Runs the FROZEN module's own oracle (`_oracle_expert`, FP64, md5 36e9d2b9) on it and requires the result to equal the
   retained oracle row bit for bit (all 4096 elements): that proves the inputs and weights are the box's.
3. Traces the dominant channel 401 through the oracle's rounding points (GEMM1 -> bf16, silu*up -> bf16, GEMM2 acc ->
   stock-first bf16 -> x global scale -> bf16, x gain, RMS norm, x tw -> bf16) and tests single one-step changes at each
   intermediate point against the retained M0d / stock rows."""
from __future__ import annotations
import argparse, hashlib, importlib.util, itertools, json, sys, types
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import philox as P  # noqa: E402
REPO = HERE.parents[2]
MODULE = REPO / "serving/m0_20261103/out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py"
assert hashlib.md5(MODULE.read_bytes()).hexdigest() == "36e9d2b9711455b78be3d1de0f9525e4"
spec = importlib.util.spec_from_file_location("msfm_frozen_l59r2", MODULE)
M = importlib.util.module_from_spec(spec)
sys.modules["msfm_frozen_l59r2"] = M
spec.loader.exec_module(M)
torch.set_num_threads(8)
DT = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32, "BF16": torch.bfloat16}
ITEM = REPO / "h200/results/gate_20261104T190317Z/raw_results/03_measure/run/items/L59.r2.json"
L, E, LO, ROW, SEED, T = 59, 81, 64, 17, 7032, 32
H, I = 4096, 4096


def load(wdir, iid):
    idx = {i["id"]: i for i in json.loads((wdir / "index.json").read_text())}
    it = idx[iid]
    raw = torch.frombuffer(bytearray((wdir / f"{iid}.bin").read_bytes()), dtype=torch.uint8)
    return raw.view(DT[it["dtype"]]).reshape(it["shape"])


def bits(t):
    return t.to(torch.bfloat16).view(torch.int16)


def ordv(b):
    b = b.to(torch.int64)
    m = b & 0x7FFF
    return torch.where(b < 0, -m, m)


def bf16_neighbors(v: float):
    """The BF16 values one grid step below / above v (v on the grid, nonzero)."""
    b = int(torch.tensor([v], dtype=torch.float64).to(torch.bfloat16).view(torch.int16)[0])
    o = b & 0x7FFF if b >= 0 else -(b & 0x7FFF)

    def from_o(q):
        mag = abs(q)
        bb = mag | 0x8000 if q < 0 else mag
        bb = bb - 0x10000 if bb >= 0x8000 else bb
        return float(torch.tensor([bb], dtype=torch.int16).view(torch.bfloat16)[0])
    return from_o(o - 1), from_o(o + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default=str(HERE / "trace_l59r2.json"))
    a = ap.parse_args()
    wdir = Path(a.weights)
    rec = json.loads(ITEM.read_text())
    fd = rec["failing_dumps"][0]
    assert fd["case"] == "iso32" and fd["row"] == ROW
    want = {k: torch.tensor(fd[k], dtype=torch.int16) for k in ("oracle", "m0d", "stock")}
    out = {"inputs": {}, "match": {}, "trace": {}}
    assert P.kat()

    # ---- 1. inputs: x row 17 (randn offset 0, numel 32 x 4096) and its slot-0 weight (rand offset 4, numel 32 x 256)
    idx = np.arange(ROW * H, (ROW + 1) * H)
    val, err = P.normal(SEED, T * H, 0, idx=idx)
    lo = torch.tensor(np.float32(val - err).astype(np.float32)).to(torch.bfloat16)
    hi = torch.tensor(np.float32(val + err).astype(np.float32)).to(torch.bfloat16)
    base = torch.tensor(val.astype(np.float32)).to(torch.bfloat16)
    amb = (lo.view(torch.int16) != hi.view(torch.int16)).nonzero().flatten().tolist()
    out["inputs"]["x_ambiguous_elements"] = len(amb)
    sc = torch.tensor(P.uniform(SEED, T * 256, 4).reshape(T, 256))
    sc[:, LO:LO + 32] += 0.35
    top = sc[ROW].topk(8).values
    v = [float(x) for x in top]
    orders = {"seq": lambda t: ((((((t[0] + t[1]) + t[2]) + t[3]) + t[4]) + t[5]) + t[6]) + t[7],
              "vec4": lambda t: (((t[0] + t[4]) + (t[1] + t[5])) + (t[2] + t[6])) + (t[3] + t[7]),
              "half": lambda t: (((t[0] + t[1]) + t[2]) + t[3]) + (((t[4] + t[5]) + t[6]) + t[7]),
              "pair": lambda t: ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7])),
              "torch_cpu": None}
    tws = {}
    t32 = top.to(torch.float32)
    for name, f in orders.items():
        s = t32.sum() if f is None else f([t32[i] for i in range(8)])
        tws[name] = float((t32[0] / s).to(torch.float32))
    out["inputs"]["tw_candidates"] = tws
    # ---- weights and the module's own scale handling (as emulate_cpu.run_single / gate_probe)
    t13, s13 = load(wdir, f"L{L}.e{E}.gate_up_proj")[0], load(wdir, f"L{L}.e{E}.gate_up_proj_weight_scale")[0]
    t2, s2 = load(wdir, f"L{L}.e{E}.down_proj")[0], load(wdir, f"L{L}.e{E}.down_proj_weight_scale")[0]
    g13, g2 = load(wdir, f"L{L}.gate_up_proj_weight_scale_2"), load(wdir, f"L{L}.down_proj_weight_scale_2")
    w = load(wdir, f"L{L}.post_expert_norm.weight")
    eff_bf16 = (w + 1.0).to(torch.bfloat16)
    norm_w = (eff_bf16.float() - 1.0).to(torch.bfloat16)
    eff = 1.0 + norm_w.float()
    assert torch.equal(eff, eff_bf16.float())
    gs13, gs2 = M._stock_gate_global_scale(g13[E:E + 1])[0], M._stock_down_global_scale(g2[E:E + 1])[0]
    effd = eff.double()
    D13 = M._dequant(t13, s13, torch.ones(()))          # [2I, H] e2m1 x sf (FP64)
    D2 = M._dequant(t2, s2, torch.ones(()))             # [H, I]
    g13d, g2d = gs13.double(), gs2.double()

    def oracle_parts(x_bf16, tw):
        xd = x_bf16.double()[None]
        acc1 = xd @ D13.T
        h = M._bf16(M._stock_first(acc1) * g13d)
        gate, up = h[:, :I], h[:, I:]
        av = M._bf16(gate / (1.0 + torch.exp(-gate)) * up)
        acc2 = av @ D2.T
        first2 = M._stock_first(acc2)
        y = M._bf16(first2 * g2d)
        z = y * effd
        zn = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + M._POST_NORM_EPS)
        o = (zn * float(tw)).to(torch.float32).to(torch.bfloat16)
        return {"acc1": acc1, "h": h, "a": av, "acc2": acc2, "first2": first2, "y": y, "z": z, "o": o}

    # ---- 2. find the inputs that reproduce the retained oracle row bit for bit
    found = None
    tried = 0
    amb_sorted = amb
    for kflip in range(0, min(len(amb_sorted), 6) + 1):
        for combo in itertools.combinations(amb_sorted, kflip):
            x = base.clone()
            for j in combo:   # take the other rounding
                x[j] = hi[j] if base.view(torch.int16)[j] == lo.view(torch.int16)[j] else lo[j]
            for tname, tw in tws.items():
                tried += 1
                p = oracle_parts(x, tw)
                n_eq = int((bits(p["o"][0]) == want["oracle"]).sum())
                if n_eq == H:
                    found = (combo, tname, tw, x, p)
                    break
            if found:
                break
        if found:
            break
    out["match"]["tried"] = tried
    if not found:
        out["match"]["reproduced"] = False
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
        return 1
    combo, tname, tw, x, p = found
    # the module's own oracle function on the same inputs must agree with the step-by-step trace
    ref_mod = M._oracle_expert(x.double()[None], t13, s13, t2, s2, gs13, gs2, effd)
    same_mod = bool(torch.equal((ref_mod * tw).to(torch.float32).to(torch.bfloat16).view(torch.int16), p["o"].view(torch.int16)))
    tws_ok = [n for n, t in tws.items() if int((bits(oracle_parts(x, t)["o"][0]) == want["oracle"]).sum()) == H]
    out["match"].update({"reproduced": True, "elements_equal": H, "x_flipped_from_nearest": list(combo), "tw_order": tname, "tw": tw,
                         "tw_orders_that_reproduce": tws_ok, "module_oracle_expert_equal": same_mod})
    # the other ambiguous elements: does the oracle row depend on them? (insensitivity check)
    insens = []
    for j in amb_sorted:
        if j in combo:
            continue
        x2 = x.clone()
        x2[j] = hi[j] if x.view(torch.int16)[j] == lo.view(torch.int16)[j] else lo[j]
        insens.append(int((bits(oracle_parts(x2, tw)["o"][0]) == want["oracle"]).sum()))
    out["match"]["other_ambiguous_flip_oracle_equal_counts"] = insens

    # ---- 3. the dominant channel through every rounding point
    j = 401
    acc = float(p["acc2"][0, j])
    first = float(p["first2"][0, j])
    y = float(p["y"][0, j])
    terms = p["a"][0] * D2[j]
    lo_n, hi_n = bf16_neighbors(first)
    # the rounding boundary of acc between `first` and its neighbour toward zero
    toward0 = hi_n if first < 0 else lo_n
    bnd = (first + toward0) / 2
    tr = {"channel": j, "tw": tw, "acc2_fp64": acc, "first_rounding_bf16": first,   # no raw weight / scale value is written
          "y_bf16": y, "acc2_sum_abs_terms": float(terms.abs().sum()), "acc2_terms_nonzero": int((terms != 0).sum()),
          "acc2_cancellation_ratio": float(terms.abs().sum()) / abs(acc),
          "boundary_toward_zero": bnd, "distance_to_boundary": abs(acc - bnd),
          "distance_in_acc_ulps": abs(acc - bnd) / abs(toward0 - first),
          "fp32_unit_roundoff_x_sum_abs": 2.0 ** -24 * float(terms.abs().sum()),
          "distance_over_fp32_scale": abs(acc - bnd) / (2.0 ** -24 * float(terms.abs().sum()))}
    # FP32 summation models (CLAIMED models of an FP32 accumulator; NOT the kernels' exact order)
    t64 = terms.double()
    def rnd32(v):
        return float(torch.tensor(v, dtype=torch.float64).to(torch.float32))
    seq = 0.0
    for k in range(I):
        seq = rnd32(seq + float(t64[k]))
    k16 = 0.0
    k16tz = 0.0
    for c in range(0, I, 16):
        cs = float(t64[c:c + 16].sum())
        k16 = rnd32(k16 + cs)
        s_ = k16tz + cs
        r_ = rnd32(s_)
        if abs(r_) > abs(s_):      # round toward zero
            r_ = float(np.nextafter(np.float32(r_), np.float32(0.0)))
        k16tz = r_
    models = {"fp32_sequential_rn": seq, "fp32_k16_chunks_rn": k16, "fp32_k16_chunks_toward_zero": k16tz}
    tr["fp32_models"] = {n: {"acc": v_, "first_rounding": float(M._stock_first(torch.tensor([v_], dtype=torch.float64))[0]),
                             "crosses_to_kernel_side": float(M._stock_first(torch.tensor([v_], dtype=torch.float64))[0]) != first}
                         for n, v_ in models.items()}
    # single one-step changes at each point -> the output row, compared with the retained M0d / stock rows
    def finish(y_row):
        z = y_row * effd
        zn = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + M._POST_NORM_EPS)
        return (zn * float(tw)).to(torch.float32).to(torch.bfloat16)[0]
    tests = {}
    y_first_flip = p["y"].clone()
    y_first_flip[0, j] = M._bf16(torch.tensor(toward0, dtype=torch.float64) * g2d)
    tests["first_rounding_one_step_toward_zero"] = y_first_flip
    yl, yh = bf16_neighbors(y)
    y_flip = p["y"].clone()
    y_flip[0, j] = yh if y < 0 else yl
    tests["y_one_step_toward_zero"] = y_flip
    tests["none (oracle)"] = p["y"].clone()
    res = {}
    for n, yr in tests.items():
        o = finish(yr)
        ob = o.view(torch.int16)
        res[n] = {"y401": float(yr[0, j]), "out401": float(o[j]),
                  "out401_steps_vs_oracle": int(ordv(ob[j:j + 1])[0] - ordv(want["oracle"][j:j + 1])[0]),
                  "equal_to_m0d": int((ob == want["m0d"]).sum()), "equal_to_stock": int((ob == want["stock"]).sum()),
                  "equal_to_oracle": int((ob == want["oracle"]).sum())}
    tr["single_change_tests"] = res
    tr["y401_relative_step_toward_zero"] = abs((yh if y < 0 else yl) - y) / abs(y)
    tr["first401_relative_step_toward_zero"] = abs(toward0 - first) / abs(first)
    o_or = float(torch.tensor(fd["oracle"][j], dtype=torch.int16).view(torch.bfloat16))
    tr["output401_relative_step"] = (2.0 ** -6) / abs(o_or)
    # how close the other intermediate points of this row are to a tie (any row: near-ties are common)
    a_ = p["a"][0]
    tr["row_share_401_of_z2"] = float(p["z"][0, j] ** 2 / p["z"][0].pow(2).sum())
    out["trace"] = tr
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
