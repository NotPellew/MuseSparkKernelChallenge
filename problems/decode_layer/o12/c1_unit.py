"""Direct C1 decode unit test: _run_c1 on many configurations vs the exact FP64 emulation of its intended numerics
(o10g: hi/lo E4M3 queries; o10f: E4M3 queries), with the k/v bytes C1 stored; also checks those bytes against the
reference's _quant of the new token and that the stored cache rows outside cache_loc are untouched.
usage: python c1_unit.py <cand.py> [--quick]"""
import itertools
import sys

import torch

sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/o12")
quick = "--quick" in sys.argv
san = "--san" in sys.argv  # sanitizer runs: a few cases x 2 configs
cand = sys.argv[1]
sys.argv = sys.argv[:1] + [cand, "batch 1, ctx 10, layer full", "0", "0", "/dev/null"]
import route_num as rn  # noqa: E402

R, mod, state, weights = rn.R, rn.mod, rn.state, rn.weights
qmode = "hl" if getattr(mod, "C1_QSPLIT", False) else "e4"
print(f"[c1_unit] {cand}: emulation q mode {qmode}")
Wq = weights["qkv_gate"]
worst, bad, n = 0.0, 0, 0
cases = []
for layer, page, kv, (batch, ctx, spread) in itertools.product(
        ("full", "sliding"), (1, 16, 64), (1.0, 0.015625),
        ((1, 10, "fixed"), (1, 3000, "fixed"), (4, 33, "fixed"), (3, 9000, "mixed"), (33, 2000, "fixed"),
         (16, 20000, "mixed"), (2, 70000, "fixed"))):
    if quick and (page == 16 or kv != 1.0):
        continue
    if san and not (page in (1, 64) and kv == 1.0 and batch in (1, 4, 3)):
        continue
    cases.append(dict(batch=batch, ctx=ctx, layer=layer, page=page, kv_scale=kv, spread=spread))
cfgs = [None, (128, 2, 1), (256, 3, 2), (384, 4, 16), (1024, 3, 4)]
if san:
    cfgs = [None, (256, 4, 2)]
for ci, case in enumerate(cases):
    data = R.generate_input(**case, seed=777 + ci)
    cfg = data["config"]
    T = cfg["tokens"]
    x = data["attn_input"]
    qkv = (x.float() @ Wq.float().T).to(torch.bfloat16)
    qkv3 = qkv.view(cfg["batch"], cfg["q_len"], -1)
    loc = data["cache_loc"]
    kc0, vc0 = data["k_cache"].clone(), data["v_cache"].clone()
    kn_ref = R._quant(R._rms(qkv.float()[:, 1024:1152].view(T, 2, 64)) if not cfg["rope_theta"] else
                      R._rope(R._rms(qkv.float()[:, 1024:1152].view(T, 2, 64)),
                              data["positions"], cfg["rope_theta"]), data["k_scale"])
    for cc in cfgs:
        if cc is None:
            cc = mod._heuristic_c1(cfg, data["page_table"].shape)
        data["k_cache"].copy_(kc0)
        data["v_cache"].copy_(vc0)
        out = mod._run_c1(data, qkv3, cc, state).view(T, R.Q_SIZE).float()
        torch.cuda.synchronize()
        kn = data["k_cache"].view(-1, R.HKV, R.HEAD_DIM)[loc]
        vn = data["v_cache"].view(-1, R.HKV, R.HEAD_DIM)[loc]
        emu = rn.emu_attn(data, qkv.float(), qmode, knew=kn, vnew=vn, p16=True, obf=True)
        e = float((out - emu).norm() / emu.norm())
        # untouched rows: everything except cache_loc
        mask = torch.ones(data["k_cache"].view(-1, 128).shape[0], dtype=torch.bool, device=x.device)
        mask[loc] = False
        same = bool((data["k_cache"].view(-1, 128)[mask].view(torch.uint8) == kc0.view(-1, 128)[mask].view(torch.uint8)).all()
                    and (data["v_cache"].view(-1, 128)[mask].view(torch.uint8) == vc0.view(-1, 128)[mask].view(torch.uint8)).all())
        ek = float((R._dequant(kn, 1.0) - R._dequant(kn_ref, 1.0)).norm() / R._dequant(kn_ref, 1.0).norm())
        ok = e < 3e-3 and same and ek < 2e-2 and bool(torch.isfinite(out).all())
        n += 1
        bad += not ok
        worst = max(worst, e)
        if not ok or cc == cfgs[1]:
            print(f"{'ok ' if ok else 'BAD'} {case} cc {cc}: attn vs emu {e:.2e}, k_new vs ref {ek:.1e}, rows untouched {same}",
                  flush=True)
    del data, kc0, vc0
    torch.cuda.empty_cache()
print(f"[c1_unit] {n} runs, {bad} bad, worst attn vs emulation {worst:.2e}")
