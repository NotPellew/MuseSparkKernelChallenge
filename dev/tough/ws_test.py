"""Local correctness test of wstream across configs and m (sm_120 or H200).

usage: flock /tmp/okc_gpu.lock .venv-judge/bin/python dev/tough/ws_test.py [--quick]
"""
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ws_lib  # noqa: E402

LAYERS = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096),
          "router": (256, 8192)}


def gen_x(m, k, seed, outliers=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, k), generator=g, device="cuda")
    if outliers:
        idx = torch.randperm(k, generator=g, device="cuda")[: k // 100]
        x[:, idx] *= 30
    # probe rows: every 3rd row single power of two
    for r in range(0, m, 3):
        x[r].zero_()
        x[r, (r * 977) % k] = 2.0 ** (3 + r % 5) * (-1) ** r
    return x.to(torch.bfloat16)


def main():
    quick = "--quick" in sys.argv
    mod = ws_lib.build()
    props = torch.cuda.get_device_properties(0)
    max_smem = 99 * 1024 if props.major == 12 else 227 * 1024
    print(f"device {props.name} SMs={props.multi_processor_count}")
    torch.manual_seed(0)
    # pack roundtrip
    w = torch.randn(64, 256, device="cuda").to(torch.bfloat16)
    assert torch.equal(ws_lib.unpack(ws_lib.pack(w), 64, 256), w), "pack roundtrip"
    ws = {}
    for name, (n, k) in LAYERS.items():
        wt = (torch.randn(n, k, device="cuda") / math.sqrt(k))
        if name == "router":
            hi = wt.to(torch.bfloat16)
            lo = (wt - hi.float()).to(torch.bfloat16)
            ws[name] = (wt, ws_lib.pack_hilo(hi, lo))
        else:
            wt = wt.to(torch.bfloat16)
            ws[name] = (wt, ws_lib.pack(wt))
    # configs: (layer, MT, BN, S, KBS, NSTAGE, WK)
    cfgs = [
        ("qkv_gate", 144, 8, 4, 2, 1), ("qkv_gate", 128, 7, 8, 2, 1), ("qkv_gate", 96, 5, 4, 3, 2),
        ("qkv_gate", 144, 8, 2, 4, 2), ("qkv_gate", 64, 3, 8, 2, 1),
        ("pooler", 128, 4, 4, 2, 1), ("pooler", 32, 1, 8, 2, 4), ("pooler", 64, 2, 4, 3, 2),
        ("unpooler", 64, 8, 4, 2, 1), ("unpooler", 32, 4, 8, 2, 2), ("unpooler", 16, 2, 8, 3, 4),
        ("unpooler", 16, 3, 2, 2, 8),
        ("o", 64, 1, 8, 2, 1), ("o", 128, 2, 4, 2, 2), ("o", 32, 1, 4, 4, 4),
        ("router", 16, 8, 8, 2, 8), ("router", 16, 7, 4, 3, 4), ("router", 32, 4, 4, 2, 2), ("router", 16, 1, 8, 2, 8),
        ("router", 48, 6, 8, 2, 1),
    ]
    ms = [1, 2, 3, 5, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32] if not quick else [1, 8, 16, 32]
    nfail = 0
    ntest = 0
    worst = {False: 0.0, True: 0.0}
    t0 = time.time()
    for layer, bn, s, kbs, nst, wk in cfgs:
        n, k = LAYERS[layer]
        hilo = layer == "router"
        wt, wp = ws[layer]
        for m in ms:
            if layer == "unpooler" and m <= 8:
                nn, wpp = 1024, wp[: 1024 // 16]
            else:
                nn, wpp = n, wp
            if nn % bn:
                continue
            mt = 8 if m <= 8 else 16 if m <= 16 else 32
            cfg = (mt, bn, s, kbs, nst, wk, (1, 3, 9, 8, 0x11, 0x21, 0x31, 0x23)[m % 8], 0)
            if (bn // 16) * wk + 8 > 32:
                cfg = cfg[:6] + (cfg[6] & 15,) + cfg[7:]
            sm = ws_lib.smem(cfg, m, k, hilo)
            if sm > max_smem:
                print(f"skip {layer} {cfg} smem {sm}")
                continue
            x = gen_x(m, k, seed=m * 31 + bn)
            out = ws_lib.run(cfg, x, wpp, nn, hilo)
            torch.cuda.synchronize()
            ref = x.double() @ wt[:nn].double().T
            err = float((out.double() - ref).norm() / ref.norm())
            tol = 1e-5 if hilo else 4e-3
            # probe rows exact
            pr = list(range(0, m, 3))
            perr = float(((out[pr].double() - ref[pr]).norm(dim=-1) / ref[pr].norm(dim=-1)).max())
            ptol = 1e-5 if hilo else 4e-3
            ok = err < tol and perr < ptol and bool(torch.isfinite(out).all())
            worst[hilo] = max(worst[hilo], err)
            ntest += 1
            if not ok:
                nfail += 1
                print(f"FAIL {layer} m={m} cfg={cfg} err={err:.2e} probe={perr:.2e}")
    # MT=64 router at larger m (W2), S<=8 locally
    for m in ([33, 64, 100, 128, 256] if not quick else [64, 128]):
        n, k = LAYERS["router"]
        wt, wp = ws["router"]
        for mtt, bn, s, kbs, nst, wk in ((64, 16, 8, 4, 2, 4), (64, 32, 8, 4, 2, 2), (64, 64, 4, 4, 2, 1),
                                          (128, 32, 8, 4, 2, 3), (128, 16, 4, 4, 2, 4), (128, 64, 8, 2, 2, 1)):
            if mtt == 128 and m <= 64:
                continue
            cfg = (mtt, bn, s, kbs, nst, wk, (1, 3, 9, 8)[m % 4], 0)
            sm = ws_lib.smem(cfg, m, k, True)
            if sm > max_smem:
                print(f"skip router {cfg} smem {sm}")
                continue
            x = gen_x(m, k, seed=m)
            out = ws_lib.run(cfg, x, wp, n, True)
            torch.cuda.synchronize()
            ref = x.double() @ wt.double().T
            err = float((out.double() - ref).norm() / ref.norm())
            ntest += 1
            if not err < 1e-5:
                nfail += 1
                print(f"FAIL router m={m} cfg={cfg} err={err:.2e}")
    # WAR stress: slow consumers (flag bit2) with 1-2 ring slots and many stages per CTA
    for layer, bn, s, kbs, nst, wk, m in (("qkv_gate", 144, 8, 2, 1, 1, 16), ("qkv_gate", 144, 8, 2, 2, 1, 32),
                                         ("pooler", 32, 1, 4, 2, 4, 9), ("router", 16, 8, 2, 2, 2, 8),
                                         ("unpooler", 64, 2, 2, 1, 1, 24)):
        n, k = LAYERS[layer]
        hilo = layer == "router"
        wt, wp = ws[layer]
        mt = 8 if m <= 8 else 16 if m <= 16 else 32
        for fl in (4 + 1, 4 + 2, 4 + 8 + 1, 4 + 0x21, 4 + 0x11):
            cfg = (mt, bn, s, kbs, nst, wk, fl, 0)
            if ws_lib.smem(cfg, m, k, hilo) > max_smem:
                print(f"skip stress {layer} {cfg}")
                continue
            x = gen_x(m, k, seed=77 + m)
            out = ws_lib.run(cfg, x, wp, n, hilo)
            torch.cuda.synchronize()
            ref = x.double() @ wt.double().T
            err = float((out.double() - ref).norm() / ref.norm())
            ntest += 1
            if not err < (1e-5 if hilo else 4e-3):
                nfail += 1
                print(f"FAIL stress {layer} m={m} cfg={cfg} err={err:.2e}")
    # graph replay equals eager
    x = gen_x(16, 8192, 5)
    wt, wp = ws["qkv_gate"]
    cfg = (16, 144, 8, 4, 2, 1, 1, 0)
    eager = ws_lib.run(cfg, x, wp, 2304, False).clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gout = ws_lib.run(cfg, x, wp, 2304, False)
    g.replay()
    torch.cuda.synchronize()
    same = torch.equal(eager, gout)
    print(f"graph==eager: {same}")
    nfail += 0 if same else 1
    print(f"[ws_test] {ntest} cases, {nfail} failed, {time.time() - t0:.1f}s; worst rel err bf16={worst[False]:.2e} hilo={worst[True]:.2e}")
    occ = []
    for s in (1, 2, 4, 7, 8, 16):
        cfg = (16, 16, s, 4, 2, 8, 1, 64 << 10)
        occ.append(f"S{s}:{ws_lib.max_clusters(cfg, 16, 16 * s * 8, 8192, True)}")
    print("[occ] smem64K " + " ".join(occ))
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
