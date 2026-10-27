"""Local (sm_120 emulation) correctness test of the wg kernel: base_r3f1 + wg.py, configs that fit this GPU."""
import importlib.util
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def load(files, name="cand_wgtest"):
    src = "".join(open(os.path.join(HERE, f)).read() + "\n\n" for f in files)
    path = f"/tmp/{name}.py"
    open(path, "w").write(src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    mod = load(["base_r3f1.py", "wg.py"])
    assert mod._wg_build() is not None, mod._WG_ERR
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(1)
    LAY = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096),
           "router": (256, 8192)}
    W = {l: (torch.randn((n, k), generator=gen, device=dev) / k ** 0.5).to(torch.float32 if l == "router" else torch.bfloat16)
         for l, (n, k) in LAY.items()}
    state = dict(W)
    hi = W["router"].to(torch.bfloat16)
    state["router_hi"], state["router_lo"] = hi, (W["router"] - hi.float()).to(torch.bfloat16)
    mod._wg_state(state, dev)
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    # (layer, var, S, stages): stages chosen to fit ~99 KB smem; grid <= nsm for S > 1
    cfgs = [("pooler", 0, 2, 3), ("pooler", 1, 4, 2), ("pooler", 3, 1, 4), ("pooler", 2, 2, 2), ("pooler", 4, 1, 2),
            ("qkv_gate", 0, 3, 3), ("qkv_gate", 2, 3, 2), ("qkv_gate", 4, 1, 2), ("qkv_gate", 1, 7, 2), ("qkv_gate", 3, 1, 4),
            ("unpooler", 0, 1, 3), ("unpooler", 3, 1, 4), ("o", 0, 1, 3), ("o", 2, 1, 2), ("o", 3, 1, 4),
            ("pooler", 0, 2, 3, 1), ("pooler", 0, 2, 3, 3),
            ("router", 5, 16, 4), ("router", 6, 16, 4), ("router", 7, 16, 2), ("router", 8, 8, 2), ("router", 9, 32, 2),
            ("router", 10, 16, 4), ("router", 5, 1, 4),
            ("qkv_gate", 11, 3, 4), ("qkv_gate", 12, 7, 2), ("pooler", 13, 2, 4), ("pooler", 14, 4, 2),
            ("unpooler", 15, 1, 4), ("qkv_gate", 16, 7, 2), ("qkv_gate", 17, 1, 4), ("o", 11, 1, 4), ("unpooler", 13, 1, 4),
            ("qkv_gate", 18, 3, 3), ("pooler", 19, 2, 4), ("qkv_gate", 20, 3, 4), ("unpooler", 21, 16, 4),
            ("router", 22, 32, 2), ("router", 23, 32, 2), ("router", 22, 1, 2)]
    bad = 0
    allc = cfgs + [c[:4] + ((c[4] if len(c) > 4 else 0) | 4,) for c in cfgs] + [c[:4] + ((c[4] if len(c) > 4 else 0) | 20,) for c in cfgs]
    allc += [c[:2] + (min(c[2], 8),) + c[3:4] + (((c[4] if len(c) > 4 else 0) | 4 | 128),) for c in cfgs if c[2] > 1]
    if len(sys.argv) > 1 and sys.argv[1] == "--cluster":
        allc = [c for c in allc if len(c) > 4 and c[4] & 128]
    for c in allc:
        layer, var, sp, st = c[:4]
        ev = c[4] if len(c) > 4 else 0
        n, k = LAY[layer]
        nt = mod.WG_VARS[var][0]
        cfg = (var, sp, st, ev)
        for m in sorted({nt, nt // 2 + 1, nt - 3, 65, 1, 7} - {0}):
            if m > nt:
                continue
            x = mod._synthetic_x(m, k, gen, dev)
            ref = (x.double() @ W[layer].double().T)
            for rep in range(2):
                state["wg_err"].zero_()
                try:
                    o = mod._run(("wg", cfg), layer, x, n, state)
                    torch.cuda.synchronize()
                except Exception as e:
                    print("EXC", layer, cfg, m, e)
                    bad += 1
                    break
                er = int(state["wg_err"].max())
                rel = float((o.double() - ref).norm() / ref.norm())
                pr = list(range(0, m, 5))
                perr = float(((o[pr].double() - ref[pr]).norm(dim=1) / ref[pr].norm(dim=1)).max())
                tol, ptol = (2e-5, 2e-4) if layer == "router" else (4e-3, 1e-3)
                ok = er == 0 and rel < tol and perr < ptol and bool(torch.isfinite(o).all())
                if not ok or rep == 0 and m == nt:
                    print(f"{'ok ' if ok else 'BAD'} {layer} {mod._fmt(('wg', cfg))} m={m} rel={rel:.2e} probe={perr:.1e} err={er}", flush=True)
                bad += not ok
    print("ALL OK" if not bad else f"{bad} BAD")
