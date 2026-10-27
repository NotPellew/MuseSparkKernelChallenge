"""Local (sm_120: WV_EMU) correctness test of the r11 WV9 variants through the lab file's helpers.
Per shape x variant: eager output vs the FP32 reference (E4M3 queries) and vs the board WV9 config's output on the same
inputs (bitwise max diff; DR must be 0), then a CUDA graph captured once and replayed on fresh inputs (checked again).
usage: python r11/test_local.py <lab.py> [vars-csv]"""
import importlib.util
import sys

import torch

spec = importlib.util.spec_from_file_location("lab11", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
only = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
dev = torch.device("cuda")
assert m._r11_module() is not None, m._R11["err"]
print("r11 cfgs:", sorted(m._R11["cfgs"]))
VARS = [0, 64, 128, 1152, 256, 384, 896, 1920, 512, 320, 832, 2048, 4096, 6144, 7040, 6976, 8064, 768, 2816, 4864, 6912, 6656, 4608]
# (B, L, sliding, ctx, page, kvs, spread, route ns, bn/st/nld/mode, merge, tu)
SHAPES = [
    (16, 8, False, 6000, 1, 1.0, "agentic", 132, (128, 4, 2, 1), "t", 32),
    (5, 8, False, 3000, 16, 0.015625, "mixed", 132, (128, 4, 2, 1), "t", 32),
    (7, 5, False, 2500, 1, 1.0, "agentic", 132, (128, 4, 2, 1), "t", 32),
    (1, 8, False, 9000, 1, 1.0, "fixed", 132, (64, 6, 2, 1), None, 0),
    (1, 8, False, 300, 64, 1.0, "fixed", 132, (64, 6, 2, 1), None, 0),
    (16, 8, True, 5000, 1, 1.0, "agentic", 8, (64, 6, 2, 1), "t", 0),
    (32, 8, True, 3000, 1, 0.015625, "agentic", 4, (64, 6, 2, 1), "t", 0),
    (24, 8, True, 2100, 64, 1.0, "agentic", 5, (64, 6, 2, 1), "t", 0),
    (2, 8, False, 4000, 1, 1.0, "agentic", 64, (128, 4, 2, 0), None, 0),  # BN128 SYNC (emu ST1): the TS 9 KB head blocks
    (3, 3, False, 700, 16, 1.0, "fixed", 42, (128, 4, 2, 0), None, 0),
    (5, 8, False, 3000, 1, 1.0, "agentic", 3, (128, 4, 2, 0), "t", 0),  # B33-40 route shape (static SYNC + merge_t)
    (6, 8, False, 2000, 64, 0.015625, "agentic", 3, (128, 4, 2, 0), "t", 0),
]
bad = 0
for si, (B, L, sl, ctx, page, kvs, spread, ns, bsm, mg, tu) in enumerate(SHAPES):
    data, gen, max_pages = m._lab11_data(B, ctx, L, spread, page, kvs, dev, 500 + si, sl)
    bs = list(range(B))
    base_c = bsm + (tu,)
    base_wc = (ns, base_c, mg) if mg else (ns, base_c)
    for v in VARS:
        if only is not None and v not in only:
            continue
        c = bsm + (tu | v,)
        if not m._r11_ok(c):
            continue
        wc = (ns, c, mg) if mg else (ns, c)
        tag = f"B{B} L{L} {'s' if sl else 'f'} ctx{ctx} p{page} kv{kvs:g} {spread} {m._fmt(('wv9', wc))} {(m._v11name(v) if hasattr(m, '_v11name') else m._V11.get(v, str(v)))}"
        try:
            ob = m._run_wv9(data, base_wc).clone()  # board module, board config
            o = m._run_r11(data, wc)
            torch.cuda.synchronize()
            refs, kerr = m._lab11_ref(data, bs)
            err, errb = m._lab11_err(o, refs), m._lab11_err(ob, refs)
            d = float((o.float() - ob.float()).abs().max())
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                m._run_r11(data, wc)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                og = m._run_r11(data, wc)
            gerr, gd = [], []
            for r in range(3):
                m._lab11_refresh(data, gen, ctx, spread, max_pages)
                g.replay()
                torch.cuda.synchronize()
                ob2 = m._run_wv9(data, base_wc)
                torch.cuda.synchronize()
                refs, _ = m._lab11_ref(data, sorted({int(data["seq_lens"].argmax()), r % B}))
                gerr.append(m._lab11_err(og, refs))
                gd.append(float((og.float() - ob2.float()).abs().max()))
            exact = (v & ~(64 | 512 | 2048 | 4096)) == 0  # ctl / DR / DS / TR / LD: bit-identical to the board config
            ok = (err < 0.03 and max(gerr) < 0.03 and kerr < 1e-6 and bool(torch.isfinite(o).all())
                  and (not exact or (d == 0 and max(gd) == 0)))
            bad += not ok
            print(f"{tag}: err {err:.4f} (board {errb:.4f}) graph {max(gerr):.4f} diff {d:.1e}/{max(gd):.1e} "
                  f"{'OK' if ok else 'BAD'}", flush=True)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"{tag}: FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
            torch.cuda.synchronize()
    del data
    torch.cuda.empty_cache()
print("ALL OK" if bad == 0 else f"{bad} BAD")
