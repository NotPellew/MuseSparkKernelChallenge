"""Local (sm_120) check of the o12 attention port's kernels, without a layer prepare.

SL2 variants vs the base SL2 route on the same inputs (the base routes are judge-proven): UNR must be bitwise,
SW / PIPE within 1e-2 rel; the new cache rows SL2 wrote vs _qkv_post_kernel's; graph replay == eager (bitwise);
then the compact-RoPE
_qkv_post_kernel (PF) byte differences vs PF off. With --build both SL2 builds are timed in a fresh extensions
dir (the PREP_EST_S delta).

usage (repo root, under dev/gpurun, OKC_MEM=10G):
  .venv-judge/bin/python problems/decode_layer/o15/test_o12_att_local.py <generated.py> [--build <base.py>]
"""
import os
import sys
import tempfile
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
sys.path.insert(0, LAYER)

import local_check as lc  # noqa: E402

# name, batch, q_len, ctx, layer, base SL2 cfg, cand SL2 cfg, pdl, bitwise, kv_scale
CASES = [
    ("t1f", 1, 1, 80000, "full", (2, 0, 8, 132), (2, 0, 8, 132, 7), False, False, 1.0),
    ("t32s", 32, 1, 80000, "sliding", (7, 0, 8, 1, 1), (7, 0, 8, 1, 7), False, False, 1.0),
    ("t1s", 1, 1, 80000, "sliding", (16, 0, 8, 1, 1), (16, 0, 8, 1, 9), True, True, 1.0),
    ("t16s", 16, 1, 80000, "sliding", (6, 0, 8, 1, 1), (6, 0, 8, 1, 5), True, False, 1.0),
    ("t1f-sw", 1, 1, 80000, "full", (2, 0, 8, 132), (2, 0, 8, 132, 5), False, False, 1.0),
    ("t1f-kv64", 1, 1, 80000, "full", (2, 0, 8, 132), (2, 0, 8, 132, 7), False, False, 1 / 64),
    ("fd2-40k", 2, 1, 40000, "full", (2, 0, 8, 132), (2, 0, 8, 132, 7), False, False, 1.0),
    ("fd1-3k", 1, 1, 3000, "full", (2, 0, 8, 132), (2, 0, 8, 132, 7), False, False, 1.0),
    ("sd1-10", 1, 1, 10, "sliding", (16, 0, 8, 1, 1), (16, 0, 8, 1, 9), True, True, 1.0),
    ("sd2", 2, 1, 80000, "sliding", (16, 0, 8, 1, 1), (16, 0, 8, 1, 9), True, True, 1.0),
    ("sd8-2047", 8, 1, 2047, "sliding", (6, 0, 8, 1, 1), (6, 0, 8, 1, 5), True, False, 1.0),
    ("sd32-3k", 32, 1, 3000, "sliding", (7, 0, 8, 1, 1), (7, 0, 8, 1, 7), False, False, 1.0),
    ("sd9-5k", 9, 1, 5000, "sliding", (7, 0, 8, 1, 1), (7, 0, 8, 1, 7), False, False, 1.0),
    ("sd16-kv64", 16, 1, 80000, "sliding", (6, 0, 8, 1, 1), (6, 0, 8, 1, 5), True, False, 1 / 64),
    ("sd24-pipe", 24, 1, 80000, "sliding", (7, 0, 8, 1, 1), (7, 0, 8, 1, 7), False, False, 1.0),
]


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


def main():
    path = sys.argv[1]
    base_path = sys.argv[sys.argv.index("--build") + 1] if "--build" in sys.argv else None
    if base_path:
        os.environ["TORCH_EXTENSIONS_DIR"] = tempfile.mkdtemp(prefix="o12att_ext_")
    m = lc.load_module(path)
    if os.environ.get("O12T_SYNC_LOAD") == "1":  # PIPE protocol build: synchronous copies + plain mbarrier arrives
        cu = m._SL2_CU
        if os.environ.get("O12T_POSCTL") == "1":  # POSITIVE CONTROL: the consumer's new-token barrier wait removed
            w = "          mbar_wait_cta0(ntbar);\n"
            assert cu.count(w) >= 1, "posctl anchor"
            cu = cu.replace(w, "")
        m._SL2_CU = "#define SL_SYNC_LOAD 1\n" + cu
    quick = os.environ.get("O12T_QUICK") == "1"
    cases = CASES
    if quick:
        keep = ("t1f", "t32s") if os.environ.get("O12T_POSCTL") == "1" else ("t1f", "t32s", "t1s", "t16s", "t1f-sw", "sd1-10", "sd8-2047", "fd1-3k")
        cases = [c for c in CASES if c[0] in keep]
    dev = torch.device("cuda")
    HD = m.HD
    state = {"smem_optin": torch.cuda.get_device_properties(dev).shared_memory_per_block_optin,
             "inv_freq": (1.0 / (m.ROPE_THETA ** (torch.arange(0, HD, 2, device=dev).float() / HD))).contiguous(),
             "zero_freq": torch.zeros(HD // 2, dtype=torch.float32, device=dev)}
    t0 = time.time()
    state["sl2"] = m._sl2_module()
    t_new = time.time() - t0
    assert state["sl2"] is not None, m._SL2["err"]
    print(f"[o12t] SL2 (port) module {t_new:.1f}s", flush=True)
    if base_path:
        b = lc.load_module(base_path)
        t0 = time.time()
        assert b._sl2_module() is not None, b._SL2["err"]
        t_old = time.time() - t0
        print(f"[o12t] BUILD SL2 base {t_old:.1f}s port {t_new:.1f}s ratio {t_new / t_old:.3f}", flush=True)
    bad = 0
    for name, batch, q_len, ctx, layer, cb, cc, pdl, bitwise, kvs in cases:
        data = m._synthetic_input(batch, q_len, ctx, layer, dev, seed=7700 + len(name) * 13 + batch, kv_scale=kvs)
        cfg = data["config"]
        T = batch * q_len
        g = torch.Generator(device=dev).manual_seed(4242 + batch)
        qkv = (torch.randn((T, m.QKV_N), generator=g, device=dev) * 0.8).to(torch.bfloat16)
        qkv3 = qkv.view(batch, q_len, m.QKV_N)
        mt = data["page_table"].shape[1]
        win = cfg["window"]
        pad5 = lambda c: tuple(c[:3]) + (c[3] if len(c) > 3 else 1, c[4] if len(c) > 4 else 0)
        gb = m._sl2_geom(state, q_len, win, mt, *pad5(cb))
        gc = m._sl2_geom(state, q_len, win, mt, *pad5(cc))
        if gc is None or gb is None:
            print(f"FAIL {name}: geometry base {gb} cand {gc}", flush=True)
            bad += 1
            continue
        out_b = m._run_sl2(data, qkv3, cb, state, pdl).clone()
        out_c = m._run_sl2(data, qkv3, cc, state, pdl).clone()
        torch.cuda.synchronize()
        # graph replay of the candidate (fresh output each capture; replay twice)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            m._run_sl2(data, qkv3, cc, state, pdl)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            out_g = m._run_sl2(data, qkv3, cc, state, pdl)
        gr.replay()
        gr.replay()
        torch.cuda.synchronize()
        e_g = float((out_g.float() - out_c.float()).abs().max())
        # dense reference (E4M3 q: loose bar)
        q8 = torch.empty((T, m.HQ, HD), dtype=m.FP8, device=dev)
        bm = 16 if T <= 16 else 32
        kc0, vc0 = data["k_cache"].clone(), data["v_cache"].clone()
        m._qkv_post_kernel[(m.HQ + 2 * m.HKV, -(-T // bm))](
            qkv, qkv.stride(0), q8, data["k_cache"], data["v_cache"], data["cache_loc"], data["positions"],
            state["inv_freq"], data["k_scale"], data["v_scale"], T, m.RMS_EPS, BLOCK_M=bm,
            ROPE=bool(cfg["rope_theta"]), SCALED=cfg["kv_scale"] != 1.0, USE_PDL=False, Q128=False, num_warps=4)
        loc = data["cache_loc"]
        e_kc = rel(data["k_cache"].view(-1, 128)[loc].float(), kc0.view(-1, 128)[loc].float())
        e_vc = rel(data["v_cache"].view(-1, 128)[loc].float(), vc0.view(-1, 128)[loc].float())
        e_bc = rel(out_c, out_b)
        dmax = float((out_c.float() - out_b.float()).abs().max())
        ok = (dmax == 0.0 if bitwise else e_bc < 1e-2) and e_g == 0.0 and e_kc < 6e-2 and e_vc < 6e-2 \
            and bool(torch.isfinite(out_c.float()).all())
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: B{batch} L{q_len} ctx {ctx} {layer} kv {kvs:g} base {cb} cand {cc} "
              f"pdl {int(pdl)} | cand vs base rel {e_bc:.2e} max {dmax:.2e}{' (bitwise req)' if bitwise else ''} | "
              f"graph {e_g:.1e} | cache rows vs pre-kernel k {e_kc:.1e} v {e_vc:.1e} | geom {gc}", flush=True)
        del data
        torch.cuda.empty_cache()
    # compact RoPE (PF) in _qkv_post_kernel: q8 / new cache bytes vs PF off (T256s, T8s, T1s shapes)
    for batch, q_len in (() if quick else ((32, 8), (1, 8), (1, 1), (16, 8))):
        data = m._synthetic_input(batch, q_len, 80000, "sliding", dev, seed=990 + batch)
        T = batch * q_len
        g = torch.Generator(device=dev).manual_seed(77 + batch)
        qkv = (torch.randn((T, m.QKV_N), generator=g, device=dev) * 0.8).to(torch.bfloat16)
        outs = []
        for pf in (False, True):
            q8 = torch.empty((T, m.HQ, HD), dtype=m.FP8, device=dev)
            kc, vc = data["k_cache"].clone(), data["v_cache"].clone()
            bm = 16 if T <= 16 else 32
            m._qkv_post_kernel[(m.HQ + 2 * m.HKV, -(-T // bm))](
                qkv, qkv.stride(0), q8, kc, vc, data["cache_loc"], data["positions"], state["inv_freq"],
                data["k_scale"], data["v_scale"], T, m.RMS_EPS, BLOCK_M=bm, ROPE=True, SCALED=False, USE_PDL=False,
                Q128=False, PF=pf, num_warps=4)
            loc = data["cache_loc"]
            outs.append((q8.view(torch.uint8).clone(), kc.view(-1, 128)[loc].view(torch.uint8).clone(),
                         vc.view(-1, 128)[loc].view(torch.uint8).clone()))
        dq = int((outs[0][0] != outs[1][0]).sum())
        dk = int((outs[0][1] != outs[1][1]).sum())
        dv = int((outs[0][2] != outs[1][2]).sum())
        ok = dq <= max(4, outs[0][0].numel() // 20000) and dk <= max(4, outs[0][1].numel() // 20000) and dv == 0
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} PF B{batch} L{q_len}: differing bytes q8 {dq}/{outs[0][0].numel()} "
              f"k {dk}/{outs[0][1].numel()} v {dv}", flush=True)
    print("ALL OK" if bad == 0 else f"{bad} FAILED", flush=True)
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
