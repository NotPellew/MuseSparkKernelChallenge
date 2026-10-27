"""Local check: _pre_kernel_rb (blocked + PDL trigger) vs _pre_kernel_r -- q8 and the new cache rows BITWISE, several
shapes / TOK; then WV9 PW (emulation module with the PW configs) end to end vs the reference, eager + graph replays."""
import importlib.util, sys, hashlib, time
import torch
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import harness_ad as H
import reference as R
from mk_wv9pw import wv9pw, PRE_RB
mod = H.load_module(sys.argv[1])
assert hasattr(mod, "_pre_rb"), "candidate needs PRE_RB appended"
bad = 0
for si, shape in enumerate(["batch 16, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8",
                            "batch 32, ctx 5000, heads tp8, layer sliding, page 16, q_len 8, kv_scale 0.015625",
                            "batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8",
                            "batch 5, ctx 3000, heads tp8, layer full, page 64, q_len 5",
                            "batch 3, ctx 2000, heads tp8, layer sliding, page 1, q_len 7"]):
    for tok in (8, 32):
        kw = H.parse(shape)
        d1 = R.generate_input(seed=900 + si, **kw); d2 = R.generate_input(seed=900 + si, **kw)
        q1 = mod._pre_r(d1); q2 = mod._pre_rb(d2, tok); torch.cuda.synchronize()
        same = (torch.equal(q1.view(torch.uint8), q2.view(torch.uint8)) and torch.equal(d1["k_cache"].view(torch.uint8), d2["k_cache"].view(torch.uint8))
                and torch.equal(d1["v_cache"].view(torch.uint8), d2["v_cache"].view(torch.uint8)))
        bad += not same
        print(f"{'SAME' if same else 'DIFF'} pre_rb tok{tok} | {shape}", flush=True)
# WV9 PW in the emulation build
from torch.utils.cpp_extension import load_inline
major, minor = torch.cuda.get_device_capability(); arch = f"{major}{minor}"
cu = wv9pw(mod._WV9_CU)
old = mod._WV9_CU[mod._WV9_CU.index("#define WV9_CFGS(X)"):mod._WV9_CU.index("void wv9_launch(")]
new = ("#define WV9_CFGS(X) \\\n  X(64, 6, 2, 1, 31232) \\\n  X(128, 4, 2, 1, 31520) \\\n  X(128, 4, 2, 0, 21248)\n\n#ifdef WV_EMU\n#undef WV9_CFGS\n"
       "#define WV9_CFGS(X) \\\n  X(64, 3, 2, 1, 31232) \\\n  X(64, 3, 2, 1, 31520) \\\n  X(128, 1, 2, 0, 21248)\n#endif\n\n")
cu = cu.replace(old, new)
w = load_inline(name="ad_wv9pw_" + hashlib.sha1((cu + arch).encode()).hexdigest()[:12], cpp_sources=mod._WV9_DECL, cuda_sources=cu,
                functions=["wv9_launch", "wv9_cfgs"], verbose=False,
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-DWV_EMU", "-DWV_STAGES=3"])
cfgs = set(int(x) for x in w.wv9_cfgs())
def run_pw(data, wc, tok):
    ns, c = wc[0], wc[1]
    cfg = data["config"]; batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    mt = len(wc) > 2 and wc[2] == "t" and mod._mt_ok() and ((c[4] & 32 and batch <= 32) or (not (c[4] & 32) and ns <= 16))
    qkv = data["qkv"]; dev = qkv.device
    q8 = mod._pre_rb(data, tok)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    nslot = ns + batch if c[4] & 32 else batch * ns
    ws = torch.empty((nslot * 128 * 64,), dtype=torch.float32, device=dev); wsl = torch.empty((nslot * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    w.wv9_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv, data["k_scale"], data["v_scale"], out,
                 ws, wsl, batch, length, pt.stride(0), page, ns, qkv.stride(1), cfg["sm_scale"] * cfg["qk_scale_factor"] * mod.LOG2E,
                 mod.RMS_EPS, mod._cid9(c), cfg["window"], mod._inv_freq(mod._dev_state(dev), cfg["rope_theta"], dev),
                 int(bool(cfg["rope_theta"])), ws, int(mt))
    if mt:
        mod._M2["mod"].wv9m_launch(ws, wsl, qkv, data["v_scale"], out, batch, length, ns, qkv.stride(1), mod.RMS_EPS, data["seq_lens"],
                                   cfg["window"], (mod._cid9(c) & 255) if c[4] & 32 else 0)
    return out
CASES = [("batch 16, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8", (8, (64, 6, 2, 1, 31232), "t")),
         ("batch 32, ctx 5000, heads tp8, layer sliding, page 16, spread agentic, q_len 8, kv_scale 0.015625", (4, (64, 6, 2, 1, 31232), "t")),
         ("batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8", (132, (64, 6, 2, 1, 31232))),
         ("batch 16, ctx 20000, heads tp8, layer full, page 1, spread mixed, q_len 8", (132, (128, 4, 2, 1, 31520), "t")),
         ("batch 3, ctx 4000, heads tp8, layer full, page 64, q_len 6", (42, (128, 4, 2, 0, 21248))),
         ("batch 2, ctx 2000, heads tp8, layer sliding, page 1, q_len 8, dist edges", (16, (64, 6, 2, 1, 31232), "t"))]
for ci, (shape, wc) in enumerate(CASES):
    assert mod._cid9(wc[1]) in cfgs, wc
    for tok in (8, 32):
        kw = H.parse(shape); data = R.generate_input(seed=950 + ci, **kw)
        out = run_pw(data, wc, tok); torch.cuda.synchronize()
        ok, msg = R.check_implementation(data, R.collect(data, out))
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s): run_pw(data, wc, tok)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): o2 = run_pw(data, wc, tok)
        gb = 0
        for r in range(3):
            H._copy_into(data, R.generate_input(seed=950 + ci + 100 * (r + 1), **kw)); g.replay(); torch.cuda.synchronize()
            okr, _ = R.check_implementation(data, R.collect(data, o2)); gb += not okr
        bad += (not ok) or gb
        print(f"{'PASS' if ok and not gb else 'FAIL'} PW tok{tok} {wc} | {shape} | {msg.split(' [')[0]} | graph bad {gb}/3", flush=True)
print("done", "ALL OK" if bad == 0 else f"{bad} FAIL", flush=True)
