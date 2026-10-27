"""Build the round-9 attention lab CHECK file (never submit): board problems/attention_decode/cand_r8_frozen_a.py
byte-identical + an appended import-time lab (sm_90 only): r9/wv9.cu (warp-specialized WV9: loader warp(s) with a
page-table ring + cp.async/mbarrier stages, 2 V-transposer warps, 2 consumer warpgroups) built as a SEPARATE
module, timed against the board route on the verify shapes, plus diagnostics (LOADONLY / LOADVT ring bandwidth vs
the board's C1 decode on the same pool, XU microbench, cluster occupancy, PROF phase sums).
usage: python r9/mk_r9lab.py <out.py>   (env R9_PLAN / R9_STAGE override the plan)"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AD = os.path.dirname(HERE)
board_p = os.path.join(AD, "cand_r8_frozen_a.py")
cu_p = os.path.join(HERE, "wv9.cu")
out_p = sys.argv[1]
board = open(board_p).read()
assert hashlib.md5(board.encode()).hexdigest() == "f465fa9689cd90825446d037fc57ab10", "board file changed"
cu = open(cu_p).read()
assert "'''" not in cu
_cfgs = os.environ.get("R9_CFGS")  # override the sm_90a instantiation list
if _cfgs:
    import re as _re
    _m = _re.search(r"#define WV9_CFGS\(X\)        \\\n(.*?)\n\n#ifdef WV_EMU", cu, _re.S)
    assert _m
    cu = (cu[:_m.start()] + "#define WV9_CFGS(X) \\\n"
          + " \\\n".join(f"  X({c[0]}, {c[1]}, {c[2]}, {c[3]}, {c[4]})" for c in eval(_cfgs)) + "\n\n#ifdef WV_EMU"
          + cu[_m.end():])
# plan entries: (tag, batch, q_len, sliding, splits, cfg tuples (bn, st, nld, mode, var))
def _pairs(splits, cfgs):
    return [(ns, c) for ns in splits for c in cfgs]


_S = [(128, 4, 1, 0, 0), (128, 4, 1, 1, 0), (128, 4, 2, 1, 0), (64, 6, 1, 1, 0), (64, 6, 1, 0, 0), (128, 4, 1, 1, 16)]
_T = [(128, 4, 1, 1, 32), (128, 4, 1, 0, 32), (128, 4, 2, 1, 32)]
_SL = [(128, 4, 1, 1, 0), (64, 6, 1, 1, 0), (64, 6, 1, 0, 0), (128, 4, 1, 1, 16), (64, 6, 1, 1, 16), (64, 6, 1, 0, 16)]
PLAN = os.environ.get("R9_PLAN", repr([
    ('fB16', 16, 8, False, _pairs((8, 16), _S) + _pairs((132,), _T)),
    ('fB32', 32, 8, False, _pairs((4, 8), _S) + _pairs((132,), _T)),
    ('sB16', 16, 8, True, _pairs((8, 4), _SL) + _pairs((132,), _T[:1])),
    ('sB32', 32, 8, True, _pairs((4, 2), _SL) + _pairs((132,), _T[:1])),
    ('fB1', 1, 8, False, _pairs((132, 66), _SL)),
    ('sB1', 1, 8, True, _pairs((33, 17), [(64, 6, 1, 1, 16), (64, 6, 1, 0, 16), (128, 4, 1, 1, 16)])),
    ('sd16', 16, 1, True, _pairs((132,), _T[:1]) + _pairs((8,), [(64, 6, 1, 1, 16), (128, 4, 1, 1, 16)])),
    ('fd1', 1, 1, False, _pairs((132,), [(128, 4, 1, 1, 16), (128, 4, 1, 1, 0), (64, 6, 1, 1, 16)])),
    ('fd16', 16, 1, False, _pairs((132,), _T[:2]) + _pairs((8,), [(128, 4, 1, 1, 16)])),
]))
DIAG = os.environ.get("R9_DIAG", """[
 ('fB16', 16, (8,), ((128, 4, 1, 0, 1), (128, 4, 2, 0, 1), (128, 4, 4, 0, 1), (128, 3, 1, 0, 1), (128, 4, 1, 0, 2), (128, 4, 2, 0, 2), (64, 6, 1, 0, 1), (64, 6, 1, 0, 2))),
 ('fB32', 32, (4, 8), ((128, 4, 1, 0, 1), (128, 4, 2, 0, 1), (128, 4, 4, 0, 1), (128, 4, 1, 0, 2), (64, 6, 1, 0, 1))),
]""")
PROF = os.environ.get("R9_PROF", "[('fB16', 16, 8, (128, 4, 1, 1, 8)), ('fB32', 32, 4, (128, 4, 1, 1, 8))]")
tail = r'''

# ======== appended (CHECK ONLY, never submit): round-9 attention lab -- WV9 warp-specialized FP8 verify kernel
# Everything above is the board file cand_r8_frozen_a.py, unchanged (kernel_fn, _TABLE, its own builds). This block
# builds r9/wv9.cu as a SEPARATE extension (ad_wv9_*) and at import, on sm_90 only, times WV9 configs against the
# board's own route (kernel_fn) on synthetic scored-shape inputs (ctx 80000, agentic +-7.5%, page 1): cold L2 (512 MB
# read before every replay), CUDA-graph replay, median; every correct config self-checked (FP32 torch attention with
# the same E4M3 queries). Diagnostics (wrong results by design): LOADONLY / LOADVT ring bandwidth, XU microbench,
# cluster occupancy, PROF phase sums. Nothing here is used by kernel_fn. Inert on other GPUs.
_WV9_CU = r''' + "'''" + cu + "'''" + r'''
_WV9_DECL = ("void wv9_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, "
             "at::Tensor qkv, at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B, "
             "int64_t L, int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2, double eps, "
             "int64_t cfgid, int64_t window, at::Tensor invf, int64_t rope, at::Tensor prof, int64_t nomerge);\n"
             "std::vector<int64_t> wv9_cfgs();\nint64_t wv9_occ(int64_t cfgid, int64_t cluster);\n"
             "at::Tensor xu_bench(int64_t op, int64_t nwarps, int64_t grid, int64_t iters);")
_WV9 = {"mod": None, "err": None}
LAB_R9_BUDGET_S = 400.0
_R9_PLAN = ''' + PLAN + r'''
_R9_DIAG = ''' + DIAG + r'''
_R9_PROF = ''' + PROF + r'''


def _wv9_module():
    if _WV9["mod"] is None and _WV9["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            flags = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([] if major == 9 else ["-DWV_EMU"])
            import os as _os
            if major != 9 and _os.environ.get("R9_LINEINFO"):
                flags.append("-lineinfo")  # local sanitizer runs only
            if major != 9 and _os.environ.get("R9_SYNCLOAD"):
                flags.append("-DWV9_SYNC_LOAD")  # local racecheck of the barrier protocol (synchronous copies)
            tag = hashlib.sha1((_WV9_CU + arch + " ".join(flags)).encode()).hexdigest()[:12]
            t0 = time.time()
            _WV9["mod"] = load_inline(name=f"ad_wv9_{tag}", cpp_sources=_WV9_DECL, cuda_sources=_WV9_CU,
                                      functions=["wv9_launch", "wv9_cfgs", "wv9_occ", "xu_bench"],
                                      extra_cuda_cflags=flags, verbose=False)
            print(f"LAB r9 wv9 built in {time.time() - t0:.1f}s ({'wgmma' if major == 9 else 'emulation'})", flush=True)
        except Exception as e:  # noqa: BLE001
            _WV9["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"LAB r9 wv9 build failed: {_WV9['err']}", flush=True)
    return _WV9["mod"]


def _cid9(c):
    bn, st, nld, mode, var = c
    return bn | (st << 8) | (nld << 12) | (mode << 16) | (var << 20)


def _fmt9(ns, c):
    bn, st, nld, mode, var = c
    tags = [(1, "LOADONLY"), (2, "LOADVT"), (4, "nofc"), (8, "prof"), (16, "f"), (32, "tu"), (64, "vtr"), (128, "pexp"),
            (256, "pp"), (512, "clm"), (1024, "fmask")]
    return (f"wv9/s{ns}/bn{bn}/st{st}/ld{nld}/{'ovl' if mode else 'sync'}"
            + "".join("/" + n for bit, n in tags if var & bit))


def _run_wv9(data, ns, c, q8=None, prof=None, nomerge=0):
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    qkv = data["qkv"]
    dev = qkv.device
    if q8 is None:
        q8 = qkv if c[4] & 16 else _pre(data)  # FUSE (16): q norm/RoPE/E4M3 and the new K/V rows in the kernel
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    nslot = ns + batch if c[4] & 32 else batch * ns  # TU (32): ns CTAs in total, at most ns + batch partials
    ws = torch.empty((nslot * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((nslot * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    _wv9_module().wv9_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                             data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, ns,
                             qkv.stride(1), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, _cid9(c),
                             cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev),
                             int(bool(cfg["rope_theta"])), prof if prof is not None else ws, nomerge)
    return out


def _kv_bytes(data):
    cfg = data["config"]
    seq = data["seq_lens"].long() + cfg["q_len"]
    if cfg["window"]:
        lo = (data["seq_lens"].long() - (cfg["window"] - 1)).clamp(min=0)
        seq = seq - lo
    return float(seq.sum()) * (256 + 4)  # K + V rows (128 B each) + the page-table entry


def _lab_r9_misc(mod, dev):
    # XU microbench: ex2 / e4m3x2 pack / f16x2 pack / 2 ex2 + 1 e4m3x2 / FFMA, warp-instr per clk per SM
    try:
        names = ["ex2", "e4m3x2", "f16x2", "mix2ex2+1e4m3x2", "ffma"]
        ni = [8, 8, 8, 12, 8]
        for nw in (8, 16, 32):
            res = []
            for op in range(5):
                mod.xu_bench(op, nw, 132, 64)
                torch.cuda.synchronize()
                cyc = mod.xu_bench(op, nw, 132, 2048)
                torch.cuda.synchronize()
                c = float(cyc.double().median())
                res.append(f"{names[op]} {nw * 2048 * ni[op] / c:.3f}")
            print(f"LAB r9 XU warps/SM={nw}: warp-instr/clk/SM: " + " | ".join(res), flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"LAB r9 XU failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()
    try:
        for c in ((128, 4, 1, 1, 0), (64, 6, 1, 1, 0)):
            occ = [int(mod.wv9_occ(_cid9(c), cl)) for cl in (1, 2, 4, 8, 16)]
            print(f"LAB r9 OCC {_fmt9(0, c)}: CTAs/SM {occ[0]} | clusters of 2/4/8/16: {occ[1]}/{occ[2]}/{occ[3]}/{occ[4]}",
                  flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"LAB r9 OCC failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()


def _lab_r9(budget=LAB_R9_BUDGET_S):
    t0 = time.time()
    mod = _wv9_module()
    if mod is None:
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    have = set(int(x) for x in mod.wv9_cfgs())
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    tiny = torch.zeros(1, device=dev)
    emp = _graph_time(lambda: tiny.add_(1), flush)
    print(f"LAB r9 empty={emp:.2f} us (graph overhead, included in every number)", flush=True)
    _lab_r9_misc(mod, dev)
    # ---- R1: ring bandwidth (diagnostics, kernel only, q8 precomputed) vs the board's C1 decode on the same pool
    for si, (tag, batch, splits, cfgs) in enumerate(_R9_DIAG):
        if time.time() - t0 > budget:
            print(f"LAB r9 DIAG skip {tag}: budget", flush=True)
            continue
        try:
            dd = _synth(batch, 1, False, dev, seed=901 + si)
            td = _graph_time(lambda: kernel_fn(dd), flush)
            bd = _kv_bytes(dd)
            ch = _choice(dd["config"], dd["page_table"].shape)
            line = [f"board d{batch} {_fmt(ch)} {td:.2f} us = {bd / (td - emp) / 1e6:.2f} TB/s"]
            del dd
            data = _synth(batch, 8, False, dev, seed=901 + si)
            q8 = _pre(data)
            bv = _kv_bytes(data)
            for ns in splits:
                for c in cfgs:
                    if _cid9(c) not in have or time.time() - t0 > budget:
                        continue
                    try:
                        _run_wv9(data, ns, c, q8=q8, nomerge=1)
                        torch.cuda.synchronize()
                        t = _graph_time(lambda: _run_wv9(data, ns, c, q8=q8, nomerge=1), flush)
                        line.append(f"{_fmt9(ns, c)} {t:.2f} = {bv / (t - emp) / 1e6:.2f} TB/s")
                    except Exception as e:  # noqa: BLE001
                        line.append(f"{_fmt9(ns, c)} failed {type(e).__name__}: {str(e)[:80]}")
                        torch.cuda.synchronize()
            print(f"LAB r9 DIAG {tag} | " + " | ".join(line), flush=True)
            del data, q8
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            print(f"LAB r9 DIAG {tag} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
    # ---- verify shapes: correct configs vs the board route (full chain: pre-kernel + wv9 + merge)
    for si, (tag, batch, length, sliding, pairs) in enumerate(_R9_PLAN):
        if time.time() - t0 > budget:
            print(f"LAB r9 skip {tag}: budget", flush=True)
            continue
        try:
            data = _synth(batch, length, sliding, dev, seed=951 + si)
            bs = sorted({0, batch - 1})
            board = _choice(data["config"], data["page_table"].shape)
            out = kernel_fn(data)
            torch.cuda.synchronize()
            berr, bkerr = _self_check(data, out, bs, qf8=True)
            res = [[_graph_time(lambda: kernel_fn(data), flush), "board:" + _fmt(board), f"err={berr:.3g}", None]]
            for ns, c in pairs:
                if True:
                    if _cid9(c) not in have or time.time() - t0 > budget:
                        continue
                    try:
                        out = _run_wv9(data, ns, c)
                        torch.cuda.synchronize()
                        err, _ = _self_check(data, out, bs, qf8=True)
                        t = _graph_time(lambda: _run_wv9(data, ns, c), flush)
                        res.append([t, _fmt9(ns, c), f"err={err:.3g}", (ns, c, err)])
                    except Exception as e:  # noqa: BLE001
                        print(f"LAB r9 {tag} {_fmt9(ns, c)} failed: {type(e).__name__}: {str(e)[:160]}", flush=True)
                        torch.cuda.synchronize()
            print(f"LAB r9 {tag} L{length} | " + " ".join(f"{t:.2f}:{n}({e})" for t, n, e, _ in res), flush=True)
            ok = [r for r in res[1:] if r[3] is not None and r[3][2] < 0.03]
            fin = [res[0]] + sorted(ok, key=lambda r: r[0])[:3]
            if len(fin) > 1 and time.time() - t0 < budget:
                rt = {r[1]: [] for r in fin}
                for _ in range(3):
                    for r in fin:
                        fn = (lambda: kernel_fn(data)) if r[3] is None else (lambda w=r[3]: _run_wv9(data, w[0], w[1]))
                        rt[r[1]].append(_graph_time(fn, flush, 25))
                med = {n: sorted(v)[1] for n, v in rt.items()}
                tb = med[res[0][1]]
                best = min((v for n, v in med.items() if n != res[0][1]), default=float("nan"))
                print(f"LAB r9 FINAL {tag} | " + " ".join(f"{n}={v:.2f}" for n, v in med.items())
                      + f" | best WV9 {best:.2f} vs board {tb:.2f} ({100 * (best / tb - 1):+.1f}%)", flush=True)
                # second seed: board + the 2 best WV9 configs (self-checked again), 3 x 25 alternating
                if time.time() - t0 < budget:
                    d2 = _synth(batch, length, sliding, dev, seed=1951 + si)
                    fin2 = [fin[0]]
                    for r in sorted(fin[1:], key=lambda r: med[r[1]])[:2]:
                        o2 = _run_wv9(d2, r[3][0], r[3][1])
                        torch.cuda.synchronize()
                        e2, _ = _self_check(d2, o2, bs, qf8=True)
                        if e2 < 0.03:
                            fin2.append(r)
                    rt2 = {r[1]: [] for r in fin2}
                    for _ in range(3):
                        for r in fin2:
                            fn = (lambda: kernel_fn(d2)) if r[3] is None else (lambda w=r[3]: _run_wv9(d2, w[0], w[1]))
                            rt2[r[1]].append(_graph_time(fn, flush, 25))
                    med2 = {n: sorted(v)[1] for n, v in rt2.items()}
                    tb2 = med2[res[0][1]]
                    best2 = min((v for n, v in med2.items() if n != res[0][1]), default=float("nan"))
                    print(f"LAB r9 FINAL2 {tag} | " + " ".join(f"{n}={v:.2f}" for n, v in med2.items())
                          + f" | best WV9 {best2:.2f} vs board {tb2:.2f} ({100 * (best2 / tb2 - 1):+.1f}%)", flush=True)
                    del d2
            for ptag, pb, pns, pc in _R9_PROF:
                if ptag != tag or _cid9(pc) not in have or time.time() - t0 > budget:
                    continue
                try:
                    prof = torch.zeros((batch * pns * 16,), dtype=torch.int64, device=dev)  # >= grid x 16
                    for _ in range(3):
                        flush.sum()
                        _run_wv9(data, pns, pc, prof=prof)
                    torch.cuda.synchronize()
                    pr = prof.view(batch * pns, 16).double()
                    nt = pr[:, 8].sum()
                    ph = [float(pr[:, i].sum() / nt) for i in range(8)]
                    tot = [float(pr[:, i].sum() / nt) for i in (9, 10, 11)]
                    span = float((pr[:, 13] - pr[:, 12]).max()) / 1e3
                    nact = max(1, int((pr[:, 9] > 0).sum()))
                    print(f"LAB r9 PROF {tag} {_fmt9(pns, pc)} cycles/tile: cons wait {ph[0]:.0f} | QK {ph[1]:.0f} | "
                          f"softmax+pack {ph[2]:.0f} | PV {ph[3]:.0f} | cons total {tot[0]:.0f} || loader wait {ph[4]:.0f}"
                          f" | issue {ph[5]:.0f} | total {tot[1]:.0f} || transposer wait {ph[6]:.0f} | work {ph[7]:.0f}"
                          f" | total {tot[2]:.0f} || tiles/CTA {float(nt) / nact:.1f} | max CTA span {span:.1f} us",
                          flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"LAB r9 PROF {tag} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                    torch.cuda.synchronize()
            del data
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            print(f"LAB r9 {tag} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
    del flush
    torch.cuda.empty_cache()
    print(f"LAB r9 done {time.time() - t0:.1f}s", flush=True)


if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        _lab_r9()
    except Exception as _e:  # noqa: BLE001
        print(f"LAB r9 failed: {type(_e).__name__}: {str(_e)[:300]}", flush=True)
'''
src = board.rstrip("\n") + "\n" + tail
src = src.replace("# okc: problem=muse_attention_decode\n",
                  "# okc: problem=muse_attention_decode\n# r9 LAB CHECK FILE (never submit): board cand_r8_frozen_a.py + import-time WV9 lab\n", 1)
open(out_p, "w").write(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines (board {len(board.splitlines())})")
