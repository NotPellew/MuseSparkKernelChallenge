"""Build the round-8 attention lab CHECK file (never submit): board problems/attention_decode/cand_r4_frozen_d.py
byte-identical + an appended import-time lab (sm_90 only): r8/wv8.cu (WGMMA full-verify WV with variant bits LAZY,
INTV and diagnostics) built as a SEPARATE module, timed against the board route (FA3 h128) on full verify B16/B32.
usage: python dev/r8ad/mk_r8lab.py <out.py> [plan-name]"""
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
board_p = os.path.join(ROOT, "problems/attention_decode/cand_r4_frozen_d.py")
cu_p = os.path.join(ROOT, "problems/attention_decode/r8/wv8.cu")
out_p = sys.argv[1]
board = open(board_p).read()
assert hashlib.md5(board.encode()).hexdigest() == "3383937c724891e704eb65d7a881112b", "board file changed"
cu = open(cu_p).read()
import re as _re
_vars = os.environ.get("R8_VARS")
if _vars:
    _m = _re.search(r"    WV8_CASE\(1\).*?\n#undef WV8_CASE", cu, _re.S)
    assert _m
    cu = cu[:_m.start()] + "    " + " ".join(f"WV8_CASE({v})" for v in eval(_vars)) + "\n#undef WV8_CASE" + cu[_m.end():]
assert "'''" not in cu
PLAN = os.environ.get("R8_PLAN", "[(16, (33,), (1, 5, 9, 13, 17, 33, 65, 129, 193)), (32, (16,), (1, 5, 9, 13, 17, 33, 65, 129, 193))]")
PROF = os.environ.get("R8_PROF", "[(16, 33, 257), (16, 33, 269), (32, 16, 257)]")
tail = r'''

# ======== appended (CHECK ONLY, never submit): round-8 attention lab -- WGMMA full-verify (WV8) variants + diagnostics
# Everything above is the board file cand_r4_frozen_d.py, unchanged (kernel_fn, _TABLE, its own WV build). This block
# builds r8/wv8.cu (variant bits: 1 DEFER, 2 FUSE, 4 LAZY rescale, 8 INTV integer V unpack, 16/32/64/128 DIAGNOSTICS
# load-only / no-exp / no-V^T / no-softmax (wrong results by design), 256 PROF clock64 phase sums) as a SEPARATE
# extension (ad_wv8_*), and at import, on sm_90 only, times the variants against the board's own route (kernel_fn ->
# FA3 h128 at full v16/v32) on synthetic full-verify inputs (ctx 80000, agentic +-7.5%, page 1): cold L2 (512 MB read
# before every replay), CUDA-graph replay, median; outputs self-checked (FP32 torch attention, same E4M3 queries).
# Nothing here is used by kernel_fn. Inert on other GPUs.
_WV8_CU = r''' + "'''" + cu + "'''" + r'''
_WV8_DECL = ("void wv_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, "
             "at::Tensor qkv, at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B, "
             "int64_t L, int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2, double eps, "
             "int64_t variant, int64_t window, at::Tensor invf, int64_t rope, at::Tensor prof);")
_WV8 = {"mod": None, "err": None}
LAB_R8_BUDGET_S = 260.0
_R8_PLAN = ''' + PLAN + r'''
_R8_PROF = ''' + PROF + r'''
_R8_DIAG = 16 | 32 | 64 | 128


def _wv8_module():
    if _WV8["mod"] is None and _WV8["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            flags = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([] if major == 9 else ["-DWV_EMU", "-DWV_STAGES=3"])
            tag = hashlib.sha1((_WV8_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _WV8["mod"] = load_inline(name=f"ad_wv8_{tag}", cpp_sources=_WV8_DECL, cuda_sources=_WV8_CU,
                                      functions=["wv_launch"], extra_cuda_cflags=flags, verbose=False)
            print(f"LAB r8 wv8 built in {time.time() - t0:.1f}s ({'wgmma' if major == 9 else 'emulation'})", flush=True)
        except Exception as e:  # noqa: BLE001
            _WV8["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"LAB r8 wv8 build failed: {_WV8['err']}", flush=True)
    return _WV8["mod"]


def _run_wv8(data, wc, prof=None):
    nsplit, variant = wc
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    qkv = data["qkv"]
    dev = qkv.device
    q8 = qkv if variant & 2 else _pre(data)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    ws = torch.empty((batch * nsplit * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((batch * nsplit * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    _wv8_module().wv_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                            data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, nsplit,
                            qkv.stride(1), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, variant,
                            cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev),
                            int(bool(cfg["rope_theta"])), prof if prof is not None else ws)
    return out


def _wv8_fmt(wc):
    ns, v = wc
    names = [(1, "d"), (2, "f"), (4, "lazy"), (8, "intv"), (16, "LOADONLY"), (32, "NOEXP"), (64, "NOVT"),
             (128, "NOSOFT"), (256, "prof"), (512, "fp8"), (1024, "st+1"), (2048, "emu25"), (4096, "emu50"), (8192, "coal"), (16384, "xwg")]
    return f"wv8/s{ns}" + "".join("/" + n for bit, n in names if v & bit)


def _lab_r8(budget=LAB_R8_BUDGET_S):
    t0 = time.time()
    if _wv8_module() is None:
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    tiny = torch.zeros(1, device=dev)
    print(f"LAB r8 empty={_graph_time(lambda: tiny.add_(1), flush):.2f} us (graph overhead, included in every number)",
          flush=True)
    for si, ent in enumerate(_R8_PLAN):
        batch, splits, variants = ent[:3]
        sliding = len(ent) > 3 and bool(ent[3])
        tagl = "s" if sliding else "f"
        if time.time() - t0 > budget:
            print(f"LAB r8 skip {tagl}B{batch}: budget", flush=True)
            continue
        try:
            data = _synth(batch, 8, sliding, dev, seed=801 + si)
            bs = sorted({0, batch - 1})
            board = _choice(data["config"], data["page_table"].shape)
            out = kernel_fn(data)
            torch.cuda.synchronize()
            berr, bkerr = _self_check(data, out, bs, qf8=True)
            res = [[_graph_time(lambda: kernel_fn(data), flush), "board:" + _fmt(board), f"err={berr:.3g}/{bkerr:.3g}",
                    None]]
            for ns in splits:
                for var in variants:
                    if time.time() - t0 > budget:
                        break
                    try:
                        out = _run_wv8(data, (ns, var))
                        torch.cuda.synchronize()
                        if var & _R8_DIAG:
                            err, kerr = float("nan"), float("nan")
                        else:
                            err, kerr = _self_check(data, out, bs, qf8=True)
                        t = _graph_time(lambda: _run_wv8(data, (ns, var)), flush)
                        res.append([t, _wv8_fmt((ns, var)), f"err={err:.3g}/{kerr:.3g}", (ns, var)])
                    except Exception as e:  # noqa: BLE001
                        print(f"LAB r8 {tagl}B{batch} {_wv8_fmt((ns, var))} failed: {type(e).__name__}: {str(e)[:160]}",
                              flush=True)
                        torch.cuda.synchronize()
            print(f"LAB r8 {tagl}B{batch} L8 | " + " ".join(f"{t:.2f}:{c}({e})" for t, c, e, _ in res), flush=True)
            ok = [r for r in res[1:] if r[3] is not None and not (r[3][1] & _R8_DIAG) and r[2][4:7] != "nan"
                  and float(r[2][4:].split("/")[0]) < 0.02]
            fin = [res[0]] + sorted(ok, key=lambda r: r[0])[:3]
            rt = {r[1]: [] for r in fin}
            for _ in range(3):
                for r in fin:
                    fn = (lambda: kernel_fn(data)) if r[3] is None else (lambda wc=r[3]: _run_wv8(data, wc))
                    rt[r[1]].append(_graph_time(fn, flush, 25))
            med = {c: sorted(v)[1] for c, v in rt.items()}
            tb = med[res[0][1]]
            print(f"LAB r8 FINAL {tagl}B{batch} | " + " ".join(f"{c}={v:.2f}" for c, v in med.items())
                  + f" | best WV8 {min((v for c, v in med.items() if c != res[0][1]), default=float('nan')):.2f}"
                  f" vs board {tb:.2f}", flush=True)
            for pe in _R8_PROF:
                pb, pns, pvar = pe[:3]
                if pb != batch or (len(pe) > 3 and bool(pe[3])) != sliding or time.time() - t0 > budget:
                    continue
                try:
                    prof = torch.zeros((batch * pns * 16,), dtype=torch.int64, device=dev)
                    for _ in range(3):
                        flush.sum()
                        _run_wv8(data, (pns, pvar), prof)
                    torch.cuda.synchronize()
                    pr = prof.view(batch * pns, 2, 8).double()
                    nt = pr[:, :, 6].sum()
                    ph = [float(pr[:, :, i].sum() / nt) for i in range(6)]
                    tot = sum(ph)
                    print(f"LAB r8 PROF {tagl}B{batch} {_wv8_fmt((pns, pvar))} cycles/tile/WG: wait+sync {ph[0]:.0f} | "
                          f"issue {ph[1]:.0f} | QKissue+VT+bar {ph[2]:.0f} | wgmma-wait {ph[3]:.0f} | softmax {ph[4]:.0f}"
                          f" | PVissue {ph[5]:.0f} | sum {tot:.0f} | tiles/WG {float(nt) / pr.shape[0] / 2:.1f}", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"LAB r8 PROF {tagl}B{batch} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                    torch.cuda.synchronize()
            del data
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            print(f"LAB r8 {tagl}B{batch} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
    del flush
    torch.cuda.empty_cache()
    print(f"LAB r8 done {time.time() - t0:.1f}s", flush=True)


if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        _lab_r8()
    except Exception as _e:  # noqa: BLE001
        print(f"LAB r8 failed: {type(_e).__name__}: {str(_e)[:300]}", flush=True)
'''
src = board.rstrip("\n") + "\n" + tail
src = src.replace("# okc: problem=muse_attention_decode\n",
                  "# okc: problem=muse_attention_decode\n# r8 LAB CHECK FILE (never submit): board cand_r4_frozen_d.py + import-time WV8 full-verify lab\n", 1)
open(out_p, "w").write(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines (board {len(board.splitlines())})")
