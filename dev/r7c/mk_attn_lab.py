"""Build the round-7 attention lab CHECK file (never submit): the board file problems/attention_decode/cand_r4_frozen_d.py
byte-identical + an appended import-time lab: the WGMMA full-verify prototype with the fence variants of
h200/candidates/attention_decode/round4/_r4d_wv_only_lab.py (its wv.cu, built as a SEPARATE module) timed against the
board's own route (kernel_fn) on full verify B1/B16/B32, cold L2, CUDA-graph replay, every WV config self-checked.
usage: python dev/r7c/mk_attn_lab.py"""
import hashlib
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
board_p = os.path.join(ROOT, "problems/attention_decode/cand_r4_frozen_d.py")
lab_p = os.path.join(ROOT, "h200/candidates/attention_decode/round4/_r4d_wv_only_lab.py")
out_p = os.path.join(ROOT, "problems/attention_decode/r7lab/cand_r7_wvlab.py")
board = open(board_p).read()
assert hashlib.md5(board.encode()).hexdigest() == "3383937c724891e704eb65d7a881112b", "board file changed"
lab = open(lab_p).read()
j0 = lab.index("_WV_CU = r'''")
j1 = lab.index("\n'''\n", j0) + 5
cu = lab[j0:j1].replace("_WV_CU = r'''", "_WVL_CU = r'''", 1)
k0 = lab.index("_WV_DECL = (")
k1 = lab.index(")\n", k0) + 2
decl = lab[k0:k1].replace("_WV_DECL = (", "_WVL_DECL = (", 1)
assert "wv_go<" in cu and "nofence" in cu and "batch" in cu
tail = r'''

# ======== appended (CHECK ONLY, never submit): round-7 attention lab -- WGMMA full-verify (WV) fence variants
# Everything above is the board file cand_r4_frozen_d.py, unchanged (kernel_fn, _TABLE, its own WV build). This block
# builds the H200-lab version of wv.cu (variant bits: 1 DEFER, 2 FUSE, 4 /nf = skip both per-tile proxy fences
# (DIAGNOSTIC: may be incorrect, read its err), 8 /t = K/V rows by TMA (no cp.async fence), 16 /b = BATCH: STAGES
# tiles per batch, one wait + one fence) as a SEPARATE extension (ad_wvl_*), and at import, on sm_90 only, times
# every variant against the board's own route (kernel_fn -> FA3 h128 at full v16/v32, WV s132/d at full v1) on
# synthetic full-verify B1/B16/B32 inputs (ctx 80000, agentic +-7.5%, page 1): cold L2 (512 MB read before every
# replay), CUDA-graph replay, median; every config's output is self-checked first (FP32 torch attention with the same
# E4M3 queries; err = output rel L2, kerr = new-key rel L2). Nothing here is used by kernel_fn. Inert on other GPUs.
''' + cu + decl + r'''_WVL = {"mod": None, "err": None}
LAB_R7_BUDGET_S = 170.0


def _wvl_module():
    if _WVL["mod"] is None and _WVL["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            flags = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([] if major == 9 else ["-DWV_EMU", "-DWV_STAGES=3"])
            tag = hashlib.sha1((_WVL_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _WVL["mod"] = load_inline(name=f"ad_wvl_{tag}", cpp_sources=_WVL_DECL, cuda_sources=_WVL_CU,
                                      functions=["wv_launch"], extra_cuda_cflags=flags, verbose=False)
            print(f"LAB r7 wvl built in {time.time() - t0:.1f}s ({'wgmma' if major == 9 else 'emulation'})", flush=True)
        except Exception as e:  # noqa: BLE001
            _WVL["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"LAB r7 wvl build failed: {_WVL['err']}", flush=True)
    return _WVL["mod"]


def _run_wvl(data, wc):
    """= _run_wv of the lab file, on the lab build (same pre-kernel, same workspace layout)."""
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
    _wvl_module().wv_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                            data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, nsplit,
                            qkv.stride(1), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, variant,
                            cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev),
                            int(bool(cfg["rope_theta"])))
    return out


def _wvl_fmt(wc):
    ns, v = wc
    return (f"wv/s{ns}" + ("/d" if v & 1 else "") + ("/f" if v & 2 else "") + ("/nf" if v & 4 else "")
            + ("/t" if v & 8 else "") + ("/b" if v & 16 else ""))


def _lab_r7(budget=LAB_R7_BUDGET_S):
    t0 = time.time()
    if _wvl_module() is None:
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    tiny = torch.zeros(1, device=dev)
    print(f"LAB r7 empty={_graph_time(lambda: tiny.add_(1), flush):.2f} us (graph overhead, included in every number)",
          flush=True)
    # full verify (q_len 8): B1 (board: WV s132/d), B16 / B32 (board: FA3 h128). Variants: 1 /d, 3 /d/f, 17 /d/b,
    # 19 /d/f/b, 9 /d/t, 5 /d/nf (diagnostic)
    plan = [(16, (16, 33), (1, 17, 19, 9, 5, 3)), (32, (8, 16), (1, 17, 19, 9, 5, 3)), (1, (132,), (1, 17, 19, 9, 5))]
    summary = []
    for si, (batch, splits, variants) in enumerate(plan):
        if time.time() - t0 > budget:
            print(f"LAB r7 skip fB{batch}: budget", flush=True)
            continue
        try:
            data = _synth(batch, 8, False, dev, seed=701 + si)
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
                        out = _run_wvl(data, (ns, var))
                        torch.cuda.synchronize()
                        err, kerr = _self_check(data, out, bs, qf8=True)
                        t = _graph_time(lambda: _run_wvl(data, (ns, var)), flush)
                        res.append([t, _wvl_fmt((ns, var)), f"err={err:.3g}/{kerr:.3g}", (ns, var)])
                    except Exception as e:  # noqa: BLE001
                        print(f"LAB r7 fB{batch} {_wvl_fmt((ns, var))} failed: {type(e).__name__}: {str(e)[:160]}",
                              flush=True)
                        torch.cuda.synchronize()
            print(f"LAB r7 fB{batch} L8 | " + " ".join(f"{t:.2f}:{c}({e})" for t, c, e, _ in res), flush=True)
            # finalists: board + the best three correct WV configs (excluding /nf), re-timed 3 rounds alternating
            ok = [r for r in res[1:] if r[3] is not None and not (r[3][1] & 4) and float(r[2][4:].split("/")[0]) < 0.01]
            fin = [res[0]] + sorted(ok, key=lambda r: r[0])[:3]
            rt = {r[1]: [] for r in fin}
            for _ in range(3):
                for r in fin:
                    fn = (lambda: kernel_fn(data)) if r[3] is None else (lambda wc=r[3]: _run_wvl(data, wc))
                    rt[r[1]].append(_graph_time(fn, flush, 25))
            med = {c: sorted(v)[1] for c, v in rt.items()}
            tb = med[res[0][1]]
            line = (f"LAB r7 FINAL fB{batch} | " + " ".join(f"{c}={v:.2f}" for c, v in med.items())
                    + (f" | best WV {min((v for c, v in med.items() if c != res[0][1]), default=float('nan')):.2f}"
                       f" vs board {tb:.2f}"))
            print(line, flush=True)
            summary.append(line)
            del data
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            print(f"LAB r7 fB{batch} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
    del flush
    torch.cuda.empty_cache()
    print(f"LAB r7 done {time.time() - t0:.1f}s", flush=True)


if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        _lab_r7()
    except Exception as _e:  # noqa: BLE001
        print(f"LAB r7 failed: {type(_e).__name__}: {str(_e)[:300]}", flush=True)
'''
src = board.rstrip("\n") + "\n" + tail
src = src.replace("# okc: problem=muse_attention_decode\n",
                  "# okc: problem=muse_attention_decode\n# r7 LAB CHECK FILE (never submit): board cand_r4_frozen_d.py + import-time WGMMA full-verify fence lab\n", 1)
os.makedirs(os.path.dirname(out_p), exist_ok=True)
open(out_p, "w").write(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines (board {len(board.splitlines())})")
