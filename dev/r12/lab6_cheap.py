"""B6 cheap half: one lzk variant with BN=128, S=2, no TMA, on pooler.

The frozen module's widest tile is BN=32 and its row cap is m=64, so this file
compiles a sibling extension. It does not edit cand_r11_b.py or cand_r12_a.py and
it does not install a scored route.

Variants in the sibling:
  80  NB=4 RBW=4 D=1 GM=2  BN=64  S=2   smem 80 KB  (fits this GPU; precision)
  81  NB=4 RBW=8 D=1 GM=2  BN=128 S=2   smem 160 KB (H200; this GPU opts out)

BN=256 at WK=8 and S=2 is 320 KB and is not compiled. GM=2 keeps the exception
patch in registers, so the 160 KB figure has no patch buffer.

Local contract: the extension builds, variant 80 matches an FP64 reference at
m=32, m=40 and m=128 (rel L2 < 5e-3, probe rows bit-exact), and variant 81
either does the same or returns a recorded launch error.

H200 timing (not run locally unless the 160 KB tile fits):
  python3 dev/r12/lab6_cheap.py --time --reps 8
Paired CUDA-graph replay, 512 MB L2 flush, against cand_r12_a kernel_fn.
"""
import hashlib
import importlib.util
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
if not os.environ.get("CUDA_HOME") and os.path.isdir("/usr/local/cuda-13.4"):
    os.environ["CUDA_HOME"] = "/usr/local/cuda-13.4"

import torch

path = os.path.join(HERE, "cand_r12_a.py")
spec = importlib.util.spec_from_file_location("cand_r12_a_lab6", path)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

import reference

# (var, NB, RBW, D, MINB, GM). GM=2: in-loop patch, no extra smem.
VAR_80 = (80, 4, 4, 1, 1, 2)  # BN = 64, local precision of the S=2 path
VAR_81 = (81, 4, 8, 1, 1, 2)  # BN = 128, the H200 cheap half
WK = 8
S = 2
BN256_SMEM = (WK + S) * (4 * 8 * 16 * 16) * 4  # RBW=16, not compiled


def smem_bytes(nb, rbw, s):
    e = nb * 8 * rbw * 16
    return (WK + (s if s > 1 else 0)) * e * 4


def patch_src(src):
    start = src.index("#define LZK_VARIANTS(X)")
    end = src.index("int64_t lzk_launch", start)
    macro = (
        "#define LZK_VARIANTS(X) \\\n"
        "  X(80, 4, 4, 1, 1, 2) X(81, 4, 8, 1, 1, 2)\n\n"
    )
    return src[:start] + macro + src[end:]


def build(src, cpp):
    from torch.utils.cpp_extension import load_inline

    cc = torch.cuda.get_device_capability()
    arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
    tag = hashlib.md5(src.encode()).hexdigest()[:10]
    bdir = os.path.join(tempfile.gettempdir(), f"okc_lzk_b6_{arch}_{tag}")
    os.makedirs(bdir, exist_ok=True)
    os.makedirs("/tmp", exist_ok=True)
    link = "/tmp/okc_lzk_b6_latest"
    try:
        if os.path.islink(link) or os.path.exists(link):
            os.remove(link)
        os.symlink(bdir, link)
    except OSError as e:
        print(f"LAB6 link {type(e).__name__}: {e}", flush=True)
    t0 = time.time()
    mod = load_inline(
        "okc_lzk_b6",
        cpp,
        cuda_sources=src,
        functions=["lzk_launch", "lzk_occupancy", "lzk_decode_launch"],
        extra_cuda_cflags=["-O3", "-Xptxas=-v", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
        build_directory=bdir,
        verbose=False,
    )
    print(f"LAB6 built {time.time() - t0:.1f}s sm_{arch} dir={bdir}", flush=True)
    return mod, arch, bdir


def launch(mod, var, x, enc, n, s):
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    stream = torch.cuda.current_stream().cuda_stream
    err = int(mod.lzk_launch(
        var, enc["wz"].data_ptr(), enc["rec"].data_ptr(), x.data_ptr(), out.data_ptr(),
        m, n, k, s, 0, 0, int(enc["q4"]), float(enc["neg_wa"]), 1 if enc["nexc"] else 0, stream))
    if err:
        raise RuntimeError(f"cuda {err}")
    return out


def check(mod, var, w, enc, ecols, m, gen):
    n, k = w.shape
    x, pr = base._lzk_x(m, k, gen, w.device, ecols)
    if x.data_ptr() % 16:
        return f"x align {x.data_ptr() % 16}"
    ref = x.double() @ w.double().T
    out = launch(mod, var, x, enc, n, S)
    torch.cuda.synchronize()
    out = launch(mod, var, x, enc, n, S)
    torch.cuda.synchronize()
    if out.dtype != torch.bfloat16 or tuple(out.shape) != (m, n) or not bool(torch.isfinite(out).all()):
        return "bad output"
    err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
    if not err < 5e-3:
        return f"err {err:.3e}"
    if not torch.equal(out[pr], ref[pr].to(torch.bfloat16)):
        return f"probe err {err:.3e}"
    return err


def ecols_of(w, enc):
    b = w.contiguous().view(torch.int16).to(torch.int32)
    hi7 = (b >> 8) & 0x7F
    nrows = min(1024, w.shape[0])
    ex = ~((hi7[:nrows] >= enc["q"]) & (hi7[:nrows] < enc["q"] + 8))
    return ex.nonzero(as_tuple=True)[1][:64].tolist()


def capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def paired(g_inc, g_cand, flush, reps):
    ev_i, ev_c = [], []
    for i in range(reps):
        seq = ((g_inc, ev_i), (g_cand, ev_c)) if i % 2 == 0 else ((g_cand, ev_c), (g_inc, ev_i))
        for g, bucket in seq:
            flush.sum()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            bucket.append((a, b))
    torch.cuda.synchronize()
    ti = [a.elapsed_time(b) * 1e3 for a, b in ev_i]
    tc = [a.elapsed_time(b) * 1e3 for a, b in ev_c]
    ratios = sorted(c / i for i, c in zip(ti, tc) if i > 0)
    med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
    return med(ti), med(tc), ratios[len(ratios) // 2]


def time_shape(mod, state, w, enc, ecols, m, reps, flush):
    n, k = w.shape
    gen = torch.Generator(device=w.device).manual_seed(7000 + m)
    x, _pr = base._lzk_x(m, k, gen, w.device, ecols)
    hold = {}

    def inc_fn(x=x, m=m, n=n, k=k):
        y = base.kernel_fn({"x": x, "config": {"m": m, "n": n, "k": k, "layer": "pooler"}}, state)
        hold["y"] = y
        return y

    y_inc = inc_fn()
    torch.cuda.synchronize()
    ref = x.double() @ w.double().T
    inc_err = float((y_inc.double() - ref).norm() / ref.norm().clamp(min=1e-30))
    out = launch(mod, VAR_81[0], x, enc, n, S)
    torch.cuda.synchronize()
    err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
    if not err < 5e-3:
        print(f"LAB6 pooler {m} prec {err:.3e} inc={inc_err:.3e}", flush=True)
        return
    g_inc = capture(inc_fn)
    held = {}

    def launch_hold(held=held, x=x, n=n):
        held["y"] = launch(mod, VAR_81[0], x, enc, n, S)

    g = capture(launch_hold)
    held["y"].fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    errp = float((held["y"].double() - ref).norm() / ref.norm().clamp(min=1e-30))
    if not (errp < 5e-3 and bool(torch.isfinite(held["y"]).all())):
        print(f"LAB6 pooler {m} poison {errp:.3e}", flush=True)
        return
    ti, tc, ratio = paired(g_inc, g, flush, reps)
    pct = 100.0 * (1.0 - ratio)
    print(f"LAB6 pooler {m} BN=128 S=2 {tc:.2f} {pct:.2f} {ratio:.4f} inc={ti:.2f} err={err:.3e}",
          flush=True)
    if ratio <= 0.97:
        print(f"LABWIN pooler {m} {pct:.2f} b6 BN=128 S=2", flush=True)


def main():
    time_it = "--time" in sys.argv
    reps = 8
    if "--reps" in sys.argv:
        reps = int(sys.argv[sys.argv.index("--reps") + 1])
    props = torch.cuda.get_device_properties(0)
    optin = int(getattr(props, "shared_memory_per_block_optin", 0) or 0)
    print(f"LAB6 device {props.name} sms={props.multi_processor_count} optin={optin} "
          f"bn64={smem_bytes(4, 4, S)} bn128={smem_bytes(4, 8, S)} bn256={BN256_SMEM}", flush=True)
    print("LAB6 bn256 not compiled (320 KB at WK=8 S=2)", flush=True)
    src = patch_src(base._LZK_SRC)
    assert "X(81, 4, 8, 1, 1, 2)" in src and "X(39, 4, 2, 1, 2, 2)" not in src
    mod, _arch, bdir = build(src, base._LZK_CPP)
    print(f"LAB6 SO {bdir}", flush=True)

    raw = reference.generate_weights(1234)
    w = raw["pooler"]
    enc, why = base._lzk_encode(w)
    if enc is None:
        print(f"LAB6 FAIL encode {why}", flush=True)
        return 1
    why = None
    # decode check uses the sibling module; do not store it on the base (prepare builds the real lzk)
    nblk = (w.shape[0] // 16) * (w.shape[1] // 64)
    dec = torch.empty((w.shape[0] // 16, w.shape[1] // 64, 4, 32, 8), dtype=torch.bfloat16, device=w.device)
    derr = int(mod.lzk_decode_launch(enc["wz"].data_ptr(), dec.data_ptr(), nblk, int(enc["q4"]),
                                      torch.cuda.current_stream().cuda_stream))
    torch.cuda.synchronize()
    if derr:
        print(f"LAB6 FAIL decode cuda {derr}", flush=True)
        return 1
    saved = base._LZK
    base._LZK = mod
    try:
        why = base._lzk_verify(w, enc)
    finally:
        base._LZK = saved
    if why:
        print(f"LAB6 FAIL verify {why}", flush=True)
        return 1
    print(f"LAB6 encode q={enc['q']} nexc={enc['nexc']} maxblk={enc['maxblk']}", flush=True)
    ecols = ecols_of(w, enc)
    gen = torch.Generator(device=w.device).manual_seed(97531)

    for m in (32, 40, 128):
        try:
            got = check(mod, VAR_80[0], w, enc, ecols, m, gen)
        except Exception as e:  # noqa: BLE001
            print(f"LAB6 bn64 m={m} FAIL {type(e).__name__}: {str(e)[:180]}", flush=True)
            return 1
        if not isinstance(got, float):
            print(f"LAB6 bn64 m={m} FAIL {got}", flush=True)
            return 1
        print(f"LAB6 bn64 m={m} err={got:.3e}", flush=True)

    wide_ok = False
    try:
        got = check(mod, VAR_81[0], w, enc, ecols, 128, gen)
        if isinstance(got, float):
            print(f"LAB6 bn128 m=128 err={got:.3e}", flush=True)
            got256 = check(mod, VAR_81[0], w, enc, ecols, 256, gen)
            if not isinstance(got256, float):
                print(f"LAB6 bn128 m=256 FAIL {got256}", flush=True)
                return 1
            print(f"LAB6 bn128 m=256 err={got256:.3e}", flush=True)
            wide_ok = True
        else:
            print(f"LAB6 bn128 FAIL {got}", flush=True)
            return 1
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace("\n", " ")[:200]
        print(f"LAB6 bn128 SKIP {type(e).__name__}: {msg}", flush=True)
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        if optin and optin >= smem_bytes(4, 8, S):
            print("LAB6 FAIL bn128 opted-in smem was large enough", flush=True)
            return 1

    if time_it and wide_ok:
        state = base.prepare({k: v.clone() for k, v in raw.items()})
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=w.device)
        for m in (128, 256):
            try:
                time_shape(mod, state, w, enc, ecols, m, reps, flush)
            except Exception as e:  # noqa: BLE001
                print(f"LAB6 pooler {m} time FAIL {type(e).__name__}: {str(e)[:180]}", flush=True)
                return 1
    elif time_it:
        print("LAB6 time skipped (BN=128 did not launch)", flush=True)
    print("LAB6 GREEN", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
