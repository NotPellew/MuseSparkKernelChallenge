"""E1: 12-bit lskc on the shapes that are still plain BF16.

o at m=1/8/16/32 (K=1024), qkv_gate at m=32 (K=8192), unpooler slice at m=1/8
(N=1024, K=4096). The format is the existing lskc pack (low byte + 4-bit code,
exact exception records). The kernel is the lskc kernel with two changes:

  * WK, the K-split warp count, is a template parameter. WK=8 on K=1024 gives
    each warp two 64-wide chunks, which is the geometry r7 and cz7 measured
    and did not keep. WK=1/2/4 gives 16/8/4 chunks per warp on that K.
  * Exception entries and row offsets are loaded into smem with a strided
    loop. The WK=8 kernel kept one record per thread, so a 64-row tile did
    not fit in a 64-thread block.

Lossless: _lskc_pack's decode mirror must match, and every one-hot probe row
must match the BF16 reference bit for bit. A config that fails either, or
whose exception list exceeds the lskc cap, is not timed.

Keep: worse of the two order-swapped cand/inc graph ratios <= 0.97, numerics
inside the freeze bar, poison replay clean. m=128/256 are not in this lab.

Local check (no scored prepare):
  OKC_MEM=10G dev/gpurun bash -c 'CUDA_HOME=/usr/local/cuda-13.4 .venv-judge/bin/python dev/r12/lab_e1.py --check'
H200 timing:
  python3 dev/r12/lab_e1.py --time --reps 11
"""
import hashlib
import importlib.util
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
if not os.environ.get("CUDA_HOME") and os.path.isdir("/usr/local/cuda-13.4"):
    os.environ["CUDA_HOME"] = "/usr/local/cuda-13.4"

import torch

path = os.path.join(HERE, "cand_r12_a.py")
spec = importlib.util.spec_from_file_location("cand_r12_a_e1", path)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

import reference

KEEP = 0.97
REPS_DEFAULT = 11
# var -> (NB, RBW, D, MINB, WK). S and evict are per launch. HILO is false, COMP is true.
VARS = {
    1: (1, 2, 2, 2, 2),
    2: (1, 4, 1, 2, 2),
    3: (1, 4, 1, 2, 1),
    4: (2, 4, 1, 2, 2),
    5: (2, 2, 2, 2, 2),
    6: (4, 2, 1, 2, 4),
    7: (4, 4, 1, 1, 2),
    8: (2, 1, 2, 2, 4),
    9: (4, 1, 1, 2, 4),
    10: (1, 2, 2, 2, 4),
    11: (1, 1, 2, 2, 2),
    12: (1, 1, 2, 2, 4),
}
# (name, layer, m, var, S, evict). Old lskc controls use var >= 100 and the
# already-built cand_r12_a kernel (WK=8).
JOBS = [
    # o, K=1024. Wide N tile, WK<=2 so a warp owns >= 8 chunks. S=1.
    ("o1-bn32wk2", "o", 1, 1, 1, 1),
    ("o1-bn64wk2", "o", 1, 2, 1, 1),
    ("o1-bn64wk1", "o", 1, 3, 1, 1),
    ("o1-bn32wk4", "o", 1, 10, 1, 1),
    ("o1-old132", "o", 1, 132, 1, 1),
    ("o1-old116", "o", 1, 116, 1, 0),
    ("o8-bn32wk2", "o", 8, 1, 1, 1),
    ("o8-bn64wk2", "o", 8, 2, 1, 1),
    ("o8-bn64wk1", "o", 8, 3, 1, 1),
    ("o8-old102", "o", 8, 102, 1, 1),
    ("o16-bn64wk2", "o", 16, 4, 1, 1),
    ("o16-bn32wk2", "o", 16, 5, 1, 1),
    ("o16-bn64mt8", "o", 16, 2, 1, 1),
    ("o16-old116", "o", 16, 116, 1, 0),
    ("o32-bn64wk2", "o", 32, 4, 1, 1),
    ("o32-bn32wk2", "o", 32, 5, 1, 1),
    ("o32-bn32wk4", "o", 32, 6, 1, 1),
    ("o32-bn64mt32", "o", 32, 7, 1, 1),
    ("o32-old108", "o", 32, 108, 1, 0),
    ("o32-old116", "o", 32, 116, 1, 0),
    # qkv m=32, K=8192. WK=4 (128 threads) and enough CTAs to fill the H200.
    ("q32-bn32wk4", "qkv_gate", 32, 6, 1, 1),
    ("q32-bn64wk2", "qkv_gate", 32, 7, 1, 1),
    ("q32-bn16wk4", "qkv_gate", 32, 8, 1, 1),
    ("q32-bn16mt32", "qkv_gate", 32, 9, 1, 1),
    ("q32-old108", "qkv_gate", 32, 108, 1, 0),
    # unpooler slice, N=1024, K=4096. BN=16 keeps 64 CTAs; BN=64 is the wide tile.
    ("u1-bn16wk2", "unpooler", 1, 11, 1, 1),
    ("u1-bn16wk4", "unpooler", 1, 12, 1, 1),
    ("u1-bn32wk2", "unpooler", 1, 1, 1, 1),
    ("u1-bn64wk2", "unpooler", 1, 2, 1, 1),
    ("u1-old132", "unpooler", 1, 132, 1, 1),
    ("u8-bn16wk2", "unpooler", 8, 11, 1, 1),
    ("u8-bn32wk2", "unpooler", 8, 1, 1, 1),
    ("u8-bn64wk2", "unpooler", 8, 2, 1, 1),
    ("u8-old102", "unpooler", 8, 102, 1, 1),
]


def _cuda_src():
    """The lskc kernel from cand_r12_a, with WK templated and a strided exception load."""
    text = open(path, encoding="utf-8").read()
    marker = '_LSK_SRC = r"""'
    starts = []
    i = 0
    while True:
        j = text.find(marker, i)
        if j < 0:
            break
        starts.append(j)
        i = j + len(marker)
    if len(starts) != 2:
        raise RuntimeError(f"expected 2 _LSK_SRC blocks, found {len(starts)}")
    body = text[starts[1] + len(marker):]
    end = body.find('\n"""')
    if end < 0:
        raise RuntimeError("lskc source has no terminator")
    src = body[:end]
    wk = "constexpr int WK = 8;  // warps per CTA, all splitting K\n\n"
    if src.count(wk) != 1:
        raise RuntimeError("WK constexpr not unique")
    src = src.replace(wk, "// e1: WK is a template parameter, not a constexpr of 8.\n\n", 1)
    repls = [
        (
            "template <int NB, int RBW, bool COMP>\n__host__ __device__ constexpr int smem_bytes(int S, int cap) {",
            "template <int NB, int RBW, bool COMP, int WK>\n__host__ __device__ constexpr int smem_bytes(int S, int cap) {",
        ),
        (
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP>\n"
            "__global__ void __launch_bounds__(WK * 32, MINB)\nlsk_kernel(",
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP, int WK>\n"
            "__global__ void __launch_bounds__(WK * 32, MINB)\nlsk_kernel(",
        ),
        (
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP>\nint launch(",
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP, int WK>\nint launch(",
        ),
        (
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP>\nint occupancy(",
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP, int WK>\nint occupancy(",
        ),
    ]
    for old, new in repls:
        if src.count(old) != 1:
            raise RuntimeError(f"template site not unique: {old[:60]}")
        src = src.replace(old, new, 1)
    src = src.replace("smem_bytes<NB, RBW, COMP>(", "smem_bytes<NB, RBW, COMP, WK>(")
    src = src.replace(
        "lsk_kernel<NB, RBW, D, HILO, MINB, COMP>",
        "lsk_kernel<NB, RBW, D, HILO, MINB, COMP, WK>",
    )
    old_load = """  // COMP: this CTA's exception list (entry t -> thread t, row offsets -> threads 0..BN), held in registers through
  // the main loop and only consumed in the epilogue, so the loads overlap the weight stream.
  int ent = 0;
  int offv = 0;
  if constexpr (COMP) {
    if (cap > 0) {
      const size_t gi = (size_t)tile * S + rank;
      if ((int)threadIdx.x < cap) ent = ldg_i(xent + gi * cap + threadIdx.x);
      if ((int)threadIdx.x <= BN) offv = ldg_i(xoff + gi * (BN + 1) + threadIdx.x);
    }
  }
"""
    if src.count(old_load) != 1:
        raise RuntimeError("register exception load not unique")
    src = src.replace(old_load, "  // e1: exception loads moved to the epilogue smem fill (strided).\n", 1)
    old_fill = """  if constexpr (COMP) {
    if (cap > 0) {
      if ((int)threadIdx.x < cap) es[threadIdx.x] = ent;
      if ((int)threadIdx.x <= BN) os[threadIdx.x] = offv;
    }
  }
"""
    new_fill = """  if constexpr (COMP) {
    if (cap > 0) {
      const size_t gi = (size_t)tile * S + rank;
      for (int t = (int)threadIdx.x; t < cap; t += WK * 32)
        es[t] = ldg_i(xent + gi * cap + t);
      for (int t = (int)threadIdx.x; t <= BN; t += WK * 32)
        os[t] = ldg_i(xoff + gi * (BN + 1) + t);
    }
  }
"""
    if src.count(old_fill) != 1:
        raise RuntimeError("smem exception fill not unique")
    src = src.replace(old_fill, new_fill, 1)
    macro = src.find("\n#define LSK_VARIANTS(X)")
    if macro < 0:
        raise RuntimeError("LSK_VARIANTS not found")
    head = src[:macro]
    lines = []
    for vid, (nb, rbw, d, mb, wk) in VARS.items():
        lines.append(f"  X({vid}, {nb}, {rbw}, {d}, false, {mb}, true, {wk})")
    variants = " \\\n".join(lines)
    tail = f"""
#define E1_VARIANTS(X) \\
{variants}

int64_t e1_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                  int64_t evict, int64_t minsmem, int64_t xent, int64_t xoff, int64_t cap, int64_t q4,
                  double neg_wa, int64_t stream) {{
#define X(VID, NB_, RBW_, D_, HL_, MB_, CP_, WK_) \\
  if (var == VID) return lsk::launch<NB_, RBW_, D_, HL_, MB_, CP_, WK_>((const void*)wp, (const void*)x, (void*)out, \\
      (int)M, (int)N, (int)K, (int)S, (int)evict, (int)minsmem, (const void*)xent, (const void*)xoff, (int)cap, \\
      (uint32_t)q4, (float)neg_wa, (cudaStream_t)stream);
  E1_VARIANTS(X)
#undef X
  return -1000;
}}
"""
    out = head + tail
    if "constexpr int WK" in out or "offv" in out or "int ent" in out:
        raise RuntimeError("transform left a WK=8 path in the source")
    if out.count("template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP, int WK>") != 3:
        raise RuntimeError("WK template count")
    if "t += WK * 32" not in out:
        raise RuntimeError("strided load missing")
    return out


_CPP = """
int64_t e1_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                  int64_t evict, int64_t minsmem, int64_t xent, int64_t xoff, int64_t cap, int64_t q4,
                  double neg_wa, int64_t stream);
"""


def build():
    from torch.utils.cpp_extension import load_inline

    src = _cuda_src()
    cc = torch.cuda.get_device_capability()
    arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
    tag = hashlib.sha1(src.encode()).hexdigest()[:10]
    bdir = os.path.join(tempfile.gettempdir(), f"okc_e1_{arch}_{tag}")
    os.makedirs(bdir, exist_ok=True)
    mod = load_inline(
        f"okc_e1_{tag}",
        _CPP,
        cuda_sources=src,
        functions=["e1_launch"],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
        build_directory=bdir,
        with_cuda=True,
        verbose=False,
    )
    print(f"LABE1 built sm_{arch} dir={bdir}", flush=True)
    return mod


def _legal(layer, m, n, k, var, s):
    if var >= 100:
        return base._lskc_ok(m, n, k, (var, s, 0, 0))
    if var not in VARS:
        return False
    nb, rbw, _d, _mb, _wk = VARS[var]
    return m <= base.LSK_MAX_ROWS * nb * 8 and n % (rbw * 16) == 0 and k % 64 == 0 and 1 <= s <= min(8, k // 64)


def _geo(var, k, s):
    if var >= 100:
        nb, rbw, d = base.LSKC_VARS[var]
        wk = 8
    else:
        nb, rbw, d, _mb, wk = VARS[var]
    nch = k // 64
    per = (nch // s + wk - 1) // wk
    return f"WK{wk} BN{rbw * 16} MT{nb * 8} D{d} S{s} ch{per}"


def _launch(mod, var, x, lc, n, s, evict):
    m, k = x.shape
    if var >= 100:
        _nb, rbw, _d = base.LSKC_VARS[var]
    else:
        _nb, rbw, _d, _mb, _wk = VARS[var]
    # Cached after the first eager call, so a captured replay only looks the pair up.
    # The WK=8 path reads lc["exc"] and does not fill it itself.
    got = base._lskc_exc(lc, rbw * 16, s)
    if got is None:
        raise RuntimeError(f"cap exceeded bn={rbw * 16} s={s}")
    if var >= 100:
        return base._lskc_run((var, s, evict, 0), x, lc, n)
    ent, off, cap = got
    # The strided load accepts any cap. Keep the format's own cap (256).
    if cap > base.LSKC_CAP_MAX:
        raise RuntimeError(f"cap {cap}")
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    err = mod.e1_launch(
        var, lc["planes"].data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, s, evict, 0,
        ent.data_ptr(), off.data_ptr(), cap, lc["q4"], lc["neg_wa"],
        torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(f"e1_launch var={var} cuda {err}")
    return out


def _pack_for(weights, layer, n):
    w = weights[layer][:n].contiguous()
    lc, why = base._lskc_pack(w)
    if not lc:
        return None, why
    return lc, ""


def _ref(layer, m, n, w):
    gen = torch.Generator(device=w.device).manual_seed(4242 + m + (0 if layer != "o" else 17))
    x = base._synthetic_x(m, w.shape[1], gen, w.device)
    refb = (x.double() @ w.double().T).to(torch.bfloat16)
    rb = refb.double()
    eb = float((base.F.linear(x, w).double() - rb).norm() / rb.norm().clamp(min=1e-30))
    return x, refb, rb, eb


def _probes_exact(x, out, refb):
    rows = [r for r in range(x.shape[0]) if int((x[r] != 0).sum()) == 1]
    if not rows:
        return False, "no probe"
    idx = torch.tensor(rows, device=out.device)
    if torch.equal(out[idx], refb[idx]):
        return True, f"probes {len(rows)}"
    ob = out[idx].view(torch.int16).to(torch.int32)
    rb = refb[idx].view(torch.int16).to(torch.int32)
    bad = (ob != rb).nonzero(as_tuple=False)
    p = bad[0]
    return False, f"probe ulp {int(ob[p[0], p[1]]) ^ int(rb[p[0], p[1]])} n={int(bad.shape[0])}"


def judge(out, refb, rb, eb, x):
    ok, why = base._r12_ok(out, refb, rb, eb, False)
    if not ok:
        return False, why
    pok, pwhy = _probes_exact(x, out, refb)
    if not pok:
        return False, pwhy
    return True, f"{why} {pwhy}"


def measure(fn, flush, reps, refb, rb, eb, x):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        y2 = fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    ok2, why2 = judge(y2, refb, rb, eb, x)
    if not ok2:
        return None, False, f"eager {why2}"
    hold = {}
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        hold["y"] = fn()
    y = hold["y"]
    err = "ok"
    for replay in (1, 2):
        y.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        ok, err = judge(y, refb, rb, eb, x)
        if not ok:
            del g
            return None, False, f"poison{replay} {err}"
    ev = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(reps)]
    for a, b in ev:
        flush.sum()
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    del g
    return ts[len(ts) // 2], True, err


def paired(cand, inc, flush, reps, refb, rb, eb, x):
    tc1, okc, whyc = measure(cand, flush, reps, refb, rb, eb, x)
    if not okc:
        return None, None, None, False, whyc
    ti1, oki, whyi = measure(inc, flush, reps, refb, rb, eb, x)
    if not oki:
        return tc1, None, None, False, f"inc {whyi}"
    ti2, oki2, whyi2 = measure(inc, flush, reps, refb, rb, eb, x)
    tc2, okc2, whyc2 = measure(cand, flush, reps, refb, rb, eb, x)
    if not (oki2 and okc2):
        return tc1, ti1, None, False, f"swap {whyi2} {whyc2}"
    ratios = sorted((tc1 / ti1, tc2 / ti2))
    return tc1, ti1, ratios[len(ratios) // 2], True, f"{whyc} r={tc1 / ti1:.4f}/{tc2 / ti2:.4f}"


def _selected():
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    return [j for j in JOBS if only is None or j[0] in only]


def run(mod, weights, state, flush, reps):
    if any(j[3] >= 100 for j in _selected()):
        if base._lsk_build() is None:
            print(f"LABE1 lskc build FAIL {base._LSK_ERR}", flush=True)
    packs = {}
    rows = []
    for name, layer, m, var, s, ev in _selected():
        n = reference.out_features(layer, m)
        k = weights[layer].shape[1]
        geo = _geo(var, k, s)
        if not _legal(layer, m, n, k, var, s):
            print(f"LABE1 {name} SKIP illegal {geo} m={m} n={n} k={k}", flush=True)
            rows.append((name, layer, m, None))
            continue
        key = (layer, n)
        if key not in packs:
            lc, why = _pack_for(weights, layer, n)
            packs[key] = (lc, why)
            if lc is None:
                print(f"LABE1 pack {layer} n={n} FAIL {why}", flush=True)
            else:
                print(f"LABE1 pack {layer} n={n} q={lc['q']} exc={lc['nexc']} "
                      f"bytes={lc['planes'].numel()}", flush=True)
        lc, why = packs[key]
        if lc is None:
            rows.append((name, layer, m, None))
            continue
        w = weights[layer][:n].contiguous()
        x, refb, rb, eb = _ref(layer, m, n, w)
        try:
            y = _launch(mod, var, x, lc, n, s, ev)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            print(f"LABE1 {name} FAIL {type(e).__name__}: {str(e)[:180]}", flush=True)
            rows.append((name, layer, m, None))
            continue
        ok, why = judge(y, refb, rb, eb, x)
        if not ok:
            print(f"LABE1 {name} NUM {why} {geo}", flush=True)
            rows.append((name, layer, m, None))
            continue
        inc_name = "none"
        if state is not None:
            b = next(bb for bb in base.M_BUCKETS if m <= bb)
            inc = state["table"].get((layer, b))
            inc_name = base._fmt(inc) if inc else "none"
        print(f"LABE1 {name} eager {why} {geo} inc={inc_name}", flush=True)
        if reps <= 0 or state is None:
            rows.append((name, layer, m, {"ok": True, "ratio": None, "geo": geo}))
            continue

        def cand(var=var, x=x, lc=lc, n=n, s=s, ev=ev):
            return _launch(mod, var, x, lc, n, s, ev)

        def inc_fn(layer=layer, x=x, n=n, state=state):
            return base.kernel_fn({"x": x, "config": {"layer": layer, "n": n}}, state)

        tc, ti, ratio, pok, pwhy = paired(cand, inc_fn, flush, reps, refb, rb, eb, x)
        if not pok:
            print(f"LABE1 {name} FAIL {pwhy}", flush=True)
            rows.append((name, layer, m, None))
            continue
        print(f"LABE1 {name} {tc:.2f} {ratio:.4f} inc={ti:.2f} {geo} {pwhy}", flush=True)
        rows.append((name, layer, m, {"ok": True, "ratio": ratio, "us": tc, "inc": ti, "geo": geo}))
    return rows


def decide(rows):
    by = {}
    for name, layer, m, item in rows:
        by.setdefault((layer, m), []).append((name, item))
    any_keep = False
    for key in sorted(by, key=lambda t: (t[0], t[1])):
        layer, m = key
        bits = []
        best = None
        for name, item in by[key]:
            if not item or item.get("ratio") is None:
                bits.append(f"{name}=FAIL")
                continue
            r = item["ratio"]
            bits.append(f"{name}={r:.4f}")
            if r <= KEEP and (best is None or r < best[0]):
                best = (r, name, item["geo"], item["us"], item["inc"])
        if best:
            any_keep = True
            print(f"DECISION {layer} m={m} KEEP {best[1]} {best[2]} "
                  f"ratio={best[0]:.4f} {best[3]:.2f}/{best[4]:.2f}", flush=True)
            print(f"LABWIN E1 {layer} m={m} {best[1]} {best[2]} {best[0]:.4f}", flush=True)
        else:
            print(f"DECISION {layer} m={m} no-keep {' '.join(bits)}", flush=True)
    return any_keep


def main():
    if "--dump" in sys.argv:
        src = _cuda_src()
        out = os.path.join(tempfile.gettempdir(), "e1_lskc.cu")
        open(out, "w", encoding="utf-8").write(src)
        print(f"dumped {len(src)} bytes {out}")
        return
    props = torch.cuda.get_device_properties(0)
    time_it = "--time" in sys.argv
    reps = REPS_DEFAULT
    if "--reps" in sys.argv:
        reps = int(sys.argv[sys.argv.index("--reps") + 1])
    if not time_it:
        reps = 0
    print(f"LABE1 device {props.name} sms={props.multi_processor_count} reps={reps}", flush=True)
    weights = reference.generate_weights(5151)
    mod = build()
    state = None
    if time_it:
        state = base.prepare({k: v.clone() for k, v in weights.items()})
        print("LABE1 prepare done", flush=True)
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
    rows = run(mod, weights, state, flush, reps)
    if reps > 0:
        decide(rows)
    else:
        failed = [name for name, _l, _m, item in rows if not item or not item.get("ok")]
        print(f"DECISION E1 {'FAIL ' + ' '.join(failed) if failed else 'numerics-ok'}", flush=True)
    print("LABE1 GREEN", flush=True)


if __name__ == "__main__":
    main()
