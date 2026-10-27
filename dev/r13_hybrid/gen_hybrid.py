#!/usr/bin/env python3
"""Build cand_r13_hybrid_{lab,frozen}.py from cand_r12_a.py plus Nathen Fernandes v18.

Reads the public tree as data. Does not import it and does not execute it.
The generated file execs the adapted source only inside prepare, in a private
namespace, and only on sm_90 unless OKC_HYB_FORCE=1.

  python3 dev/r13_hybrid/gen_hybrid.py --mode lab
  python3 dev/r13_hybrid/gen_hybrid.py --mode frozen --from-log profiles/....log
  python3 dev/r13_hybrid/gen_hybrid.py --mode frozen --adopt qkv_gate:1,pooler:32
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import subprocess
import textwrap
import zlib
from pathlib import Path

ROOT = Path("/home/yannic/Documents/Repos/MuseSparkKernelChallenge")
CAND = ROOT / "dev/r12/cand_r12_a.py"
EXT = Path("/home/yannic/okc_ext/muse-bf16-proj")
V18 = EXT / "submission.py"
LICENSE = EXT / "LICENSE"
OUT_DIR = ROOT / "dev/r13_hybrid"
COMMIT = "86aff75e6aca72511bf9b41b6dc190bf1e763373"
REPO = "https://github.com/NathenFernandes/muse-bf16-proj"
BRANCH = "solution"
# Shapes ordered by published gap (ours - v18), largest first, so a prepare
# deadline still measures the rows that can move the board.
SHAPES = (
    ("qkv_gate", 256), ("pooler", 32), ("qkv_gate", 128), ("unpooler", 32),
    ("unpooler", 16), ("pooler", 1), ("pooler", 16), ("pooler", 8),
    ("qkv_gate", 16), ("unpooler", 1), ("router", 16), ("qkv_gate", 1),
    ("o", 1), ("router", 128), ("router", 1), ("qkv_gate", 8),
    ("o", 16), ("qkv_gate", 32), ("router", 32), ("unpooler", 8),
    ("unpooler", 256), ("router", 8), ("o", 128), ("o", 8),
    ("pooler", 256), ("pooler", 128), ("o", 32), ("router", 256),
    ("o", 256), ("unpooler", 128),
)

RUNTIME = r'''
# =============================================================================
# r13 hybrid arm. v18 source is the base64 blob below (zlib). It is adapted
# from the MIT-licensed submission named in the file header. Taken: the whole
# stacked prepare + kernel_fn, called as the other side of a paired A/B.
# Untouched (layer, m) keep cand_r12_a kernel_fn, the function _hyb_kernel_ours.
# Adopt only when the cold-L2 paired net ratio v18/ours <= 0.97, the official
# tolerances hold, extreme finite inputs stay finite where the FP64 reference
# is finite, and a NaN-poisoned graph replay still matches.
# =============================================================================
import base64 as _hyb_b64
import hashlib as _hyb_hash
import zlib as _hyb_zlib

HYBRID_LAB = @@HYBRID_LAB@@
HYBRID_ADOPT = @@HYBRID_ADOPT@@
_HYB_V18_SHA = "@@V18_SHA@@"
_HYB_COMMIT = "@@COMMIT@@"
_HYB_RATIO = 0.97
_HYB_DEADLINE = 260.0  # seconds from the start of our prepare; leave headroom under the 300 s cap
_HYB_SHAPES = @@SHAPES@@

_HYB_LICENSE = """@@LICENSE@@"""

_HYB_V18_B64 = """@@B64@@"""

_hyb_prepare_ours = prepare
_hyb_kernel_ours = kernel_fn


def _hyb_load():
    src = _hyb_zlib.decompress(_hyb_b64.b64decode(_HYB_V18_B64)).decode()
    digest = _hyb_hash.sha256(src.encode()).hexdigest()
    if digest != _HYB_V18_SHA:
        raise RuntimeError("v18 blob sha256 does not match the generator pin")
    ns = {"__name__": "nathen_v18", "__file__": "<nathen_v18 %s>" % _HYB_COMMIT}
    exec(compile(src, "<nathen_v18>", "exec"), ns)
    return ns


def _hyb_ref(x, w, router):
    return x.double() @ w.double().T


def _hyb_err(out, ref, router, probe, tight=True):
    """Judge-shaped check against the FP64 matmul. Returns (ok, reason).

    A product past the output dtype's max is allowed to be nonfinite: that is the
    rounded result, not the intermediate-overflow bug. `tight` is the official
    router 0.01% bar, used on ordinary inputs. Extreme inputs use the 1% bar and
    exist to reject nonfinite results where the reference still fits.
    """
    if out.shape != ref.shape:
        return False, "shape"
    if out.dtype != (torch.float32 if router else torch.bfloat16):
        return False, "dtype"
    limit = float(torch.finfo(out.dtype).max)
    out64 = out.double()
    comparable = torch.isfinite(ref) & (ref.abs() <= limit)
    if not bool(torch.isfinite(out64[comparable]).all()):
        return False, "nonfinite"
    if int(comparable.sum()) == 0:
        return True, "overflow-only"
    rn = ref[comparable].norm()
    if float(rn) < 1e-4:
        return True, "tiny"
    ec = float((out64 - ref)[comparable].norm() / rn)
    tol = 1e-4 if (router and tight) else 1e-2
    if ec > tol:
        return False, "l2 %.2e" % ec
    if probe and int(comparable.sum()) == ref.numel():
        rows = torch.arange(0, out.shape[0], 5, device=out.device)
        if rows.numel():
            rd = ref[rows]
            dd = (out64[rows] - rd).norm(dim=-1) / rd.norm(dim=-1).clamp(min=1e-30)
            worst = float(dd.max())
            if worst > 1e-3:
                return False, "probe %.2e" % worst
    return True, "%.2e" % ec


def _hyb_x_cases(m, k, dev, gen):
    """Normal probe row, a wide row, and the extreme finite cases."""
    cases = [("syn", _synthetic_x(m, k, gen, dev), True)]
    wide = torch.randn((m, k), generator=gen, device=dev)
    wide[0].fill_(32)
    cases.append(("wide", wide.to(torch.bfloat16), False))
    spike = torch.zeros((m, k), device=dev, dtype=torch.bfloat16)
    spike[0, (m * 17) % k] = torch.finfo(torch.bfloat16).max
    cases.append(("spike", spike, False))
    dense = torch.empty((m, k), device=dev, dtype=torch.bfloat16)
    dense.fill_(4096)
    cases.append(("dense4k", dense, False))
    tiny = torch.empty((m, k), device=dev, dtype=torch.bfloat16)
    tiny.fill_(torch.finfo(torch.bfloat16).tiny)
    cases.append(("tiny", tiny, False))
    return cases


def _hyb_eval(fn, x, w, router, probe, tight):
    out = fn(x)
    torch.cuda.synchronize()
    return _hyb_err(out, _hyb_ref(x, w, router), router, probe, tight)


def _hyb_poison(fn, x, w, router, tight=True):
    """Capture, smash the output with NaN, replay. A cached output fails this."""
    hold = {}

    def cap():
        hold["y"] = fn(x)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(x)
        fn(x)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cap()
    hold["y"].fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    ok, why = _hyb_err(hold["y"], _hyb_ref(x, w, router), router, False, tight)
    del g
    return ok, why


def _hyb_capture(fn):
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


def _hyb_paired(fn_a, fn_b, flush, reps):
    """Interleaved cold-L2 graph replays. Medians are microseconds, graph overhead included."""
    ga, gb = _hyb_capture(fn_a), _hyb_capture(fn_b)
    ta, tb = [], []
    try:
        for i in range(reps):
            order = ((ga, ta), (gb, tb)) if i % 2 == 0 else ((gb, tb), (ga, ta))
            for g, bucket in order:
                flush.sum()
                a = torch.cuda.Event(True)
                b = torch.cuda.Event(True)
                a.record()
                g.replay()
                b.record()
                bucket.append((a, b))
        torch.cuda.synchronize()
    finally:
        del ga, gb

    def med(pairs):
        ts = sorted(a.elapsed_time(b) * 1e3 for a, b in pairs)
        return ts[len(ts) // 2]

    return med(ta), med(tb)


def _hyb_net_ratio(us_v18, us_ours, empty):
    net_v = us_v18 - empty
    net_o = us_ours - empty
    if net_v <= 0.05 or net_o <= 0.05:
        return us_v18 / us_ours, us_v18, us_ours
    return net_v / net_o, net_v, net_o


def _hyb_skip_reason():
    if os.environ.get("OKC_HYB_SKIP") == "1":
        return "OKC_HYB_SKIP"
    cap = torch.cuda.get_device_capability()
    if cap[0] != 9 and os.environ.get("OKC_HYB_FORCE") != "1":
        return "sm_%d%d has no wgmma; v18 cubins stay unloaded" % cap
    return ""


def _hyb_data(layer, m, x, n):
    return {"x": x, "config": {"layer": layer, "n": n, "m": m, "k": x.shape[1]}}


def _hyb_screen(v18_fn, v18_st, ours_fn, state, weights, flush, empty, t0, lab):
    """Returns the list of (layer, m) to adopt. Prints one [hyb] line per shape."""
    dev = weights["router"].device
    gen = torch.Generator(device=dev).manual_seed(97531)
    adopted = []
    poisoned = False
    preset = set(HYBRID_ADOPT)
    for layer, m in _HYB_SHAPES:
        if not lab and (layer, m) not in preset:
            continue
        if poisoned:
            print("[hyb] %s m=%d kept ours (device poisoned)" % (layer, m), flush=True)
            continue
        if time.time() - t0 > _HYB_DEADLINE:
            print("[hyb] %s m=%d kept ours (prepare deadline)" % (layer, m), flush=True)
            continue
        n = _n_for(layer, m, weights[layer].shape[0])
        w = weights[layer][:n]
        k = w.shape[1]
        router = layer == "router"

        def call_v18(x, layer=layer, n=n):
            return v18_fn(_hyb_data(layer, x.shape[0], x, n), v18_st)

        num_why = "ok"
        stress_why = "ok"
        syn_x = None
        try:
            for name, x, probe in _hyb_x_cases(m, k, dev, gen):
                if name == "syn":
                    syn_x = x
                ok, why = _hyb_eval(call_v18, x, w, router, probe, name in ("syn", "wide"))
                if not ok:
                    if name in ("syn", "wide"):
                        num_why = "%s %s" % (name, why)
                    else:
                        stress_why = "%s %s" % (name, why)
                    break
        except Exception as exc:  # noqa: BLE001
            num_why = "%s: %s" % (type(exc).__name__, str(exc)[:80])
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                poisoned = True
        if num_why != "ok" or stress_why != "ok":
            print("[hyb] %s m=%d kept ours (num=%s stress=%s)" % (layer, m, num_why, stress_why), flush=True)
            continue
        if not lab:
            try:
                ok, why = _hyb_poison(call_v18, syn_x, w, router, True)
            except Exception as exc:  # noqa: BLE001
                ok, why = False, "%s: %s" % (type(exc).__name__, str(exc)[:80])
                try:
                    torch.cuda.synchronize()
                except Exception:  # noqa: BLE001
                    poisoned = True
            if not ok:
                print("[hyb] %s m=%d kept ours (poison %s)" % (layer, m, why), flush=True)
                continue
            adopted.append((layer, m))
            print("[hyb] %s m=%d frozen adopt=1 (%s)" % (layer, m, why), flush=True)
            continue
        x = _synthetic_x(m, k, gen, dev)
        data = _hyb_data(layer, m, x, n)
        try:
            us_o, us_v = _hyb_paired(
                lambda: ours_fn(data, state), lambda: v18_fn(data, v18_st), flush, 7)
            ratio, _, _ = _hyb_net_ratio(us_v, us_o, empty)
            if ratio <= 1.0:
                us_o2, us_v2 = _hyb_paired(
                    lambda: ours_fn(data, state), lambda: v18_fn(data, v18_st), flush, 15)
                us_o, us_v = us_o2, us_v2
                ratio, _, _ = _hyb_net_ratio(us_v, us_o, empty)
        except Exception as exc:  # noqa: BLE001
            print("[hyb] %s m=%d kept ours (time %s: %s)" % (layer, m, type(exc).__name__, str(exc)[:80]), flush=True)
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                poisoned = True
            continue
        adopt = ratio <= _HYB_RATIO
        poison_why = "skip"
        if adopt:
            try:
                ok, poison_why = _hyb_poison(call_v18, x, w, router, True)
                if ok:
                    spike = torch.zeros((m, k), device=dev, dtype=torch.bfloat16)
                    spike[0, 0] = torch.finfo(torch.bfloat16).max
                    ok, poison_why = _hyb_poison(call_v18, spike, w, router, False)
                adopt = ok
            except Exception as exc:  # noqa: BLE001
                adopt = False
                poison_why = "%s: %s" % (type(exc).__name__, str(exc)[:60])
                try:
                    torch.cuda.synchronize()
                except Exception:  # noqa: BLE001
                    poisoned = True
        if adopt:
            adopted.append((layer, m))
        print("[hyb] %s m=%d ours=%.3f v18=%.3f ratio=%.4f num=ok stress=ok poison=%s adopt=%d"
              % (layer, m, us_o, us_v, ratio, poison_why or "ok", int(adopt)), flush=True)
    return adopted


def prepare(weights):
    t0 = time.time()
    state = _hyb_prepare_ours(weights)
    t_ours = time.time() - t0
    why = _hyb_skip_reason()
    adopted = []
    t_v18 = 0.0
    if why:
        print("[hyb] skip v18 (%s); every route stays ours" % why, flush=True)
    elif time.time() - t0 > _HYB_DEADLINE - 40:
        print("[hyb] skip v18 (ours prepare already %.0fs)" % t_ours, flush=True)
    else:
        try:
            w18 = {k: v.detach().clone().contiguous() for k, v in weights.items()}
            ns = _hyb_load()
            tv = time.time()
            v18_st = ns["prepare"](w18)
            torch.cuda.synchronize()
            t_v18 = time.time() - tv
            dev = weights["router"].device
            flush = torch.empty(512 * 2 ** 20 // 4, dtype=torch.float32, device=dev)
            z = torch.zeros((), device=dev)
            empty = _graph_time(lambda: z.add_(0), flush, 7) if HYBRID_LAB else 0.0
            adopted = _hyb_screen(
                ns["kernel_fn"], v18_st, _hyb_kernel_ours, state, weights, flush, empty, t0, HYBRID_LAB)
            del flush
            if adopted:
                state["hyb_fn"] = ns["kernel_fn"]
                state["hyb_st"] = v18_st
                state["hyb_m"] = {(layer, m): 1 for layer, m in adopted}
                # Warm the branch the judge will capture.
                for layer, m in adopted:
                    n = _n_for(layer, m, weights[layer].shape[0])
                    x = torch.zeros((m, weights[layer].shape[1]), device=dev, dtype=torch.bfloat16)
                    kernel_fn(_hyb_data(layer, m, x, n), state)
                torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001
            adopted = []
            state.pop("hyb_m", None)
            print("[hyb] v18 arm failed (%s: %s); every route stays ours"
                  % (type(exc).__name__, str(exc)[:160]), flush=True)
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
    names = ",".join("%s:%d" % (layer, m) for layer, m in adopted) or "-"
    print("[hyb-sum] adopt=%s n=%d/30 ours_s=%.0f v18_s=%.0f prep=%.0f lab=%d"
          % (names, len(adopted), t_ours, t_v18, time.time() - t0, int(HYBRID_LAB)), flush=True)
    return state


def kernel_fn(data, state):
    tab = state.get("hyb_m")
    if tab:
        x = data["x"]
        m = x.shape[0]
        if tab.get((data["config"]["layer"], m)) and x.is_cuda and x.dtype == torch.bfloat16 \
                and x.is_contiguous() and x.data_ptr() % 16 == 0:
            return state["hyb_fn"](data, state["hyb_st"])
    return _hyb_kernel_ours(data, state)
'''


def _commit_ok() -> str:
    try:
        got = subprocess.check_output(["git", "-C", str(EXT), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit("cannot read v18 commit: %s" % exc)
    if got != COMMIT:
        raise SystemExit("v18 HEAD %s != pinned %s" % (got, COMMIT))
    return got


def _parse_adopt(text: str) -> list[tuple[str, int]]:
    last = None
    for line in text.splitlines():
        if "[hyb-sum]" in line and "adopt=" in line:
            last = line
    if last is None:
        raise SystemExit("log has no [hyb-sum] line")
    part = last.split("adopt=", 1)[1].split()[0]
    if part == "-":
        return []
    out = []
    for item in part.split(","):
        layer, m = item.rsplit(":", 1)
        if layer not in {"qkv_gate", "o", "pooler", "unpooler", "router"}:
            raise SystemExit("bad layer in %s" % item)
        out.append((layer, int(m)))
    return out


def _license_comments(text: str) -> str:
    body = "\n".join("# " + line if line else "#" for line in text.strip("\n").splitlines())
    return body + "\n"


def build(mode: str, adopt: list[tuple[str, int]]) -> Path:
    _commit_ok()
    cand = CAND.read_text()
    if not cand.startswith("# okc: problem=muse_bf16_proj\n"):
        raise SystemExit("cand_r12_a.py lost its okc header")
    v18 = V18.read_bytes()
    sha = hashlib.sha256(v18).hexdigest()
    # compile() does not execute. Confirms the blob is still the source we read.
    compile(v18.decode(), "<nathen_v18>", "exec")
    blob = base64.b64encode(zlib.compress(v18, 9)).decode()
    wrapped = "\n".join(textwrap.wrap(blob, 120))
    if zlib.decompress(base64.b64decode("".join(wrapped.split()))) != v18:
        raise SystemExit("v18 blob does not round-trip")
    if v18.decode().encode() != v18:
        raise SystemExit("v18 source is not stable utf-8")
    unknown = [pair for pair in adopt if pair not in SHAPES]
    if unknown:
        raise SystemExit("adopt list is not a subset of the scored shapes: %s" % (unknown,))
    lic = LICENSE.read_text()
    if "Copyright (c) 2026 Nathen Fernandes" not in lic or "Permission is hereby granted" not in lic:
        raise SystemExit("LICENSE text is not the MIT notice we pin")
    header = (
        "# okc: problem=muse_bf16_proj\n"
        "# r13 hybrid. Route code below this header is dev/r12/cand_r12_a.py from line 2, unchanged.\n"
        "# v18 arm: %s branch %s commit %s\n"
        "# Taken: the whole stacked prepare and kernel_fn (WGMMA / TMA / cluster reductions,\n"
        "# lossless BF16 packing, pinned cuBLASLt). Used for a scored (layer, m) only when the\n"
        "# in-prepare paired lab adopts it. MIT. No output cache, no work outside the timed call.\n"
        "#\n%s"
        % (REPO, BRANCH, COMMIT, _license_comments(lic))
    )
    runtime = (
        RUNTIME.replace("@@HYBRID_LAB@@", "True" if mode == "lab" else "False")
        .replace("@@HYBRID_ADOPT@@", repr(tuple(adopt)))
        .replace("@@V18_SHA@@", sha)
        .replace("@@COMMIT@@", COMMIT)
        .replace("@@SHAPES@@", repr(SHAPES))
        .replace("@@LICENSE@@", lic.strip("\n"))
        .replace("@@B64@@", wrapped)
    )
    # The second notice sits in _HYB_LICENSE and again as comments directly above the blob.
    text = header + cand[len("# okc: problem=muse_bf16_proj\n"):] + runtime
    if text.count("from __future__ import annotations") != 1:
        raise SystemExit("future import was duplicated or dropped")
    compile(text, "<hybrid>", "exec")
    if len(text.encode()) > 900_000:
        raise SystemExit("hybrid file is %d bytes, too close to the 1 MB cap" % len(text.encode()))
    name = "cand_r13_hybrid_lab.py" if mode == "lab" else "cand_r13_hybrid_frozen.py"
    path = OUT_DIR / name
    path.write_text(text)
    # Line map for the review guide. The cand body starts at the original line 2.
    lines = text.splitlines()
    blob_at = next(i for i, line in enumerate(lines, 1) if line.startswith("_HYB_V18_B64"))
    hybrid_at = next(i for i, line in enumerate(lines, 1) if line.startswith("# r13 hybrid arm"))
    cand_at = next(i for i, line in enumerate(lines, 1) if line.startswith('"""Skinny GEMMs'))
    print("wrote %s" % path)
    print("bytes %d sha256 %s" % (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()))
    print("v18 sha256 %s" % sha)
    print("lines header 1-%d | cand body %d-%d | hybrid runtime %d-%d | blob %d"
          % (cand_at - 1, cand_at, hybrid_at - 1, hybrid_at, len(lines), blob_at))
    print("mode %s adopt %s" % (mode, ",".join("%s:%d" % (a, b) for a, b in adopt) or "-"))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("lab", "frozen"), required=True)
    ap.add_argument("--adopt", default="", help="layer:m,layer:m for frozen mode")
    ap.add_argument("--from-log", default="", help="judge log / profile whose [hyb-sum] is the adopt list")
    args = ap.parse_args()
    if len(SHAPES) != 30 or len(set(SHAPES)) != 30:
        raise SystemExit("shape list is not the 30 scored shapes")
    if args.mode == "lab" and (args.adopt or args.from_log):
        raise SystemExit("lab mode measures; it does not take an adopt list")
    adopt: list[tuple[str, int]] = []
    if args.from_log:
        adopt = _parse_adopt(Path(args.from_log).read_text(errors="replace"))
    elif args.adopt:
        adopt = _parse_adopt("[hyb-sum] adopt=%s n=0/30" % args.adopt)
    build(args.mode, adopt)


if __name__ == "__main__":
    main()
