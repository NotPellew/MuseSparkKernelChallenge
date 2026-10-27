"""Freeze r12 lab winners onto cand_r11_b.py.

Reads LABWIN lines from a lab log. A line is emitted only for a confirmed paired median
cand/inc <= 0.97 that is not the incumbent. One winner per (layer, m), the largest gain.

  lt   -> extend LT_FROZEN (the existing _lt_apply self-check keeps the current route on failure)
          and raise LT_WS_BYTES if a blob needs more than the 32 MB workspace
  qk   -> quack GemmConfig, installed only when prepare's own precision + poison-replay pass,
          and only on SM90 (H200). Any other GPU keeps the current route.
  cublas / cublas_t / addmm -> table override after the same prepare self-check

No runtime autotune. The current route is the fallback whenever a check fails.

usage:
  python3 dev/r12/mk_r12.py <lab.log>            # writes dev/r12/cand_r12_a.py
  python3 dev/r12/mk_r12.py --self-test
"""
import ast
import hashlib
import os
import re
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BASE = os.path.join(ROOT, "dev", "r11", "cand_r11_b.py")
OUT = os.path.join(HERE, "cand_r12_a.py")
BASE_MD5 = "2543c8d7b04ef121db8fa597a56650bc"

LT_RE = re.compile(
    r"^LABWIN (\w+) (\d+) ([0-9.]+) lt (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)\s*$")
QK_RE = re.compile(
    r"^LABWIN (\w+) (\d+) ([0-9.]+) qk (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)\s*$")
LIB_RE = re.compile(r"^LABWIN (\w+) (\d+) ([0-9.]+) (cublas_t|cublas|addmm)\s*$")
# router store-kernel (split forced to 1). Parsed so a win is not dropped on the floor.
# The installer is not in this generator yet: main() refuses to write cand_r12_a.py while any
# tz line with pct >= 3 is present.
TZ_RE = re.compile(r"^LABWIN router (\d+) ([0-9.]+) tz (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)\s*$")


def parse_tz(text):
    """router m -> (pct, (bm, bn, bk, nw, ns, sw)). Highest pct, and only pct >= 3."""
    best = {}
    for line in text.splitlines():
        m = TZ_RE.match(line.strip())
        if not m:
            continue
        mm, pct = int(m.group(1)), float(m.group(2))
        if pct < 3.0:
            continue
        spec = tuple(int(m.group(i)) for i in range(3, 9))
        if mm not in best or pct > best[mm][0]:
            best[mm] = (pct, spec)
    return best


def parse_wins(text):
    """(layer, m) -> (pct, kind, payload). Highest pct wins a shape."""
    best = {}
    for line in text.splitlines():
        line = line.strip()
        m = LT_RE.match(line)
        if m:
            layer, mm, pct = m.group(1), int(m.group(2)), float(m.group(3))
            wt = int(m.group(4))
            attrs = tuple(int(m.group(i)) for i in range(5, 14))
            ws = int(m.group(14))
            kind, payload = "lt", (wt, attrs, ws)
        else:
            m = QK_RE.match(line)
            if m:
                layer, mm, pct = m.group(1), int(m.group(2)), float(m.group(3))
                kind, payload = "qk", tuple(int(m.group(i)) for i in range(4, 12))
            else:
                m = LIB_RE.match(line)
                if not m:
                    continue
                layer, mm, pct = m.group(1), int(m.group(2)), float(m.group(3))
                kind, payload = m.group(4), None
        if pct < 3.0:
            continue
        key = (layer, mm)
        if key not in best or pct > best[key][0]:
            best[key] = (pct, kind, payload)
    return best


def _tail(wins):
    lts, qks, libs = [], [], []
    ws_need = 32 * 2**20
    for (layer, m), (pct, kind, payload) in sorted(wins.items()):
        if kind == "lt":
            wt, attrs, ws = payload
            lts.append((layer, m, wt, attrs, ws, pct))
            ws_need = max(ws_need, ws)
        elif kind == "qk":
            qks.append((layer, m, payload, pct))
        else:
            libs.append((layer, m, kind, pct))
    lt_lit = ", ".join(repr((layer, m)) + ": " + repr((wt, attrs)) for layer, m, wt, attrs, ws, pct in lts)
    qk_lit = ", ".join(repr((layer, m)) + ": " + repr(spec) for layer, m, spec, pct in qks)
    lib_lit = ", ".join(repr((layer, m)) + ": " + repr(kind) for layer, m, kind, pct in libs)
    notes = "\n".join(
        f"        #   {layer} m={m} {kind} {pct:.2f}%  {payload}"
        for (layer, m), (pct, kind, payload) in sorted(wins.items()))
    return textwrap.dedent(f"""
        # ======== appended: r12 frozen GEMMs (dev/r12/mk_r12.py)
        # Confirmed paired wins from the r12 lab, each >= 3% and not the incumbent.
        # The current route stays wherever a choice fails its prepare self-check.
{notes}
        R12_LT = {{{lt_lit}}}
        R12_QK = {{{qk_lit}}}
        R12_LIB = {{{lib_lit}}}
        R12_WS_NEED = {ws_need}

        # Keys this file replaces. If the new blob is rejected or fails _lt_err, put the
        # previous frozen algo back. The pre-LT table entry is a slower fallback than that.
        R12_LT_PREV = {{k: LT_FROZEN[k] for k in R12_LT if k in LT_FROZEN}}
        LT_FROZEN = {{**LT_FROZEN, **R12_LT}}
        if R12_WS_NEED > LT_WS_BYTES:
            LT_WS_BYTES = R12_WS_NEED

        _lt_apply_r12_base = _lt_apply


        def _lt_apply(state, weights):
            global LT_FROZEN
            _lt_apply_r12_base(state, weights)
            missed = []
            for key, (wt, attrs) in R12_LT.items():
                cur = state["table"].get(key)
                landed = (cur is not None and cur[0] == "lt" and int(cur[1][1]) == int(wt)
                          and tuple(int(v) for v in cur[1][2][3]) == tuple(int(v) for v in attrs))
                if not landed and key in R12_LT_PREV:
                    missed.append(key)
            if not missed:
                return
            saved = LT_FROZEN
            LT_FROZEN = {{k: R12_LT_PREV[k] for k in missed}}
            try:
                _lt_apply_r12_base(state, weights)
                print("[r12] restored previous lt "
                      + " ".join(f"{{layer[:3]}}{{m}}" for layer, m in missed), flush=True)
            finally:
                LT_FROZEN = saved

        _R12_QFN = {{"fn": None}}


        def _r12_ref(layer, m, n, weights):
            w = weights[layer][:n]
            gen = torch.Generator(device=w.device).manual_seed(4242 + m + (0 if layer != "o" else 17))
            x = _synthetic_x(m, w.shape[1], gen, w.device)
            refb = (x.double() @ w.double().T).to(torch.bfloat16)
            rb = refb.double()
            eb = float((F.linear(x, w).double() - rb).norm() / rb.norm().clamp(min=1e-30))
            return x, w, refb, rb, eb


        def _r12_ok(out, refb, rb, eb, bit_exact):
            if out.dtype != torch.bfloat16 or tuple(out.shape) != tuple(rb.shape) or not bool(torch.isfinite(out).all()):
                return False, "bad output"
            ec = float((out.double() - rb).norm() / rb.norm().clamp(min=1e-30))
            if ec > max(PREC_FLOOR, PREC_RATIO * eb):
                return False, f"err {{ec:.1e}}"
            rows = torch.arange(0, out.shape[0], 5, device=out.device)
            if bit_exact:
                if not torch.equal(out[rows], refb[rows]):
                    return False, "probe"
            else:
                diff = (out[rows].double() - refb[rows].double()).norm(dim=-1) / refb[rows].double().norm(dim=-1).clamp(min=1e-30)
                if float(diff.max()) > 1e-3:
                    return False, f"probe {{float(diff.max()):.1e}}"
            return True, f"{{ec:.1e}}"


        def _r12_poison_ok(fn, refb, rb, eb, bit_exact):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                fn()
                fn()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            hold = {{}}

            def cap():
                hold["y"] = fn()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cap()
            y = hold["y"]
            y.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            del g
            return _r12_ok(y, refb, rb, eb, bit_exact)


        def _r12_apply_lib(state, weights):
            adopted = []
            for (layer, m), kind in sorted(R12_LIB.items()):
                n = _n_for(layer, m, state[layer].shape[0])
                x, w, refb, rb, eb = _r12_ref(layer, m, n, state)
                added_wt = False
                if kind == "cublas_t" and layer not in state.get("wt", {{}}):
                    state.setdefault("wt", {{}})[layer] = state[layer].t().contiguous()
                    added_wt = True
                wt = state.get("wt", {{}}).get(layer)

                def run(kind=kind, wt=wt, w=w, x=x, n=n):
                    if kind == "cublas_t":
                        return torch.mm(x, wt[:, :n])
                    if kind == "addmm":
                        return torch.addmm(state["zb"][:n], x, w.T)
                    return x @ w.T

                try:
                    out = run()
                    torch.cuda.synchronize()
                    ok, why = _r12_ok(out, refb, rb, eb, True)
                    if ok:
                        ok, why = _r12_poison_ok(run, refb, rb, eb, True)
                except Exception as e:  # noqa: BLE001
                    ok, why = False, f"{{type(e).__name__}}: {{str(e)[:80]}}"
                    torch.cuda.synchronize()
                if ok:
                    state["table"][(layer, m)] = (kind,)
                    adopted.append(f"{{layer[:3]}}{{m}}:{{kind}}")
                else:
                    if added_wt:
                        state["wt"].pop(layer, None)
                    print(f"[r12] {{layer[:3]}}{{m}} kept {{_fmt(state['table'][(layer, m)])}} ({{why}})", flush=True)
            return adopted


        def _r12_apply_qk(state, weights):
            if not R12_QK:
                return []
            cap = torch.cuda.get_device_capability()
            if cap[0] != 9:
                print(f"[r12] quack kept off sm_{{cap[0]}}{{cap[1]}} (frozen configs are SM90)", flush=True)
                return []
            try:
                from quack.gemm_config import GemmConfig as QGemmConfig
                from quack.gemm_interface import gemm_tuned as q_gemm_tuned
            except Exception as e:  # noqa: BLE001
                print(f"[r12] quack import {{type(e).__name__}}: {{str(e)[:160]}}", flush=True)
                return []
            plans = {{}}
            adopted = []
            for (layer, m), spec in sorted(R12_QK.items()):
                tm, tn, cm, cn, pp, swap, sk, mode = spec
                n = _n_for(layer, m, state[layer].shape[0])
                b = state[layer][:n].t().contiguous()
                x, w, refb, rb, eb = _r12_ref(layer, m, n, state)
                cfg = QGemmConfig(tile_m=tm, tile_n=tn, cluster_m=cm, cluster_n=cn, cluster_k=1,
                                  pingpong=bool(pp), swap_ab=bool(swap), split_k=sk,
                                  is_dynamic_persistent=False, max_swizzle_size=8, device_capacity=9)
                y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)

                def run(cfg=cfg, sk=sk, mode=mode, b=b, x=x, y=y):
                    q_gemm_tuned.fn(x, b, y, config=cfg, split_k=sk, split_k_mode=mode, dynamic_scheduler=False)
                    return y

                try:
                    out = run()
                    torch.cuda.synchronize()
                    ok, why = _r12_ok(out, refb, rb, eb, False)
                    if ok:
                        ok, why = _r12_poison_ok(run, refb, rb, eb, False)
                except Exception as e:  # noqa: BLE001
                    ok, why = False, f"{{type(e).__name__}}: {{str(e)[:120]}}"
                    try:
                        torch.cuda.synchronize()
                    except Exception:  # noqa: BLE001
                        print(f"[r12] quack {{layer[:3]}}{{m}} poisoned the device ({{why}})", flush=True)
                        return adopted
                if not ok:
                    print(f"[r12] {{layer[:3]}}{{m}} quack kept {{_fmt(state['table'][(layer, m)])}} ({{why}})", flush=True)
                    continue
                plans[(layer, m)] = (cfg, b, sk, mode, n, b.shape[0])
                adopted.append(f"{{layer[:3]}}{{m}}:qk")
            if plans:
                _R12_QFN["fn"] = q_gemm_tuned.fn
                state["r12qk"] = plans
            return adopted


        _post_prepare_r12_base = _post_prepare


        def _post_prepare(state, weights, t_start):
            _post_prepare_r12_base(state, weights, t_start)
            try:
                libs = _r12_apply_lib(state, weights)
                qks = _r12_apply_qk(state, weights)
                print("[r12] " + (" ".join(libs + qks) if libs or qks else "no override"), flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[r12] post FAILED {{type(e).__name__}}: {{str(e)[:200]}}", flush=True)
                torch.cuda.synchronize()


        _kernel_fn_r12_base = kernel_fn


        def kernel_fn(data, state):
            plan = state.get("r12qk")
            if plan:
                x, cfgd = data["x"], data["config"]
                hit = plan.get((cfgd["layer"], x.shape[0]))
                if hit is not None and cfgd["n"] == hit[4] and x.shape[1] == hit[5]:
                    cfg, b, sk, mode, _n, _k = hit
                    y = torch.empty((x.shape[0], cfgd["n"]), dtype=torch.bfloat16, device=x.device)
                    _R12_QFN["fn"](x, b, y, config=cfg, split_k=sk, split_k_mode=mode, dynamic_scheduler=False)
                    return y
            return _kernel_fn_r12_base(data, state)
        """).lstrip("\n")


def build(wins, out_path):
    base = open(BASE).read()
    assert hashlib.md5(base.encode()).hexdigest() == BASE_MD5, "cand_r11_b.py changed"
    assert base.startswith("# okc: problem=muse_bf16_proj")
    body = base if base.endswith("\n") else base + "\n"
    body += "\n" + _tail(wins)
    ast.parse(body)
    for bad in ("import reference", "import subprocess", "import socket", "urllib"):
        # the base file is already a scored submission; only the appended tail is new
        tail = body.split("# ======== appended: r12 frozen", 1)[1]
        assert bad not in tail, bad
    open(out_path, "w").write(body)
    print(out_path, hashlib.md5(body.encode()).hexdigest()[:8], len(body.splitlines()), "lines",
          "wins", len(wins))


def self_test():
    sample = """
LABTABLE o 256 screen_best=5.20 LTt:66/24/k4r1/s0c0/st35/i0/cl5
LABWIN o 256 5.20 lt 1 66 24 4 1 0 0 35 0 5 1048576
LABWIN o 256 3.50 cublas
LABWIN qkv_gate 128 4.10 qk 128 128 1 2 1 1 8 0
LABWIN pooler 256 3.20 cublas_t
LABWIN unpooler 128 2.90 lt 0 66 20 1 0 0 0 35 0 0 1024
LABDONE
"""
    wins = parse_wins(sample)
    assert set(wins) == {("o", 256), ("qkv_gate", 128), ("pooler", 256)}, wins
    assert wins[("o", 256)][1] == "lt" and wins[("o", 256)][0] == 5.20
    assert wins[("qkv_gate", 128)][1] == "qk"
    assert wins[("pooler", 256)][1] == "cublas_t"
    import tempfile
    fd, path = tempfile.mkstemp(suffix=".py")
    os.close(fd)
    try:
        build(wins, path)
        text = open(path).read()
        assert "R12_LT = {('o', 256): (1, (66, 24, 4, 1, 0, 0, 35, 0, 5))}" in text
        assert "('qkv_gate', 128): (128, 128, 1, 2, 1, 1, 8, 0)" in text
        assert "('pooler', 256): 'cublas_t'" in text
        assert "unpooler" not in text.split("# ======== appended: r12 frozen", 1)[1].split("R12_LT")[0]
        ast.parse(text)
    finally:
        os.remove(path)
    tz = parse_tz("LABWIN router 32 4.00 tz 32 64 128 4 5 1\nLABWIN router 128 2.90 tz 128 64 64 4 4 0\n")
    assert tz == {32: (4.0, (32, 64, 128, 4, 5, 1))}, tz
    print("self-test ok", wins)


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        self_test()
        return
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    text = open(sys.argv[1]).read()
    tz = parse_tz(text)
    wins = parse_wins(text)
    if tz:
        print("tz LABWIN present; cand_r12_a.py not written (router store installer is not in this generator yet)")
        for mm, (pct, spec) in sorted(tz.items()):
            print(f"  router m={mm} {pct:.2f}% tz {spec}")
        if wins:
            print("other wins were also present and were not written:")
            for key, (pct, kind, payload) in sorted(wins.items()):
                print(f"  {key[0]} m={key[1]} {pct:.2f}% {kind} {payload}")
        return
    if not wins:
        print("no LABWIN >= 3%; cand_r12_a.py not written")
        return
    for key, (pct, kind, payload) in sorted(wins.items()):
        print(f"freeze {key[0]} m={key[1]} {pct:.2f}% {kind} {payload}")
    build(wins, OUT)


if __name__ == "__main__":
    main()
