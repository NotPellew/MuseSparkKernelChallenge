"""compute-sanitizer driver for the wsk kernels (K1 gated W13 + SwiGLU, K2 W2): the module is configured exactly like
r20/t_wsk.py (MKW_LOCAL_S 4, WSK_LOCAL_S 3, WS_TABLE empty, WS_ALWAYS_BUILD so prepare() builds + repacks wsk without
its self-tests), then one eager _ws_fused per item. _ws_fused is called directly, NOT kernel_fn: the positive-control
builds (WSK_CTRL 1 / 2) would fail the self-test and fall back to r19's path.
usage: python r20/san_wsk.py <module.py> "<items>"
  items = ';'-separated  bs:dist:df:k1key[:k2key]   keys as 8-tuples, e.g. (4,4,1,3,16,1,0,1)  (k1 ends in 1, k2 in 0)
env: WSK_CTRL = 0 / 1 / 2 (WSK_DEFINES "#define WSK_CTRL n"), WSK_SPIN (e.g. 31 under sanitizers), WSV = python list literal overriding WSK_VARIANTS
Every item prints one line: ok / msg / rdy (the DF counters must be 0 after every call); the last line is a summary."""
import os, sys, ast
import torch
PROB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROB)
import harness_local as H
import reference

DEFAULT_WSV = [(4, 4, 1, 3, 16, 1, 0, 1), (2, 2, 2, 3, 16, 1, 0, 1), (2, 1, 2, 3, 32, 1, 0, 1),
               (4, 4, 1, 3, 16, 1, 0, 0), (2, 1, 2, 3, 32, 1, 0, 0)]


def parse_key(s):
    k = ast.literal_eval(s.strip())
    assert isinstance(k, tuple) and len(k) == 8, f"bad key {s!r}"
    return k


def parse_items(spec):
    items = []
    for it in spec.split(";"):
        it = it.strip()
        if not it:
            continue
        p = it.split(":")
        assert len(p) in (4, 5), f"bad item {it!r} (bs:dist:df:k1key[:k2key])"
        bs, dist, df = int(p[0]), p[1], int(p[2])
        assert dist in ("normal", "skewed") and df in (0, 1), f"bad item {it!r}"
        k1 = parse_key(p[3])
        k2 = parse_key(p[4]) if len(p) == 5 else None
        assert k1[7] == 1 and (k2 is None or k2[7] == 0), f"bad item {it!r}: k1 must end in 1, k2 in 0"
        items.append((bs, dist, df, k1, k2))
    return items


def main():
    path, items = sys.argv[1], parse_items(sys.argv[2])
    ctrl = int(os.environ.get("WSK_CTRL", "0"))
    assert ctrl in (0, 1, 2)
    wsv = ast.literal_eval(os.environ["WSV"]) if os.environ.get("WSV") else list(DEFAULT_WSV)
    wsv = [tuple(v) for v in wsv]
    for _, _, _, k1, k2 in items:
        for k in (k1, k2):
            assert k is None or k in wsv, f"key {k} not in WSK_VARIANTS {wsv}"
    mod = H.load_module(path)
    mod.VERBOSE = False
    mod.MKW_LOCAL_S = 4
    mod.WSK_LOCAL_S = 3
    mod.WSK_VARIANTS = wsv
    mod.WS_TABLE = {}
    mod.WS_ALWAYS_BUILD = True
    spin = int(os.environ.get("WSK_SPIN", "0"))   # sanitizer runs: e.g. 31 (racecheck is ~100x slower than the trap bound)
    mod.WSK_DEFINES = (f"#define WSK_SPIN {spin}\n" if spin else "") + (f"#define WSK_CTRL {ctrl}\n" if ctrl else "")
    W = H.local_weights()
    st = mod.prepare(W)
    assert st.get("mode") == "fused" and "ext" in mod._WSK, "wsk was not built (prepare fell back)"
    print(f"WSK_CTRL={ctrl} variants={wsv} items={len(items)}", flush=True)
    nbad = 0
    nrdy = 0
    for bs, dist, df, k1, k2 in items:
        d = reference.generate_input(bs, "ep8", 99 + bs, dist=dist)
        ent = (k1, df) if k2 is None else (k1, df, k2)
        ids = d["topk_ids"].to(torch.int32).contiguous()
        tw = d["topk_weights"].float().contiguous()
        out = mod._ws_fused(d["hidden_states"], ids, tw, st, ent, 0, 32)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(d, out, W)
        rdy = int(st["rdy"].abs().sum())
        if rdy:
            st["rdy"].zero_()
            nrdy += 1
        nbad += (not ok)
        print(f"bs{bs} {dist} df{df} k1={k1} k2={k2}: ok={ok} msg={str(msg)[:120]} rdy={rdy}", flush=True)
    print(f"SAN_WSK_SUMMARY ctrl={ctrl} items={len(items)} wrong={nbad} rdy_nonzero={nrdy}", flush=True)


main()
