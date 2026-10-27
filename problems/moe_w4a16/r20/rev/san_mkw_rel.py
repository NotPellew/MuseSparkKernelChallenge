"""compute-sanitizer driver for the mkw kernels (review): board state from prepare() is built BEFORE the sanitizer
filter matters (kernel-name regex=mkw), mkw built + repacked without self-tests, then one eager _kw_fused per item.
usage: python san_mkw.py <file.py> bs:dist:K1key:K2key;...   (keys as tuples, 'b' = the bucket's board kernel)"""
import os, sys
import torch
PROB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROB)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'r18', 'rev'))
import harness_local as H
import reference
from routings import make_input
m = H.load_module(sys.argv[1])
m.VERBOSE = False
if hasattr(m, "LAB_SIZES"):
    m.LAB_SIZES = ()   # lab files: no in-prepare A/B here
m.MKW_ALWAYS_BUILD = True
m.KW_TABLE = {}
W = H.local_weights()
st = m.prepare(W)
m._mkw_prepare(st, W, table={})
for item in sys.argv[2].split(";"):
    bs, dist, k1, k2 = item.split(":")
    bs = int(bs)
    b = m._bucket(bs)
    tb = m.DEFAULTS[b]
    if k1.startswith("HD"):   # hybrid with the cold pair's DFL dataflow
        kw = ("H", int(k1[2:]), ("b", tb[0], tb[1]), ("b", tb[2], tb[3]), eval(k2), eval(k2), tb[4])
    elif k1.startswith("H"):   # hybrid: board cold side (the bucket's kernels) + mkw hot side k2
        kw = ("H", int(k1[1:]), ("b", tb[0], tb[1]), ("b", tb[2], tb[3]), eval(k2), eval(k2))
    else:
        s1 = ("b", tb[0], tb[1]) if k1 == "b" else ("w", eval(k1))
        s2 = ("b", tb[2], tb[3]) if k2 == "b" else ("w", eval(k2))
        kw = (s1, s2)
    d = make_input(bs, dist, 99 + bs)
    out = m._kw_fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], st, kw, 0, 32)
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(d, out, W)
    print(f"bs{bs} {dist} {kw}: {ok} {msg} rdy={int(st['rdy'].abs().sum())}", flush=True)
