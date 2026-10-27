"""r20 fc: the prepare sweep. Two prepares on a local twin:
  P1 normal: both WS buckets enabled, each with its "[wsk] bucket N: sweep bs a-b (n sizes) launched" line, and
     kernel_fn correct at a few sizes of each bucket.
  P2 a cooperative refusal injected ONLY at bs 150 (inside bucket 128's dispatch range, not one of its lo / mid / hi
     self-test sizes 91 / 128 / 180): the sweep must catch it, so bucket 128 is NOT enabled (kernel_fn at bs 150 and 100
     runs the r19 path, correct), and bucket 256 stays enabled.
usage: dev/gpurun .venv-judge/bin/python r20/rev/t_fc.py <twin.py>"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
import harness_local as hl  # noqa: E402
import reference  # noqa: E402

W = hl.local_weights()
bad = 0
for case in ("P1", "P2"):
    mod = hl.load_module(sys.argv[1])
    if case == "P2":
        _g = mod._wsk_grid
        mod._wsk_grid = lambda state, vi, bs, _g=_g: _g(state, vi, bs) + (mod._num_sms() if bs == 150 else 0)
    st = mod.prepare({k: v.clone() for k, v in W.items()})
    ws = sorted(st.get("ws", {}))
    want = [128, 256] if case == "P1" else [256]
    good = ws == want and int(st["rdy"].abs().sum()) == 0
    for bs in (100, 150, 181, 200, 362):
        d = reference.generate_input(bs, "ep8", 4400 + bs)
        out = mod.kernel_fn(d, st)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(d, out, W)
        good = good and ok and int(st["rdy"].abs().sum()) == 0
        print(f"{case} bs{bs} ok={ok} ({msg})", flush=True)
    bad += not good
    print(f"{case} ws buckets {ws} expected {want} {'OK' if good else 'BAD'}", flush=True)
print("T_FC ALL OK" if bad == 0 else f"T_FC FAILURES {bad}")
