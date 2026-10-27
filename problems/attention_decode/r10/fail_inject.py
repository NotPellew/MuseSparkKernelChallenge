"""Forced build failures for an r10 candidate with admission (local, real GPU): make the combined build(s) fail, and
optionally shrink the prepare deadline so later builds are skipped; then the scored shapes + WV9 nearby shapes must
still pass (eager + graph replays) on the fallback routes.
usage: python r10/fail_inject.py <cand.py> <fail: m1|m2|both> <deadline_s>"""
import importlib.util
import sys

import torch
import torch.utils.cpp_extension as cpp

sys.path.insert(0, ".")
import reference  # noqa: E402  (local testing only)
from harness_ad import SCORED, parse  # noqa: E402

cand, fail, dl = sys.argv[1], sys.argv[2], float(sys.argv[3])
real = cpp.load_inline
bad_names = {"m1": ("ad_m1_",), "m2": ("ad_m2_",), "both": ("ad_m1_", "ad_m2_")}[fail]


def li(name, **kw):
    if name.startswith(bad_names):
        raise RuntimeError("injected build failure")
    return real(name=name, **kw)


cpp.load_inline = li
src = open(cand).read().replace("_PREP_DEADLINE_S = 270.0", f"_PREP_DEADLINE_S = {dl}")
spec = importlib.util.spec_from_loader("cand", loader=None)
m = importlib.util.module_from_spec(spec)
exec(compile(src, cand, "exec"), m.__dict__)
print({n: ("mod" if getattr(m, n)["mod"] is not None else getattr(m, n)["err"][:40] if getattr(m, n)["err"] else None)
       for n in ("_M1", "_M2", "_C1", "_SL", "_WV", "_WV8", "_WV9")}, flush=True)
bad = 0
for i, sh in enumerate(SCORED + ["batch 8, ctx 20000, heads tp8, layer full, page 1, spread mixed, q_len 8",
                                 "batch 24, ctx 3000, heads tp8, layer sliding, page 1, spread agentic, q_len 8"]):
    d = reference.generate_input(seed=70 + i, **parse(sh))
    c = m._fmt(m._choice(d["config"], d["page_table"].shape))
    out = m.kernel_fn(d)
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(d, reference.collect(d, out))
    g = torch.cuda.CUDAGraph()
    s_ = torch.cuda.Stream()
    s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        m.kernel_fn(d)
    torch.cuda.current_stream().wait_stream(s_)
    with torch.cuda.graph(g):
        o2 = m.kernel_fn(d)
    g.replay()
    torch.cuda.synchronize()
    ok2, _ = reference.check_implementation(d, reference.collect(d, o2))
    bad += not (ok and ok2)
    print("PASS" if ok and ok2 else "FAIL", c, "|", sh, flush=True)
print("ALL OK" if not bad else f"{bad} FAILED")
