"""Late-failure prepare simulation for the wsk engine (like r19/rev/latefail.py for mkw): the wsk build fails after
`delay` s (as a late nvcc error would), or the wsk repack / the per-bucket self-test raises. In every mode prepare must
finish on the board path with st["ws"] empty and the DF counters st["rdy"] at 0, and kernel_fn must still be correct
(reference.check_implementation) at bs 1, 8, 16, 33, 128, 257. The injected function must also have been reached
(otherwise the run proves nothing, e.g. wsk was never attempted).
usage: python r20/rev/latefail_wsk.py <twin.py> build|repack|selftest [delay_s]
exit code 0 = all checks PASS, 1 = a check failed. Last line: LATEFAIL_WSK <mode>: ALL OK | FAILURES n"""
import os, sys, time
import torch
PROB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROB)
import harness_local as H
import reference

path, what = sys.argv[1], sys.argv[2]
delay = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
assert what in ("build", "repack", "selftest"), what
m = H.load_module(path)
m.MKW_LOCAL_S = 4      # the twin already sets these; explicit so a plain frozen file cannot slip through unshrunk
m.WSK_LOCAL_S = 3
hits = {"n": 0}
_orig = None
if what == "build":
    def _bad_build(*a, **k):
        hits["n"] += 1
        time.sleep(delay)
        raise RuntimeError("simulated late nvcc failure")
    m._wsk_build = _bad_build
elif what == "repack":
    def _bad_repack(*a, **k):
        hits["n"] += 1
        raise RuntimeError("simulated wsk repack failure")
    m._wsk_repack = _bad_repack
else:
    _orig = m._ws_fused

    def _bad(*a, **k):
        hits["n"] += 1
        raise RuntimeError("simulated wsk self-test launch failure")
    m._ws_fused = _bad

bad = 0


def check(name, ok, extra=""):
    global bad
    bad += (not ok)
    print(f"  {'PASS' if ok else 'FAIL'} {name} {extra}", flush=True)


W = H.local_weights()
t0 = time.time()
try:
    st = m.prepare(W)
    dt = time.time() - t0
    check("prepare finished", True, f"in {dt:.1f}s mode={st.get('mode')}")
except Exception as e:  # noqa: BLE001
    st = None
    check("prepare finished", False, f"raised {type(e).__name__}: {str(e)[:200]}")
if _orig is not None:
    m._ws_fused = _orig
if st is not None:
    check("injected failure was reached", hits["n"] > 0, f"(hits={hits['n']})")
    check("st['ws'] empty", not st.get("ws"), f"ws={st.get('ws')}")
    rdy = int(st["rdy"].abs().sum())
    check("rdy == 0 after prepare", rdy == 0, f"rdy={rdy}")
    for bs in (1, 8, 16, 33, 128, 257):
        d = reference.generate_input(bs, "ep8", 31 + bs)
        try:
            out = m.kernel_fn(d, st)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(d, out, W)
        except Exception as e:  # noqa: BLE001
            ok, msg = False, f"raised {type(e).__name__}: {str(e)[:200]}"
        check(f"kernel_fn bs{bs} correct", bool(ok), str(msg)[:100])
    rdy = int(st["rdy"].abs().sum())
    check("rdy == 0 after the kernel_fn calls", rdy == 0, f"rdy={rdy}")
print(f"LATEFAIL_WSK {what}{' ' + str(int(delay)) + 's' if what == 'build' else ''}: " + ("ALL OK" if bad == 0 else f"FAILURES {bad}"), flush=True)
sys.exit(1 if bad else 0)
