"""Late-failure prepare simulation (review): the mkw build fails after `delay` s (as a late nvcc error would), or the
repack / self-test raises; prepare must finish on the board path with kw empty, rdy 0, and kernel_fn correct.
usage: python latefail.py <twin.py> build|repack|selftest [delay_s]"""
import sys, time
import torch
sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16")
import harness_local as H
import reference
m = H.load_module(sys.argv[1])
what = sys.argv[2]
delay = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
if what == "build":
    def _bad_build():
        time.sleep(delay)
        raise RuntimeError("simulated late nvcc failure")
    m._mkw_build = _bad_build
elif what == "repack":
    def _bad_repack(*a, **k):
        raise RuntimeError("simulated repack failure")
    m._mkw_repack = _bad_repack
elif what == "selftest":
    _orig = m._kw_fused
    def _bad(*a, **k):
        raise RuntimeError("simulated self-test launch failure")
    m._kw_fused = _bad
W = H.local_weights()
t0 = time.time()
st = m.prepare(W)
dt = time.time() - t0
if what == "selftest":
    m._kw_fused = _orig
print(f"{what}: prepare {dt:.1f}s mode={st['mode']} kw={sorted(st.get('kw', {}))} rdy={int(st['rdy'].abs().sum())}")
for bs in (1, 33, 257, 1100):
    d = reference.generate_input(bs, "ep8", 31 + bs)
    print(bs, reference.check_implementation(d, m.kernel_fn(d, st), W))
