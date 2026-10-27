"""Local smoke run of a lab file's prepare (sm_120: MKW_LOCAL_S stages, few sizes / rounds).
usage: dev/gpurun .venv-judge/bin/python r19/t_lab.py <lab.py> [sizes]"""
import sys, time
sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16")
import harness_local as hl
import reference
mod = hl.load_module(sys.argv[1])
mod.MKW_LOCAL_S = 4
mod.LAB_SIZES = tuple(int(v) for v in sys.argv[2].split(",")) if len(sys.argv) > 2 else (256, 64)
mod.LAB_ROUNDS = 1
W = hl.local_weights()
t0 = time.time()
st = mod.prepare(W)
print(f"prepare {time.time() - t0:.1f}s kw={st.get('kw')}")
for bs in (4, 33, 257, 128, 1):
    d = reference.generate_input(bs, "ep8", 77 + bs, dist="skewed" if bs == 128 else "normal")
    print(bs, reference.check_implementation(d, mod.kernel_fn(d, st), W))
