"""Local smoke run of an r20 lab file's prepare (lab code paths on the emulation path; timings meaningless).
usage: dev/gpurun .venv-judge/bin/python r20/t_lab.py <lab.py>"""
import os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import harness_local as hl
import reference
mod = hl.load_module(sys.argv[1])
mod.MKW_LOCAL_S = 4
mod.WSK_LOCAL_S = int(os.environ.get("WSK_LOCAL_S", "2"))
mod.LAB_ROUNDS = 1
mod.LAB_DEADLINE_S = 1e9
W = hl.local_weights()
t0 = time.time()
st = mod.prepare(W)
print(f"prepare {time.time() - t0:.1f}s ws={st.get('ws')} kw={sorted(st.get('kw', {}))}", flush=True)
for bs in (1, 8, 16, 33, 128, 257):
    d = reference.generate_input(bs, "ep8", 77 + bs)
    out = mod.kernel_fn(d, st); torch.cuda.synchronize()
    print(bs, reference.check_implementation(d, out, W))
