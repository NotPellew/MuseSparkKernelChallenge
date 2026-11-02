#!/usr/bin/env python3
"""Negative control for local_sow_test.pdl_replay_test: SOW with its griddepcontrol.wait lines removed must FAIL
(stale inputs under early launch). Local sm_120 only; a test of the test, never a candidate."""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import local_sow_test as T
import sow_src
src = sow_src.SOW_SRC
n = src.count('asm volatile("griddepcontrol.wait;\\n" ::: "memory");')
assert n == 2, n
T.SOW_SRC = src if os.environ.get('KEEPWAIT') == '1' else src.replace('asm volatile("griddepcontrol.wait;\\n" ::: "memory");', '/* wait removed (negative control) */')
print('waits kept' if os.environ.get('KEEPWAIT') == '1' else 'waits removed', flush=True)
if os.environ.get("NOCOOP") == "1":  # also drop the cooperative attribute (non-production launch, test of the test)
    a = "  attrs[na].id = cudaLaunchAttributeCooperative;\n  attrs[na++].val.cooperative = 1;\n"
    assert T.SOW_SRC.count(a) == 1
    T.SOW_SRC = T.SOW_SRC.replace(a, "")
    print("NOCOOP build", flush=True)
base = T.load_base()
weights = T.make_weights("sc6", 11)
w, sfx = T.prepare_bank(base, weights)
ext = T.build_ext(list(sfx), 2)
grid = T.torch.cuda.get_device_properties(0).multi_processor_count
for M in (1, 8):
    datas = [T.make_data(M, k, s) for (MM, k, s) in T.cases() if MM == M]
    eager = []
    for d in datas:
        eager.append(T.run(ext, w, T.sow_scratch("cuda"), d, grid))
    T.torch.cuda.synchronize()
    reps, bad = T.pdl_replay_test(ext, w, T.sow_scratch("cuda"), grid, datas, eager)
    print(f"CONTROL M={M}: {bad}/{reps} PDL replays differ (waits removed: expect > 0; waits kept: expect 0)", flush=True)
