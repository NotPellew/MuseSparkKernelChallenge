import sys
import torch
sys.path.insert(0, 'problems/moe_w4a16')
import harness_local as H
import reference

route = sys.argv[1]
bs = int(sys.argv[2]) if len(sys.argv) > 2 else 64
m = H.load_module('problems/moe_w4a16/r21k/cand_r21k_zall_lab.py')
m.ZAL_SIZES = ()
m.ZAL_SKEW = ()
weights = H.local_weights()
st = m.prepare(weights)
d = reference.generate_input(bs, 'ep8', 12345)
if route == 'Z':
    fn = lambda: m._zc_run(d['hidden_states'], d['topk_ids'], d['topk_weights'], st, 32, 0, 32)
elif route == 'F':
    fn = lambda: m._zf_run(d['hidden_states'], d['topk_ids'], d['topk_weights'], st, 32, 0, 32)
elif route in ('C2', 'C4'):
    fn = lambda: m._zcc_run(d['hidden_states'], d['topk_ids'], d['topk_weights'], st, 32, int(route[1]), 0, 32)
else:
    fn = lambda: m._run_chunk_zc_r20(d['hidden_states'], d['topk_ids'], d['topk_weights'], st, 0, 32)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    out = fn()
ref = out.clone()
for i in range(300):
    g.replay()
    if i % 20 == 19:
        torch.cuda.synchronize()
        print(route, bs, i + 1, torch.equal(out, ref), int(st['zc_cnt'].abs().sum()), int(st['rdy'].abs().sum()), flush=True)
print('done', route, reference.check_implementation(d, out, weights), flush=True)
