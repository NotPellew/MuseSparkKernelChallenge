import sys
import torch

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
PROB = ROOT + "/problems/moe_w4a16"
sys.path.insert(0, PROB)
import harness_local as H
import reference

m = H.load_module(PROB + "/r19/rev/fc_twin.py")
m.VERBOSE = False
weights = H.local_weights()
state = m.prepare(weights)
assert 256 in state["kw"]
bs = 256
d = reference.generate_input(bs, "ep8", seed=81273, dist="normal")
ids = torch.full((bs, 8), 100, dtype=torch.int32, device="cuda")
for e, tokens in ((0, range(0, 32)), (1, range(0, 33)), (2, range(33, 64)),
                  (3, range(32, 64)), (4, range(31, 64))):
    for t in tokens:
        row = ids[t]
        slot = int((row != 100).sum())
        assert slot < 8
        row[slot] = e
# A duplicate of expert 2 gives it 32 pairs but only 31 distinct tokens, so it stays cold.
t = 33
slot = int((ids[t] != 100).sum())
ids[t, slot] = 2
# Fill remaining slots with non-local IDs without introducing duplicates that matter.
for t in range(bs):
    for s in range(8):
        if ids[t, s] == 100:
            ids[t, s] = 32 + ((t * 8 + s) % 224)
d["topk_ids"] = ids.contiguous()
gen = torch.Generator(device="cuda").manual_seed(9182)
w = torch.rand((bs, 8), generator=gen, device="cuda") + 0.01
d["topk_weights"] = (w / w.sum(dim=1, keepdim=True)).float().contiguous()
ids_cold = torch.empty_like(ids)
m._MKW["ext"].mkw_split(ids, 0, 32, 32, ids_cold)
expected = ids.clone()
expected[(expected == 1) | (expected == 4)] = -1
assert torch.equal(ids_cold, expected)
assert int((ids_cold == 2).sum()) == 32
assert int((ids_cold == 2).any(dim=1).sum()) == 31
static = {k: v.clone() if torch.is_tensor(v) else v for k, v in d.items()}
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    m.kernel_fn(static, state)
torch.cuda.current_stream().wait_stream(s)
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    out = m.kernel_fn(static, state)
g.replay()
torch.cuda.synchronize()
ok, msg = reference.check_implementation(d, out, weights)
assert ok, msg
assert int(state["rdy"].abs().sum()) == 0
print("threshold mask exact: hot={1,4}; cold includes 32-distinct expert and 32-pairs/31-distinct duplicate expert", flush=True)
print("FC bucket-256 graph replay: PASS, rdy=0", msg, flush=True)
