"""Judge-like replay check: capture kernel_fn on case A's tensors, copy fresh case B values into them,
replay, and check against the reference for B (several repetitions). Forces a MoE plan.

usage: test_replay.py <cand.py> <moe-choice-repr> [T-case index]"""
import ast, importlib.util, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch
import reference
spec = importlib.util.spec_from_file_location("cand", os.path.join(HERE, sys.argv[1]))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
M.TUNE = False
choice = ast.literal_eval(sys.argv[2])
CASES = [dict(batch=1, ctx=0, layer="full", q_len=4096, page=1, dist="soft"),
         dict(batch=1, ctx=2048, layer="sliding", q_len=2048, page=1, dist="soft"),
         dict(batch=2, ctx=1000, layer="full", q_len=753, page=1, dist="soft", spread="agentic"),
         dict(batch=1, ctx=0, layer="full", q_len=16384, page=1, dist="soft")]
case = CASES[int(sys.argv[3]) if len(sys.argv) > 3 else 0]
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = M.prepare({k: v.clone() for k, v in weights.items()})
T = case["batch"] * case["q_len"]
state["tuned"][("moe", M._t_bucket(T))] = choice
if choice[0] in ("deq", "gmm") and "scratch13" not in state:
    state["scratch13"] = torch.empty((32, 8192, 4096), dtype=torch.bfloat16, device="cuda")
    state["scratch2"] = torch.empty((32, 4096, 4096), dtype=torch.bfloat16, device="cuda")

def make(seed):
    c = {**case, "seed": seed}
    c["local_start"] = reference.case_fields(c, weights)["local_start"]
    return reference.generate_input(**c)

static = make(100)
out = M.kernel_fn(static, state)
torch.cuda.synchronize()
ok, msg = reference.check_implementation(static, reference.collect(static, out), weights)
print("eager", "PASS" if ok else "FAIL", msg[:120], flush=True)
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    M.kernel_fn(static, state)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    gout = M.kernel_fn(static, state)
torch.cuda.synchronize()
for rep in range(int(os.environ.get("REPS", "4"))):
    fresh = make(200 + rep)
    for k, v in fresh.items():
        if isinstance(v, torch.Tensor):
            static[k].copy_(v)
    g.replay()
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(static, reference.collect(static, gout), weights)
    print(f"replay {rep} local_start={int(fresh['local_start'])}", "PASS" if ok else "FAIL", msg[:140], flush=True)
