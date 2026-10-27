"""Force one MoE choice for every T bucket and run dev_harness's TESTS + NEARBY through reference.check_implementation
(eager), plus a fresh-input graph replay check on each case (REPLAY=1).
usage: dev/gpurun .venv-judge/bin/python problems/prefill_layer/tests/test_forced.py <cand.py> "<moe choice>" [idx,idx]"""
import ast, importlib.util, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch
import reference
import dev_harness as H
spec = importlib.util.spec_from_file_location("cand", os.path.join(HERE, sys.argv[1]))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
M.TUNE = False
M.ATTN_CASES = ()
choice = ast.literal_eval(sys.argv[2])
cases = H.TESTS + H.NEARBY
if len(sys.argv) > 3:
    cases = [cases[int(i)] for i in sys.argv[3].split(",")]
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = M.prepare({k: v.clone() for k, v in weights.items()})
for tb in M.T_BUCKETS:
    state["tuned"][("moe", tb)] = choice
if choice[0] in ("deq", "gmm") and "scratch13" not in state:
    state["scratch13"] = torch.empty((32, 8192, 4096), dtype=torch.bfloat16, device="cuda")
    state["scratch2"] = torch.empty((32, 4096, 4096), dtype=torch.bfloat16, device="cuda")
    state["scratch13"].fill_(float("nan")); state["scratch2"].fill_(float("nan"))  # untouched experts must never be read
ok_all = True
for i, case in enumerate(cases):
    data = H.make_case(case, weights, seed=1000 + i)
    out = M.kernel_fn(data, state); torch.cuda.synchronize()
    ok, msg = reference.check_implementation(data, reference.collect(data, out), weights)
    ok_all &= ok
    print(("PASS" if ok else "FAIL"), case, msg[:110], flush=True)
    if os.environ.get("REPLAY", "1") == "1":
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            M.kernel_fn(data, state)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = M.kernel_fn(data, state)
        fresh = H.make_case(case, weights, seed=5000 + i)
        for k, v in fresh.items():
            if isinstance(v, torch.Tensor):
                data[k].copy_(v)
        g.replay(); torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, reference.collect(data, gout), weights)
        ok_all &= ok
        print("   replay", ("PASS" if ok else "FAIL"), f"ls={int(fresh['local_start'])}", msg[:90], flush=True)
        del g, gout, fresh
    del data, out
    torch.cuda.empty_cache()
print("ALL OK" if ok_all else "SOME FAILED")
