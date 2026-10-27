"""dg / gmm MoE paths with stand-ins for DeepGEMM and torch._grouped_mm (graph-capturable torch), forced for every
bucket, on a few cases (eager + fresh-input replay through reference.check_implementation)."""
import os, sys, types, importlib.util
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
fake = types.ModuleType("deep_gemm")
fake.get_mk_alignment_for_contiguous_layout = lambda: 128
def mg(a, b, d, layout, compiled_dims="nk"):
    out = torch.zeros(d.shape, dtype=torch.float32, device=d.device)
    for g in range(b.shape[0]):
        out += torch.where((layout == g)[:, None], (a @ b[g].T).float(), 0.0)
    d.copy_(out.to(d.dtype))
fake.m_grouped_bf16_gemm_nt_contiguous = mg
sys.modules["deep_gemm"] = fake
from mock_h200_lib import fake_grouped_mm
torch._grouped_mm = fake_grouped_mm
import reference, dev_harness as H
spec = importlib.util.spec_from_file_location("cand", os.path.join(HERE, sys.argv[1]))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
assert M._HAVE.get("dg"), M._HAVE
M.TUNE = False; M.ATTN_CASES = ()
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = M.prepare({k: v.clone() for k, v in weights.items()})
state["scratch13"] = torch.full((32, 8192, 4096), float("nan"), dtype=torch.bfloat16, device="cuda")
state["scratch2"] = torch.full((32, 4096, 4096), float("nan"), dtype=torch.bfloat16, device="cuda")
ok_all = True
for choice in (("dg", 128), ("gmm", 128)):
    for tb in M.T_BUCKETS:
        state["tuned"][("moe", tb)] = choice
    print(choice, "replay check", [f"{e:.1e}/{c}" for _, e, c, _ in M._moe_replay_check(state, choice, 512, "cuda", torch.Generator(device="cuda").manual_seed(3))])
    for i, case in enumerate([H.TESTS[0], H.TESTS[3], H.NEARBY[1]]):
        data = H.make_case(case, weights, seed=1000 + i)
        out = M.kernel_fn(data, state); torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, reference.collect(data, out), weights)
        ok_all &= ok
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            M.kernel_fn(data, state)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = M.kernel_fn(data, state)
        fresh = H.make_case(case, weights, seed=7000 + i)
        for k, v in fresh.items():
            if isinstance(v, torch.Tensor):
                data[k].copy_(v)
        g.replay(); torch.cuda.synchronize()
        ok2, msg2 = reference.check_implementation(data, reference.collect(data, gout), weights)
        ok_all &= ok2
        print(choice[0], "PASS" if ok else "FAIL", "replay", "PASS" if ok2 else "FAIL", case, msg[:60], flush=True)
        del g, gout, data, fresh
print("ALL OK" if ok_all else "SOME FAILED")
