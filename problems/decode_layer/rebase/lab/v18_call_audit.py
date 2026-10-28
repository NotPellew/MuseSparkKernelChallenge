"""Which v18 paths does np2 call at 65 <= m <= 256, and do they keep anything across calls? For every (layer, m):
two calls with different x, check the outputs do not alias each other or any prepare-time state tensor, the second
call's output is not changed by a third call, and record the code path (route name). Lab, dev box.
usage: python3 problems/decode_layer/rebase/lab/v18_call_audit.py"""
import os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(REPO, "problems", "decode_layer"))
import local_check as lc  # noqa: E402
import reference  # noqa: E402
np2 = lc.load_module(os.path.join(REPO, "problems/decode_layer/rebase/cand_vj_np2.py"))
ns = np2._np2_v18_load()
W = reference.generate_weights(reference.WEIGHTS_SEED)
st = ns["prepare"]({k: W[k].detach().clone().contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")})
torch.cuda.synchronize()
ptrs = set()
def walk(o, d=0):
    if d > 8: return
    if torch.is_tensor(o) and o.is_cuda and o.numel():
        ptrs.add((o.untyped_storage().data_ptr(), o.untyped_storage().nbytes()))
    elif isinstance(o, dict):
        for v in o.values(): walk(v, d + 1)
    elif isinstance(o, (list, tuple)):
        for v in o: walk(v, d + 1)
walk(st)
def inside(t):
    p = t.untyped_storage().data_ptr()
    return any(a <= p < a + n for a, n in ptrs)
print(f"state tensors {len(ptrs)}", flush=True)
g = torch.Generator(device="cuda").manual_seed(3)
bad = 0
for layer in ("qkv_gate", "o", "unpooler"):
    w = W[layer]
    for m in range(65, 257):
        xs = [(torch.randn(m, w.shape[1], generator=g, device="cuda") * 0.5).to(torch.bfloat16) for _ in range(3)]
        cfg = {"layer": layer, "m": m, "n": w.shape[0], "k": w.shape[1]}
        o1 = ns["kernel_fn"]({"x": xs[0], "config": cfg}, st)
        o2 = ns["kernel_fn"]({"x": xs[1], "config": cfg}, st)
        c2 = o2.clone()
        o3 = ns["kernel_fn"]({"x": xs[2], "config": cfg}, st)
        torch.cuda.synchronize()
        alias = o1.untyped_storage().data_ptr() == o2.untyped_storage().data_ptr() or o2.untyped_storage().data_ptr() == o3.untyped_storage().data_ptr()
        instate = inside(o1) or inside(o2) or inside(o3)
        changed = not torch.equal(o2, c2)
        ref = xs[1].double() @ w.double().T
        rel = float((c2.double() - ref).norm() / ref.norm())
        if alias or instate or changed or rel > 1e-2:
            bad += 1
            print(f"BAD {layer} m={m}: alias {alias} in-state {instate} overwritten {changed} rel {rel:.2e}", flush=True)
    print(f"{layer}: m 65..256 checked", flush=True)
print("V18 CALL AUDIT", "ALL OK" if bad == 0 else f"{bad} BAD", flush=True)
