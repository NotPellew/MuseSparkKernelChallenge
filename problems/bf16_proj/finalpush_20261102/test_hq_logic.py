"""Logic test of the appended block with fake kernels (no sm_90a execution): adoption by numerics + paired timing, dispatch by shape,
fallbacks. Run on any CUDA GPU under dev/gpurun."""
import sys, torch
src = open(sys.argv[1]).read()
blk = src[src.index("# NotPellew final-push hybrid block"):]
W = torch.randn(2304, 8192, device="cuda").to(torch.bfloat16)
calls = {"base": 0, "ctx": 0}
def prepare(weights): return {}
def kernel_fn(data, state):
    calls["base"] += 1
    x = data["x"]
    s = torch.zeros((), device=x.device)
    for _ in range(3): s = s + (x.float() @ W.float().T).sum() * 0   # slower than the hybrid fake
    return (x.float() @ W.float().T).to(torch.bfloat16)
def _ctx_bind(x): calls["ctx"] += 1
g = dict(prepare=prepare, kernel_fn=kernel_fn, _ctx_bind=_ctx_bind, __name__="t")
exec(blk, g)
good = lambda x: torch.nn.functional.linear(x, W)
bad = lambda x: torch.nn.functional.linear(x, W) * 1.02
def fake_ns(run32, run128):
    return {"tt_v10_m32x__q_build": lambda: None, "tt_v10_m32x__Q_CFG": (1,), "tt_v10_m32x__q_make_plan": lambda e, w, f: {"idx": 0},
            "tt_v10_m32x__q_verify_onehot": lambda *a: True, "tt_v10_m32x__q_verify_random": lambda *a: True,
            "tt_v10_m32x__q_run": lambda x, p: run32(x),
            "tt_v14_qkv_prepare_qkvbig": lambda w: {"routes": {128: 0}},
            "tt_v14_qkv_run_qkvbig": lambda x, l, n, st: run128(x)}
weights = {"qkv_gate": W}
for name, (r32, r128), expect in (("both good", (good, good), [32, 128]), ("32 bad", (bad, good), [128]), ("128 bad", (good, bad), [32])):
    state = {}
    g["_hq_adopt"].__globals__["_hq_prep32"].__globals__  # sanity
    g["_hq_ns"] = lambda r32=r32, r128=r128: fake_ns(r32, r128)
    g["_hq_kernel_base"] = kernel_fn
    state = {"hq": {}}
    g["_hq_adopt"](fake_ns(r32, r128), weights, state)
    print(name, "adopted", sorted(state["hq"]), g["_HQ_LOG"][-2:])
    assert sorted(state["hq"]) == expect, (name, sorted(state["hq"]))
# dispatch
state = {"hq": {32: good, 128: good}}
kf = g["kernel_fn"]
for m, layer, expect_base in ((32, "qkv_gate", False), (128, "qkv_gate", False), (16, "qkv_gate", True), (32, "o", True)):
    x = torch.randn(m, 8192, device="cuda").to(torch.bfloat16)
    b0 = calls["base"]
    out = kf({"x": x, "config": {"m": m, "n": 2304, "k": 8192, "layer": layer}}, state)
    assert (calls["base"] > b0) == expect_base, (m, layer)
xn = torch.randn(8192, 32, device="cuda").to(torch.bfloat16).t()   # non-contiguous
b0 = calls["base"]; kf({"x": xn, "config": {"m": 32, "n": 2304, "k": 8192, "layer": "qkv_gate"}}, state); assert calls["base"] > b0
print("dispatch ok, ctx binds", calls["ctx"]); print("TEST PASS")
