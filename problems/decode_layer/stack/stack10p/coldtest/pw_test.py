"""stack10p prewarm mechanics test, inside the judge image with the GPU (5070 Ti here, sm_120 targets).
usage: pw_test.py <cand.py> cold|prewarm|kill   (fresh SGLANG_JIT_CACHE_DIR + TRITON_CACHE_DIR per run)
cold:    no child; time the in-process Marlin bank + _marlin_experts (= stack10's moe-check JIT cost)
prewarm: the candidate's own _np_prewarm_start/_np_prewarm_wait, then the in-process path under
         SGLANG_CRASH_ON_JIT_COMPILE=1 (any JIT module the child did not build raises)
kill:    child killed after 30 s by _np_prewarm_kill, then the in-process path (must build, not hang)"""
import importlib.util, os, sys, time, pathlib
cand, mode = sys.argv[1], sys.argv[2]
sys.path.insert(0, "/work/problems/decode_layer")
t00 = time.time()
def log(*a): print(f"[{time.time()-t00:7.1f}s]", *a, flush=True)
spec = importlib.util.spec_from_file_location("cand", cand); C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
import torch
log("cand imported; gpu", torch.cuda.get_device_name(), "jit cache", os.environ.get("SGLANG_JIT_CACHE_DIR"))
pw = None
if mode in ("prewarm", "kill"):
    pw = C._np_prewarm_start(); log("child started", pw is not None)
from reference import generate_weights
w = generate_weights(1234, device="cuda"); torch.cuda.synchronize(); log("weights generated")
if mode == "kill":
    time.sleep(max(0.0, 30 - (time.time() - t00)))
    C._np_prewarm_kill(pw); log("child killed; cache tree:")
    for p in sorted(pathlib.Path(os.environ["SGLANG_JIT_CACHE_DIR"]).rglob("*")):
        if p.is_dir() and len(p.relative_to(os.environ["SGLANG_JIT_CACHE_DIR"]).parts) <= 3: print("   ", p)
if mode == "prewarm":
    ok, msg = C._np_prewarm_wait(pw, time.time() + 900); log("child wait:", ok, msg, "| tail:", C._np_prewarm_tail(pw))
    os.environ["SGLANG_CRASH_ON_JIT_COMPILE"] = "1"; log("SGLANG_CRASH_ON_JIT_COMPILE=1 from here")
t1 = time.time()
st = {"g_postexp": w["post_expert_norm"].contiguous(), "marlin_cfg": {}}
st["bank"] = C._marlin_bank(w); torch.cuda.synchronize(); log(f"_marlin_bank {time.time()-t1:.1f}s")
g = torch.Generator(device="cuda").manual_seed(4711)
for T in (1, 8, 32, 100, 512):
    t2 = time.time()
    x = (torch.randn(T, C.D_EXPERT, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    raw = torch.rand(T, 80, generator=g, device="cuda").argsort(dim=1)[:, :8].to(torch.int32)
    ids = torch.where(raw < C.LOCAL_EXPERTS, raw, torch.full_like(raw, -1)).contiguous()
    wt = torch.rand(T, 8, generator=g, device="cuda") * 0.25
    m = C._marlin_experts(x, wt, ids, st); torch.cuda.synchronize()
    log(f"_marlin_experts T={T}: {time.time()-t2:.1f}s finite={bool(torch.isfinite(m.float()).all())}")
log(f"in-process Marlin path total {time.time()-t1:.1f}s; DONE {mode}")
