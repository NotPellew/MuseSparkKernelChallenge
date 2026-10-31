"""stack10q legal in-process prewarm test, inside the judge image (5070 Ti here: sm_120 targets; the decode kernels are
sm_90a-only and do NOT run here, so the full kernel_fn / prepare cannot run locally).
usage: q_test.py <cand.py> <label> <out.json>
1. imports the candidate (exactly as the judge would load a module), snapshots RNG / env / child processes
2. C._np_prewarm_safe(dev): the candidate's own in-process synchronous prewarm (timed; children sampled from /proc)
3. not-gaming probes: global CPU + CUDA RNG state and os.environ unchanged by the prewarm
4. SGLANG_CRASH_ON_JIT_COMPILE=1 (set by THIS TEST, never by the candidate): any module the prewarm missed raises
5. the Marlin fallback path (_marlin_bank + _marlin_experts, which the prewarm exists for) vs reference._experts on
   fresh weight seeds x token counts x input distributions (normal, 1% channels x10 as reference dist="outliers",
   Student-t df 3); output sha256 recorded so a cold-cache and a warm-cache run can be compared bitwise."""
import hashlib, importlib.util, json, os, sys, threading, time
cand, label, outp = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, "/work/problems/decode_layer")
t00 = time.time()
def log(*a): print(f"[{time.time()-t00:7.1f}s]", *a, flush=True)
R = {"cand": cand, "label": label, "cand_md5": hashlib.md5(open(cand, "rb").read()).hexdigest()}
spec = importlib.util.spec_from_file_location("cand", cand); C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
import torch
dev = torch.device("cuda")
cache = os.environ["SGLANG_JIT_CACHE_DIR"]
pre_entries = sorted(str(p) for p in __import__("pathlib").Path(cache).rglob("build-*")) if os.path.isdir(cache) else []
R["cache_builds_before"] = len(pre_entries)
log("cand imported", R["cand_md5"], "gpu", torch.cuda.get_device_name(), "cache builds before:", len(pre_entries))
torch.manual_seed(99); torch.cuda.manual_seed_all(99); torch.cuda.init()
rng_cpu0, rng_cuda0 = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
env0 = dict(os.environ)
# control: which env keys does merely IMPORTING the 4 SGLang modules the prewarm imports set (no prewarm, separate process)?
import subprocess as _sp  # test harness only, never in the candidate
_ctl = _sp.run([sys.executable, "-c", "import os,json; e=dict(os.environ); "
    "from sglang.kernels.ops.quantization.gptq_marlin_repack import _jit_gptq_marlin_repack_module; "
    "from sglang.kernels.ops.moe.moe_wna16_marlin import _jit_moe_wna16_marlin_module; "
    "from sglang.kernels.ops.activation.activation import silu_and_mul; "
    "from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size; "
    "f=dict(os.environ); print('CTL'+json.dumps(sorted(k for k in set(e)|set(f) if e.get(k)!=f.get(k))))"],
    capture_output=True, text=True)
R["env_keys_set_by_sglang_import_alone"] = json.loads([l for l in _ctl.stdout.splitlines() if l.startswith("CTL")][0][3:])
# child-process sampler (library-internal compiler processes: ninja / nvcc / cicc / ptxas ...)
me = os.getpid(); seen = {}; stop = threading.Event()
def kids(pid):
    out = []
    try:
        for tid in os.listdir(f"/proc/{pid}/task"):
            with open(f"/proc/{pid}/task/{tid}/children") as fh:
                out += [int(x) for x in fh.read().split()]
    except Exception: pass
    return out
def sample():
    while not stop.is_set():
        todo = kids(me)
        while todo:
            c = todo.pop()
            try:
                with open(f"/proc/{c}/comm") as fh: seen[c] = fh.read().strip()
            except Exception: pass
            todo += kids(c)
        time.sleep(0.05)
th = threading.Thread(target=sample, daemon=True); th.start()
t1 = time.time()
pw = C._np_prewarm_safe(dev)
R["prewarm_s"] = time.time() - t1; stop.set(); th.join()
R["prewarm_ok"] = pw["ok"]; R["prewarm_msg"] = pw["msg"]
names = {}
for n in seen.values(): names[n] = names.get(n, 0) + 1
R["child_procs_seen_during_prewarm"] = names
log(f"prewarm {R['prewarm_s']:.1f}s ok={pw['ok']} msg={pw['msg'][:100]} children seen {names}")
R["rng_cpu_unchanged"] = bool(torch.equal(rng_cpu0, torch.get_rng_state()))
R["rng_cuda_unchanged"] = bool(torch.equal(rng_cuda0, torch.cuda.get_rng_state()))
env1 = dict(os.environ)
R["env_changed_keys"] = sorted(k for k in set(env0) | set(env1) if env0.get(k) != env1.get(k))
R["env_changed_beyond_sglang_import"] = sorted(set(R["env_changed_keys"]) - set(R["env_keys_set_by_sglang_import_alone"]))
R["threads_alive_after_prewarm"] = sorted(t.name for t in threading.enumerate() if t.name.startswith("np_prewarm"))
log("rng cpu/cuda unchanged", R["rng_cpu_unchanged"], R["rng_cuda_unchanged"], "env changed", R["env_changed_keys"], "beyond sglang import", R["env_changed_beyond_sglang_import"],
    "prewarm threads alive", R["threads_alive_after_prewarm"])
os.environ["SGLANG_CRASH_ON_JIT_COMPILE"] = "1"; log("SGLANG_CRASH_ON_JIT_COMPILE=1 from here (test only)")
from reference import generate_weights, _experts
TOL = float(getattr(C, "NP_MOE_TOL", 2e-2)); R["tol"] = TOL
rows = []; t_inproc = time.time(); first = True
for seed in (1234, 7, 2026):
    w = generate_weights(seed, device="cuda"); torch.cuda.synchronize()
    tb = time.time()
    st = {"g_postexp": w["post_expert_norm"].contiguous(), "marlin_cfg": {}}
    st["bank"] = C._marlin_bank(w); torch.cuda.synchronize()
    if first: R["bank_s_first"] = time.time() - tb
    g = torch.Generator(device="cuda").manual_seed(seed + 17)
    for T in (1, 2, 8, 16, 32, 64, 128, 256, 512):
        for dist in ("normal", "outliers", "student_t3"):
            x = torch.randn(T, C.D_EXPERT, generator=g, device="cuda")
            if dist == "outliers":
                idx = torch.randperm(C.D_EXPERT, generator=g, device="cuda")[: C.D_EXPERT // 100]; x[:, idx] *= 10
            elif dist == "student_t3":
                chi = torch.randn(T, C.D_EXPERT, 3, generator=g, device="cuda").pow(2).sum(-1) / 3
                x = x / chi.sqrt()
            x = x.to(torch.bfloat16)
            raw = torch.rand(T, 80, generator=g, device="cuda").argsort(dim=1)[:, :8].to(torch.int32)
            ids = torch.where(raw < C.LOCAL_EXPERTS, raw, torch.full_like(raw, -1)).contiguous()
            wt = torch.rand(T, 8, generator=g, device="cuda") * 0.25
            t2 = time.time()
            m = C._marlin_experts(x, wt, ids, st); torch.cuda.synchronize()
            dt = time.time() - t2
            if first: R["experts_first_call_s"] = dt; first = False
            ref = _experts(x.float(), ids, wt, w)   # the decode reference feeds float (ref_back: p is float)
            rel = float((m.float() - ref).norm() / ref.norm().clamp_min(1e-30))
            fin = bool(torch.isfinite(m.float()).all())
            rows.append({"seed": seed, "T": T, "dist": dist, "rel": rel, "finite": fin, "pass": fin and rel <= TOL,
                         "sha": hashlib.sha256(m.cpu().view(torch.int16).numpy().tobytes()).hexdigest()[:16],
                         "xmax": float(x.float().abs().max())})
    log(f"seed {seed}: worst rel {max(r['rel'] for r in rows if r['seed']==seed):.3e}")
    del w, st; torch.cuda.empty_cache()
R["inproc_after_prewarm_s"] = time.time() - t_inproc
R["rows"] = rows; R["all_pass"] = all(r["pass"] for r in rows); R["n"] = len(rows)
R["worst_rel"] = max(r["rel"] for r in rows)
post = sorted(str(p) for p in __import__("pathlib").Path(cache).rglob("build-*"))
R["cache_builds_after"] = len(post); R["total_s"] = time.time() - t00
json.dump(R, open(outp, "w"), indent=1)
log(f"DONE {label}: {R['n']} cases all_pass={R['all_pass']} worst_rel={R['worst_rel']:.3e} tol={TOL} "
    f"bank_first={R['bank_s_first']:.1f}s experts_first={R['experts_first_call_s']:.2f}s total={R['total_s']:.1f}s")
