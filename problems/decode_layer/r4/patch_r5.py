"""Round 4b sweep: on a frozen round-4 file (freeze_r4.py output, which still contains _ab4), apply patch_slpdl.py
(SL with PDL: KV tiles before griddepcontrol.wait) and add TUNE5: per bucket whose plan uses SL, A/B
base / sl_pdl / sl_pdl + qkv lsk PDL mode 2 (the qkv GEMM triggers its dependents right after its own wait, so SL's
CTAs launch early and stream the KV cache while the qkv GEMM runs) / qkv mode 2 alone; sliding + full layers,
adopting by TUNE3_MARGIN. Prints [r5] rows and [plans_r5].
usage: python patch_r5.py <frozen_r4.py> <out.py>"""
import os
import subprocess
import sys

inp, outp = sys.argv[1:3]
here = os.path.dirname(os.path.abspath(__file__))
tmp = outp + ".tmp.py"
subprocess.run([sys.executable, os.path.join(here, "patch_slpdl.py"), inp, tmp], check=True)
s = open(tmp).read()
os.remove(tmp)


def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old[:140])
    s = s.replace(old, new)


tune5 = '''# ============================================================================ round 4b: SL PDL A/B (prepare only)
TUNE5 = True
TUNE5_ADOPT = True
TUNE5_BUDGET_S = 80.0
TUNE5_FORCE_LOCAL = False  # local testing only


def _tune5(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines = []
    for b in (1, 8, 16, 32, 128, 256):
        base = dict(state["plans"][b])
        cands = [("base", base)]
        if base.get("sl", 0) and state.get("sl") is not None and base.get("pdl"):
            cands.append(("slp", dict(base, sl_pdl=1)))
            q = base.get("qkv")
            if q and q[0] == "lsk":
                q2 = (q[0], q[1][:4] + (2,), q[2])
                cands += [("slp_q2", dict(base, sl_pdl=1, qkv=q2)), ("q2", dict(base, qkv=q2))]
        if b == 1 and base.get("sl", 0) and base["o"][0] == "skinny" and state.get("lsk") is not None:
            cands.append(("olsk", dict(base, o=("lsk", (0, 1, 1, 0, 0), base["o"]))))  # SL leaves a plain o GEMM
        if not base.get("pdl"):  # T256 ran without PDL before the r8 MoE kernels
            cands.append(("pdl", dict(base, pdl=True)))
            if base.get("sl", 0) and state.get("sl") is not None:
                cands.append(("pdl_slp", dict(base, pdl=True, sl_pdl=1)))
            elif state.get("sl") is not None:  # SL n8 lost to FA3 by 0.6% in R4-2 without PDL
                cands.append(("pdl_sl8p", dict(base, pdl=True, sl=(8, 0), sl_pdl=1)))
        if len(cands) == 1:
            continue
        if time.time() - t0 > TUNE5_BUDGET_S or _over_guard():
            lines.append(f"[r5] budget hit before T{b}: plan kept")
            continue
        state["plans"][b] = _ab4(state, b, cands, flush, lines, "r5", ("sliding", "full"))
    del flush
    print(f"[tune5] {time.time() - t0:.1f}s {torch.cuda.get_device_name()}")
    print("\\n".join(lines), flush=True)
    print("[plans_r5] " + repr({b: {k: v for k, v in state["plans"][b].items() if not k.startswith("_")}
                                for b in (1, 8, 16, 32, 128, 256)}), flush=True)


'''
rep("# ============================================================================ API\n",
    tune5 + "# ============================================================================ API\n")
rep('''    if TUNE3B and _bnd_mod(state) is not None''', '''    if TUNE5 and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE5_FORCE_LOCAL):
        plans0r5 = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _tune5(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune5] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = plans0r5
        if not TUNE5_ADOPT:
            state["plans"] = plans0r5
    if TUNE3B and _bnd_mod(state) is not None''')
open(outp, "w").write(s)
print("ok", outp)
