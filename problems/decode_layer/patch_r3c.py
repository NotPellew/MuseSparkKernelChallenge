"""patch_r3c.py <in.py> <out.py>: lsk PDL modes for an r3b-patched file (needs _ab_bucket from patch_r3b.py).
lsk cfg[4] (upd): 0 no PDL; 1 PDL, first W chunks before griddepcontrol.wait (R3-1: loses 2-7 us/layer vs 0);
2 PDL, wait first then all loads (PDL hides only the launch), trigger right after the wait; 3 = 2 without the early
launch_dependents trigger. TUNE3C (prepare, H200 only): per bucket 1/8/16/32, all lsk keys at upd 2 / 3 and
leave-one-out at 2 vs the file's plans; adopts a winner only by TUNE3_MARGIN; runs before TUNE3B."""
import sys

inp, outp = sys.argv[1:3]
s = open(inp).read()


def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:100])
    s = s.replace(a, b)


rep('''  // The weights do not depend on the previous kernel: their first chunks are in flight before the PDL wait.
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) loadw(d, c0 + d * WK);
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" :::);
  }''',
'''  // pdl 1: the weights do not depend on the previous kernel, so their first chunks go out before the PDL wait;
  // pdl 2: wait first (PDL hides only the launch latency), trigger the dependents right after; 3: no early trigger.
  if (pdl >= 2) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (pdl == 2) asm volatile("griddepcontrol.launch_dependents;" :::);
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) loadw(d, c0 + d * WK);
  if (pdl == 1) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" :::);
  }''')
rep('''int(bool(pdl and upd)), torch.cuda.current_stream().cuda_stream)''',
    '''(int(upd) if pdl else 0), torch.cuda.current_stream().cuda_stream)''')
rep('''return f"L{var}:s{sp}{'e' if ev else ''}{'p' if upd else ''}"''',
    '''return f"L{var}:s{sp}{'e' if ev else ''}{f'p{upd}' if upd else ''}"''')
import os

tune = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "patch_r3b_src", "tune3c.py")).read()
rep("# ============================================================================ API\n",
    tune + "# ============================================================================ API\n")
rep("""    if TUNE3B and _bnd_mod(state) is not None""", """    if TUNE3C and state.get("lsk") is not None and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE3_FORCE_LOCAL):
        plans0c = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _tune3c(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune3c] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = plans0c
        if not TUNE3C_ADOPT:
            state["plans"] = plans0c
    if TUNE3B and _bnd_mod(state) is not None""")
rep("""    if TUNE3 or any(p.get("unpooler", ("",))[0] == "cublasT" for p in DEFAULT_PLANS.values()):
        state["wT"] = {(state["unpooler"].data_ptr(), HIDDEN, D_EXPERT): state["unpooler"].t().contiguous()}""",
    """    state["wT"] = {}
    if TUNE3 or TUNE3C or any(p.get("unpooler", ("",))[0] == "cublasT" for p in DEFAULT_PLANS.values()):
        state["wT"][(state["unpooler"].data_ptr(), HIDDEN, D_EXPERT)] = state["unpooler"].t().contiguous()
    if TUNE3C or any(p.get("pooler", ("",))[0] == "cublasT" for p in DEFAULT_PLANS.values()):
        state["wT"][(state["pooler"].data_ptr(), D_EXPERT, HIDDEN)] = state["pooler"].t().contiguous()""")
open(outp, "w").write(s)
print("ok", outp)
