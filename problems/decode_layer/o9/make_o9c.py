"""Round o9c: late-trigger PDL modes for the lsk projections + TUNE12 in-layer A/B (adopting by 0.3%).

LAB12 (O9-1, 4688c30c22964ddc) showed that PDL-launching the pooler costs +1.3..+6.2 us per layer even with the side
stream empty. lsk modes 1/2 trigger the dependents right after griddepcontrol.wait, i.e. in the FIRST wave: the
pooler at T1 is 512 CTAs (2 waves at 2 CTAs/SM), so the dependent row_norm cluster kernel (PDL) becomes resident
while the pooler's second wave still waits for slots. New modes:
  4 = W chunks pre-issued before griddepcontrol.wait (as 1), dependents triggered after the main loop;
  5 = wait first (as 2), dependents triggered after the main loop.
Modes 0-3 compile to the same code as before (additive change). TUNE12 per bucket T1/8/16/32 (sliding + full,
graph replay, cold L2, judge-shaped inputs): base | pool4 | pool5 | pool3 (wait first, no trigger) | qkv5 (qkv at mode 2 -> 5) | unp late (2 -> 5,
1 -> 4) | late4/late5 (all three) | o0 (the o projection launched without PDL; plan key o_pdl, default 1) |
pfr2 (L2 prefetch of the packed router during attention; plan key pfr2, default 0).
usage: python make_o9c.py <cand_o9b_frozen.py> <out.py> tune|frozen [O9C_PLANS repr]"""
import sys

base, outp, mode = sys.argv[1:4]
src = open(base).read()


def rep(old, new, n=1):
    global src
    c = src.count(old)
    assert c == n, (c, old[:120])
    src = src.replace(old, new)


rep('''  // pdl 1: the weights do not depend on the previous kernel, so their first chunks go out before the PDL wait;
  // pdl 2: wait first (PDL hides only the launch latency), trigger the dependents right after; 3: no early trigger.
  if (pdl >= 2) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (pdl == 2) asm volatile("griddepcontrol.launch_dependents;" :::);
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) loadw(d, c0 + d * WK);
  if (pdl == 1) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" :::);
  }''', '''  // pdl 1: the weights do not depend on the previous kernel, so their first chunks go out before the PDL wait;
  // pdl 2: wait first (PDL hides only the launch latency), trigger the dependents right after; 3: no early trigger.
  // pdl 4 / 5: as 1 / 2, but the dependents are triggered after the main loop (o9c: a multi-wave grid that triggers
  // in its first wave lets the dependent grid take the SM slots its later waves need).
  if (pdl == 2 || pdl == 3 || pdl == 5) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (pdl == 2) asm volatile("griddepcontrol.launch_dependents;" :::);
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) loadw(d, c0 + d * WK);
  if (pdl == 1 || pdl == 4) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (pdl == 1) asm volatile("griddepcontrol.launch_dependents;" :::);
  }''')
rep('''  // ---- epilogue: per-warp partials -> smem [warp][tok][n], summed over warps (fixed order)
  float* red = smem;''', '''  if (pdl >= 4) asm volatile("griddepcontrol.launch_dependents;" :::);  // late trigger (modes 4 / 5)
  // ---- epilogue: per-warp partials -> smem [warp][tok][n], summed over warps (fixed order)
  float* red = smem;''')

# pfr2 plan key (default 0 = off): L2 prefetch of the packed lsk router (8.4 MB, hi/lo) on the prefetch stream right
# after the qkv GEMM, so the side-stream router reads L2 instead of competing with the pooler for DRAM (LAB12: the
# router GEMM costs ~2.4 us at T1/T8 through that contention). Weights only; issued and consumed in the same call.
rep('''def _pf_bytes_view(t):
    return t.view(-1).view(torch.uint8)
''', '''def _pf_bytes_view(t):
    return t.view(-1).view(torch.uint8)


@triton.jit
def _l2pf_flat_kernel(p_ptr, nbytes, PART: tl.constexpr):
    """cp.async.bulk.prefetch.L2 of a flat byte range: 16 parts of PART bytes per program."""
    offs = tl.program_id(0) * (16 * PART) + tl.arange(0, 16) * PART
    ok = offs < nbytes
    ptrs = p_ptr + tl.where(ok, offs, 0)
    sz = tl.where(ok, tl.minimum(nbytes - offs, PART), 16)
    tl.inline_asm_elementwise("cp.async.bulk.prefetch.L2.global [$1], $2;\\n\\tmov.u32 $0, 0;", "=r,l,r",
                              [ptrs, sz], dtype=tl.int32, is_pure=False, pack=1)
''')
rep('''        pf_attention()
''', '''        pf_attention()
        pf_router()
''', 2)
rep('''    # The post-attention boundary folded into the o epilogue (moments) and the pooler/router prologues.''',
    '''    def pf_router():
        if not plan.get("pfr2", 0) or state.get("lsk") is None or plan["router"][0] != "lsk":
            return
        rb = _pf_bytes_view(state["lsk"]["router"])
        fork(pfs)
        with torch.cuda.stream(pfs):
            _l2pf_flat_kernel[(triton.cdiv(rb.numel(), 16 * 4096),)](rb, rb.numel(), PART=4096, num_warps=1)

    # The post-attention boundary folded into the o epilogue (moments) and the pooler/router prologues.''')

# o_pdl plan key (default 1 = unchanged): the o projection without PDL (TUNE12 candidate "o0")
rep('''        a = _gemm(attn, state["o"], ("skinny", oc[1]) if oc[0] == "skinny_fused" else oc, state, pdl, plan["pf"],''',
    '''        a = _gemm(attn, state["o"], ("skinny", oc[1]) if oc[0] == "skinny_fused" else oc, state,
                  pdl and bool(plan.get("o_pdl", 1)), plan["pf"],''')
rep('''        a = _o_stage(attn, gate, state, plan, pdl, mom=mom_args)''',
    '''        a = _o_stage(attn, gate, state, plan, pdl and bool(plan.get("o_pdl", 1)), mom=mom_args)''')

# WV8 variant 25091 (= 25089 + FUSE: q norm/quantize and the new K/V rows in the kernel, no _qkv_post_kernel) for
# the full v1 route: compiled in the tune file, and in a frozen file only if its plans use it
_wv8f = mode == "tune" or "25091" in (sys.argv[4] if len(sys.argv) > 4 else "")
if _wv8f:
    rep('''    WV8_CASE(3)
''', '''    WV8_CASE(3)
    WV8_CASE(25091)
''')
    rep("WV8_VARIANTS = (25089, 3)", "WV8_VARIANTS = (25089, 3, 25091)")

if mode == "tune":
    tail = '''
# ============================================================================ round o9c: TUNE12 (prepare only)
TUNE12 = True
TUNE12_ADOPT = True
TUNE12_BUDGET_S = 90.0
TUNE12_FORCE_LOCAL = False  # local testing only
TUNE12_ORDER = (1, 8, 16, 32)


def _late(c):
    """the lsk choice with its PDL mode moved to the late-trigger twin (1 -> 4, 2 -> 5, 0 -> 5), else None"""
    if c[0] != "lsk":
        return None
    m = c[1][4]
    nm = {0: 5, 1: 4, 2: 5}.get(m)
    return None if nm is None else (c[0], tuple(c[1][:4]) + (nm,), c[2])


def _lmode(c, m):
    return None if c[0] != "lsk" else (c[0], tuple(c[1][:4]) + (m,), c[2])


def _tune12(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines = []
    for b in TUNE12_ORDER:
        if time.time() - t0 > TUNE12_BUDGET_S or _over_guard():
            lines.append(f"[o9c] budget hit before T{b}: plan kept")
            continue
        base = dict(state["plans"][b])
        if not base.get("pdl"):
            continue
        cands = [("base", base)]
        p4, p5 = _lmode(base["pooler"], 4), _lmode(base["pooler"], 5)
        if p4 is not None:
            cands += [("pool4", dict(base, pooler=p4)), ("pool5", dict(base, pooler=p5)),
                      ("pool3", dict(base, pooler=_lmode(base["pooler"], 3)))]
        q5 = _late(base["qkv"]) if base["qkv"][0] == "lsk" and base["qkv"][1][4] == 2 else None
        if q5 is not None:
            cands.append(("qkv5", dict(base, qkv=q5)))
        u = _late(base["unpooler"]) if base["unpooler"][0] == "lsk" and base["unpooler"][1][4] in (1, 2) else None
        if u is not None:
            cands.append(("unpL", dict(base, unpooler=u)))
        if p4 is not None:
            late = dict(base, pooler=p4)
            if q5 is not None:
                late["qkv"] = q5
            if u is not None:
                late["unpooler"] = u
            cands.append(("late4", late))
            cands.append(("late5", dict(late, pooler=p5)))
        cands.append(("o0", dict(base, o_pdl=0)))
        if base.get("a9_f") and base["a9_f"][0] == "wv8" and state.get("wv8") is not None:
            cands.append(("wv8f", dict(base, a9_f=("wv8", (base["a9_f"][1][0], base["a9_f"][1][1] | 2), 0))))
        if base["router"][0] == "lsk":
            cands.append(("pfr2", dict(base, pfr2=1)))
            if u is not None:
                cands.append(("pfr2+unpL", dict(base, pfr2=1, unpooler=u)))
            if q5 is not None:
                cands.append(("pfr2+qkv5", dict(base, pfr2=1, qkv=q5)))
        if len(cands) == 1:
            continue
        try:
            state["plans"][b] = _ab8(state, b, cands, flush, lines, "o9c", ("sliding", "full"))
        except Exception as e:  # noqa: BLE001
            lines.append(f"[o9c] T{b} ERR {type(e).__name__}: {str(e)[:100]}")
            state["plans"][b] = base
    del flush
    print(f"[tune12] {time.time() - t0:.1f}s {torch.cuda.get_device_name()}")
    print("\\n".join(lines), flush=True)
    print("[plans_o9c] " + repr({b: {k: state["plans"][b].get(k, 1) for k in ("qkv", "pooler", "unpooler", "o_pdl", "pfr2", "a9_f")}
                                 for b in TUNE12_ORDER}), flush=True)


'''
    rep("# ============================================================================ API\n",
        tail + "# ============================================================================ API\n")
    rep('''    if any(p.get("a9_s") or p.get("a9_f") for p in state["plans"].values()):
        _a9_gate(state)''', '''    if TUNE12 and state.get("lsk") is not None and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE12_FORCE_LOCAL):
        plans0o12 = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _tune12(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune12] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = plans0o12
        if not TUNE12_ADOPT:
            state["plans"] = plans0o12
    if any(p.get("a9_s") or p.get("a9_f") for p in state["plans"].values()):
        _a9_gate(state)''')
else:
    plans = eval(sys.argv[4])  # noqa: S307
    blk = ("\n# Round o9c FROZEN: late-trigger lsk PDL modes adopted in-layer (o9c tune check [plans_o9c] line).\n"
           f"O9C_PLANS = {plans!r}\n"
           "for _b, _u in O9C_PLANS.items():\n    DEFAULT_PLANS[_b].update(_u)\n")
    rep("\n\ndef _shrink_stages(plan, ns_max=2):", blk + "\n\ndef _shrink_stages(plan, ns_max=2):")
open(outp, "w").write(src)
print("ok", outp)
