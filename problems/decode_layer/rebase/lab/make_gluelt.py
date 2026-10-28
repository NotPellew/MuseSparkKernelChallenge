"""LAB: T >= 128 glue with several tokens per program, or a register cap so two programs fit on one SM.

lab/v_gluelt.py = cand_vj_np2b.py (md5-checked, not edited) + Triton variants of _boundary1 / _route / _boundary2.
NP_GLUELT is read at launch (the frozen prepare picks are untouched):

  (unset) / base / none   np2b launches
  t2                      2 tokens per program, grid T/2, on b1, route and b2
  t4                      4 tokens per program, grid T/4
  occ                     alias of b1=occ
  b1=t2,rt=base,b2=t4    per kernel (b1, rt, b2)

Applied only when T >= 128 and T is divisible by the token count. T < 128 stays on the np2b kernels
(_route_split included). Each token keeps np2b's math: the same num_warps, the same 1-D tl.sum / tl.argmax
over that token's own vector, the same constants. Loads of the tokens are interleaved so the chains can overlap.
occ sets maxnreg=64 on _boundary1 (16 warps = 512 threads; 512 * 64 * 2 = 65536 regs, two CTAs per SM) and
does not change num_warps, so the reduction tree stays the one np2b compiles.

Not a submission. usage: python3 problems/decode_layer/rebase/lab/make_gluelt.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
NP2B_MD5 = "37a338910e963c3c0c5640f288f0051c"
src = (HERE.parent / "cand_vj_np2b.py").read_text()
if hashlib.md5(src.encode()).hexdigest() != NP2B_MD5:
    sys.exit("cand_vj_np2b.py is not the np2b this generator was written for")


def sub(old, new, count=1):
    global src
    c = src.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:110]!r}")
    src = src.replace(old, new, count)


def _tok_lines(n, lines_of):
    out = []
    for i in range(n):
        out.extend(lines_of(i))
    return out


def _b1(n):
    """n tokens, loads interleaved, each token a separate 8192-wide tl.sum (num_warps stays 16)."""
    L = [
        "    pid = tl.program_id(0)",
        "    offs = tl.arange(0, 8192)",
        "    a1v, b1v = _gate_ab(A1, offs)",
    ]
    L += _tok_lines(n, lambda i: [
        f"    t{i} = pid * {n} + {i}",
        f"    st{i} = tl.load(STREAM + t{i} * 8192 + offs)",
    ])
    L += [
        "    gw = 1.0 + tl.load(G + offs).to(tl.float32)",
        "    if USE_PDL:",
        "        tl.extra.cuda.gdc_launch_dependents()",
        "        tl.extra.cuda.gdc_wait()",
    ]
    L += _tok_lines(n, lambda i: [f"    a{i} = tl.zeros([8192], dtype=tl.float32)"])
    L.append("    for s in range(S):")
    L += _tok_lines(n, lambda i: [
        f"        a{i} += tl.load(P + (s * T + t{i}) * 8192 + offs)",
    ])
    L += _tok_lines(n, lambda i: [f"    ss{i} = tl.sum(a{i} * a{i}, 0)"])
    L += _tok_lines(n, lambda i: [
        f"    nr{i} = a{i} * tl.rsqrt(ss{i} / 8192.0 + 1e-8)",
        f"    s1_{i} = a1v * st{i} + b1v * nr{i}",
        f"    tl.store(S1OUT + t{i} * 8192 + offs, s1_{i})",
    ])
    L += _tok_lines(n, lambda i: [f"    q{i} = tl.sum(s1_{i} * s1_{i}, 0)"])
    L += _tok_lines(n, lambda i: [
        f"    hh{i} = s1_{i} * tl.rsqrt(q{i} / 8192.0 + 1e-5) * gw",
        f"    tl.store(HOUT + t{i} * 8192 + offs, hh{i}.to(tl.bfloat16))",
    ])
    return "\n".join(L)


def _b2(n):
    L = [
        "    pid = tl.program_id(0)",
        "    offs = tl.arange(0, 8192)",
        "    m = offs < NU",
        "    gp = 1.0 + tl.load(GPOST + offs).to(tl.float32)",
        "    gn = 1.0 + tl.load(GNEXT + offs).to(tl.float32)",
        "    a2v, b2v = _gate_ab(A2, offs)",
    ]
    L += _tok_lines(n, lambda i: [
        f"    t{i} = pid * {n} + {i}",
        f"    s1v{i} = tl.load(S1 + t{i} * 8192 + offs)",
    ])
    L += [
        "    if USE_PDL:",
        "        tl.extra.cuda.gdc_launch_dependents()",
        "        tl.extra.cuda.gdc_wait()",
    ]
    L += _tok_lines(n, lambda i: [f"    f{i} = tl.zeros([8192], dtype=tl.float32)"])
    L.append("    for s in range(S):")
    L += _tok_lines(n, lambda i: [
        f"        f{i} += tl.load(P + (s * T + t{i}) * NU + offs, mask=m, other=0.0)",
    ])
    L += _tok_lines(n, lambda i: [f"    f{i} = f{i} * gp"])
    L += _tok_lines(n, lambda i: [f"    sf{i} = tl.sum(f{i} * f{i}, 0)"])
    L += _tok_lines(n, lambda i: [
        f"    nr{i} = f{i} * tl.rsqrt(sf{i} / 8192.0 + 1e-8)",
        f"    s2_{i} = a2v * s1v{i} + b2v * nr{i}",
        f"    tl.store(SOUT + t{i} * 8192 + offs, s2_{i})",
    ])
    L += _tok_lines(n, lambda i: [f"    q{i} = tl.sum(s2_{i} * s2_{i}, 0)"])
    L += _tok_lines(n, lambda i: [
        f"    hh{i} = s2_{i} * tl.rsqrt(q{i} / 8192.0 + 1e-5) * gn",
        f"    tl.store(HOUT + t{i} * 8192 + offs, hh{i}.to(tl.bfloat16))",
    ])
    return "\n".join(L)


def _rt(n):
    L = [
        "    pid = tl.program_id(0)",
        "    e = tl.arange(0, 256)",
        "    c = tl.arange(0, 4096)",
        "    biasv = tl.load(BIAS + e)",
        "    gpre = 1.0 + tl.load(GPRE + c).to(tl.float32)",
        "    lsv = tl.load(LS)",
    ]
    L += _tok_lines(n, lambda i: [
        f"    t{i} = pid * {n} + {i}",
        f"    logit{i} = tl.zeros([256], dtype=tl.float32)",
        f"    pooled{i} = tl.zeros([4096], dtype=tl.float32)",
    ])
    L += [
        "    if USE_PDL:",
        "        tl.extra.cuda.gdc_launch_dependents()",
        "        tl.extra.cuda.gdc_wait()",
        "    for s in range(S):",
    ]
    L += _tok_lines(n, lambda i: [
        f"        b{i} = P + (s * T + t{i}) * 4608",
        f"        logit{i} += tl.load(b{i} + 4096 + e) + tl.load(b{i} + 4352 + e)",
        f"        pooled{i} += tl.load(b{i} + c)",
    ])
    L += _tok_lines(n, lambda i: [
        f"    sc{i} = tl.sigmoid(logit{i} * 0.1767766952966369)",
        f"    sel{i} = sc{i} + biasv",
        f"    ids{i} = tl.zeros([8], dtype=tl.int32)",
        f"    wv{i} = tl.zeros([8], dtype=tl.float32)",
    ])
    L.append("    k8 = tl.arange(0, 8)")
    L.append("    for k in tl.static_range(8):")
    L += _tok_lines(n, lambda i: [
        f"        idx{i} = tl.argmax(sel{i}, 0)",
        f"        val{i} = tl.sum(tl.where(e == idx{i}, sc{i}, 0.0), 0)",
        f"        ids{i} = tl.where(k8 == k, idx{i}, ids{i})",
        f"        wv{i} = tl.where(k8 == k, val{i}, wv{i})",
        f"        sel{i} = tl.where(e == idx{i}, float(\"-inf\"), sel{i})",
    ])
    L += _tok_lines(n, lambda i: [
        f"    wv{i} = wv{i} / (tl.sum(wv{i}, 0) + 1e-15)",
        f"    tl.store(IDS + t{i} * 8 + k8, ids{i})",
        f"    lid{i} = (ids{i} - lsv + 256) % 256",
        f"    tl.store(LIDS + t{i} * 8 + k8, tl.where(lid{i} < 32, lid{i}, -1))",
        f"    tl.store(WTS + t{i} * 8 + k8, wv{i})",
    ])
    L += _tok_lines(n, lambda i: [
        f"    x{i} = pooled{i} * tl.rsqrt(tl.sum(pooled{i} * pooled{i}, 0) / 4096.0 + 1e-5) * gpre",
    ])
    L += [
        "    ch = c // 64",
        "    kk = c % 64",
        "    kb = kk // 16",
        "    r = kk % 16",
        "    if PERMUTED:",
    ]
    L += _tok_lines(n, lambda i: [
        f"        po{i} = ((t{i} * 64 + ch) * 4 + (r % 8) // 2) * 16 + kb * 4 + (r // 8) * 2 + (r % 2)",
        f"        tl.store(XOUT + po{i}, x{i}.to(tl.bfloat16).to(tl.float16))",
    ])
    L.append("    else:")
    L += _tok_lines(n, lambda i: [
        f"        tl.store(XOUT + t{i} * 4096 + c, x{i}.to(tl.bfloat16))",
    ])
    return "\n".join(L)


def _kernel(name, args, n, body):
    return f"@triton.jit\ndef {name}({args}):\n" + body(n) + "\n"


B1_ARGS = "P, S: tl.constexpr, T, STREAM, A1, B1, G, S1OUT, HOUT, USE_PDL: tl.constexpr = False"
B2_ARGS = ("P, S: tl.constexpr, T, NU: tl.constexpr, S1, A2, B2, GPOST, GNEXT, SOUT, HOUT, "
           "USE_PDL: tl.constexpr = False")
RT_ARGS = ("P, S: tl.constexpr, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED: tl.constexpr, "
           "USE_PDL: tl.constexpr = False")

KERNELS = "\n".join([
    "# ---- lab/make_gluelt.py: T >= 128 multi-token glue. Per-token math matches _boundary1 / _route / _boundary2.",
    _kernel("_boundary1_lt2", B1_ARGS, 2, _b1),
    _kernel("_boundary1_lt4", B1_ARGS, 4, _b1),
    _kernel("_boundary2_lt2", B2_ARGS, 2, _b2),
    _kernel("_boundary2_lt4", B2_ARGS, 4, _b2),
    _kernel("_route_lt2", RT_ARGS, 2, _rt),
    _kernel("_route_lt4", RT_ARGS, 4, _rt),
    "",
])

HELPERS = r'''
def _gluelt_arm(which):
    """NP_GLUELT -> base | t2 | t4 | occ for which in (b1, rt, b2). occ on rt/b2 is an explicit request."""
    spec = _os.environ.get("NP_GLUELT", "").strip().lower()
    if spec in ("", "base", "none", "np2b"):
        return "base"
    if spec == "occ":
        spec = "b1=occ"
    if "=" in spec or ":" in spec:
        picked = {}
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            k, v = part.replace(":", "=").split("=")
            picked[k.strip()] = v.strip()
        arm = picked.get(which, "base")
    else:
        arm = spec
    if arm not in ("base", "t2", "t4", "occ"):
        raise RuntimeError(f"NP_GLUELT {spec!r} -> {arm!r} for {which}")
    return arm


def _gluelt_b1(P, S, T, stream, gate, g, s1, h):
    pdl = _pdl(T)
    arm = _gluelt_arm("b1")
    nt = {"t2": 2, "t4": 4}.get(arm, 0)
    if nt and T >= 128 and T % nt == 0:
        fn = _boundary1_lt2 if nt == 2 else _boundary1_lt4
        fn[(T // nt,)](P, S, T, stream, gate, gate, g, s1, h, num_warps=16, USE_PDL=pdl, launch_pdl=pdl)
    elif arm == "occ" and T >= 128:
        # 16 warps, maxnreg 64: two CTAs fit in the 65536-reg file. Same num_warps as np2b.
        _boundary1[(T,)](P, S, T, stream, gate, gate, g, s1, h,
                         num_warps=16, maxnreg=64, USE_PDL=pdl, launch_pdl=pdl)
    else:
        _boundary1[(T,)](P, S, T, stream, gate, gate, g, s1, h,
                         num_warps=16, USE_PDL=pdl, launch_pdl=pdl)


def _gluelt_rt(P, S, T, bias, gpre, ids, wts, xm, ls, lids, permuted):
    pdl = _pdl(T)
    arm = _gluelt_arm("rt")
    nt = {"t2": 2, "t4": 4}.get(arm, 0)
    if nt and T >= 128 and T % nt == 0:
        fn = _route_lt2 if nt == 2 else _route_lt4
        fn[(T // nt,)](P, S, T, bias, gpre, ids, wts, xm, ls, lids,
                       PERMUTED=permuted, num_warps=8, USE_PDL=pdl, launch_pdl=pdl)
    elif arm == "occ" and T >= 128:
        _route[(T,)](P, S, T, bias, gpre, ids, wts, xm, ls, lids,
                     PERMUTED=permuted, num_warps=8, maxnreg=64, USE_PDL=pdl, launch_pdl=pdl)
    else:
        _route[(T,)](P, S, T, bias, gpre, ids, wts, xm, ls, lids,
                     PERMUTED=permuted, num_warps=8, USE_PDL=pdl, launch_pdl=pdl)


def _gluelt_b2(P, S, T, nu, s1, gate, gpost, gnext, s2, out):
    pdl = _pdl(T)
    arm = _gluelt_arm("b2")
    nt = {"t2": 2, "t4": 4}.get(arm, 0)
    if nt and T >= 128 and T % nt == 0:
        fn = _boundary2_lt2 if nt == 2 else _boundary2_lt4
        fn[(T // nt,)](P, S, T, nu, s1, gate, gate, gpost, gnext, s2, out,
                       num_warps=16, USE_PDL=pdl, launch_pdl=pdl)
    elif arm == "occ" and T >= 128:
        _boundary2[(T,)](P, S, T, nu, s1, gate, gate, gpost, gnext, s2, out,
                         num_warps=16, maxnreg=64, USE_PDL=pdl, launch_pdl=pdl)
    else:
        _boundary2[(T,)](P, S, T, nu, s1, gate, gate, gpost, gnext, s2, out,
                         num_warps=16, USE_PDL=pdl, launch_pdl=pdl)


'''

sub(
    "# Full list and evidence: problems/decode_layer/rebase/NOTES.md (REVIEW GUIDE).\n",
    "# Full list and evidence: problems/decode_layer/rebase/NOTES.md (REVIEW GUIDE).\n"
    "# LAB ONLY, generated by rebase/lab/make_gluelt.py (do not submit): NP_GLUELT selects the T >= 128 glue arm.\n",
)
sub("def _marlin_bank(weights):", KERNELS + "def _marlin_bank(weights):")
sub("def _after_attention(data, state, o_in, gate, T):", HELPERS + "def _after_attention(data, state, o_in, gate, T):")
sub(
    """        _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))""",
    """        _gluelt_b1(P, S, T, data["stream"], state["gate1"], state["g_preffn"], s1, h)""",
)
sub(
    """        _route[(T,)](P, S, T, state["bias"], state["g_preexp"], ids, wts, xm, data["local_start"], lids,
                     PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))""",
    """        _gluelt_rt(P, S, T, state["bias"], state["g_preexp"], ids, wts, xm, data["local_start"], lids,
                    not (use_marlin or use_ma))""",
)
sub(
    """        _boundary2[(T,)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"],
                         s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))""",
    """        _gluelt_b2(P, S, T, nu, s1, state["gate2"], state["g_postffn"], state["g_next"], s2, out)""",
)

out = HERE / "v_gluelt.py"
out.write_text(src)
print(f"wrote {out} ({out.stat().st_size} bytes, md5 {hashlib.md5(src.encode()).hexdigest()})")
