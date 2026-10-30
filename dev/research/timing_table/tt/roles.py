"""Kernel name -> role (which reference components the kernel computes) and the shape registry for the sample inputs.

Role tables are CANDIDATE-FAMILY data (a template instantiation names a role only for the build that has it); every row
carries `role_source` so an unmapped or heuristic role is visible in the output.  Verify against the real kernel list of FT-1.
"""
import re

# sk2_kernel<a,b,c,d,e,f,g,...> : the first 7 integer template arguments name the instantiation.
# Evidence: stack8d nsys/ncu (grid 96 = qkv 0.73 waves, 256 = o, 128 = pooler / unpooler; ncu dram 27 / 12 / 56 / 6 MB at T1),
# D0 ROLES (dev/research/d0_2026-10-30/d0_chain.py), judge profiles of v2bw4 / stack10 (kernel time ranking per shape).
SK2_ROLE = {
    (1, 8, 3, 1, 4, 2, 6): "qkv", (1, 8, 4, 1, 4, 1, 4): "o", (1, 8, 4, 1, 8, 1, 6): "pooler",
    (1, 16, 4, 1, 8, 1, 5): "pooler", (1, 8, 1, 1, 8, 2, 4): "unpooler",
    (1, 16, 3, 1, 4, 2, 5): "qkv", (1, 16, 4, 1, 4, 1, 4): "o", (1, 16, 4, 1, 4, 1, 5): "unpooler",
    (2, 32, 3, 1, 4, 2, 4): "qkv", (2, 32, 2, 2, 2, 2, 3): "o", (2, 32, 4, 2, 2, 2, 3): "pooler",
    (2, 32, 2, 2, 2, 2, 5): "unpooler", (2, 32, 1, 1, 8, 1, 4): "router",
}
# cuBLAS / library kernels of the verify >= 16 decode shapes (judge profile of v2bw4 / stack10, trace of stack8d T128 / T256)
NAME_ROLE = [
    (r"nvjet_sm90_tst_72x64_64x12", "qkv"), (r"qb_kernel", "qkv"),
    (r"ol_projection", "o"), (r"rl_early_projection", "o"),
    (r"nvjet_sm90_tss_80x64_64x11", "pooler"), (r"nvjet_sm90_tss_144x64_64x8", "pooler"),
    (r"nvjet_sm90_tst_128x64_64x8", "unpooler"), (r"nvjet_sm90_tst_128x128_64x6", "unpooler"),
    (r"moe_fused_persistent", "moe"), (r"moe_fused", "moe"),
    (r"attn_(fwd|combine2|prep2)_kernel", "attn"), (r"attn_kernel", "attn"),
    (r"^_boundary[12]$|^_route(_split)?$|^_combine_kernel$|boundary_kernel|moe_gather_kernel|moe_route_kernel|qk_prep_kernel", "glue"),
    (r"^nvjet_|cublasLt|splitKreduce", "dense_group"),          # prefill's cuBLAS GEMMs: only a group floor is honest
]
# components each role covers (see floors.py).  `pooler` also takes the router when the shape has no explicit router kernel.
ROLE_COMPONENTS = {
    "qkv": ["qkv"], "o": ["o"], "pooler": ["pooler"], "unpooler": ["unpooler"], "router": ["router"], "moe": ["moe"],
    "attn": ["attn"], "glue": ["acts"], "dense_group": ["qkv", "o", "pooler", "unpooler", "router"], "proj": ["proj"],
}
_PROBLEM_SINGLE = {"moe_w4a16": "moe", "attention_decode": "attn", "bf16_proj": "proj"}


def normalize_name(name):
    n = name.strip()
    n = n.replace("(anonymous namespace)::", "").replace("<unnamed>::", "")
    n = re.sub(r"\((int|bool|unsigned int|long long)\)\s*", "", n)
    n = re.sub(r"^void\s+", "", n)
    return re.sub(r"\s+", " ", n)


def short_name(name):
    n = normalize_name(name)
    m = re.match(r"(sk2_kernel<[^>]*?)(?:,|>)", n)
    k = sk2_key(name)
    if k:
        return "sk2<" + ",".join(map(str, k)) + ">"
    n = re.sub(r"<[^<>]*>?", lambda mm: mm.group(0)[:40], n, count=1)
    return n.split("(")[0][:60]


def sk2_key(name):
    n = normalize_name(name)
    m = re.match(r"sk2_kernel<\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)", n)
    return tuple(int(x) for x in m.groups()) if m else None


def role_of(name, problem="decode_layer"):
    """-> (role, role_source)"""
    if problem in _PROBLEM_SINGLE:
        return _PROBLEM_SINGLE[problem], f"single-kernel problem {problem}"
    k = sk2_key(name)
    if k is not None:
        if k in SK2_ROLE:
            return SK2_ROLE[k], f"SK2_ROLE table {k}"
        return "unmapped", f"sk2 key {k} not in SK2_ROLE"
    n = normalize_name(name)
    for pat, role in NAME_ROLE:
        if re.search(pat, n):
            return role, f"NAME_ROLE {role} /{pat[:30]}/"
    return "unmapped", "no rule"


# --------------------------------------------------------------------------------------------- shape registry
# stack8d nsys tags (h200/results/s8d_nsys, c7_ncu_clock): all ctx 80000, SLIDING layer.  T = tokens per step.
STACK8D_TAGS = {
    "T1": dict(load="decode 1", batch=1, ctx=80000, layer="sliding", q_len=1, spread="fixed"),
    "T8": dict(load="verify 1", batch=1, ctx=80000, layer="sliding", q_len=8, spread="fixed"),
    "T16": dict(load="decode 16", batch=16, ctx=80000, layer="sliding", q_len=1, spread="agentic"),
    "T128": dict(load="verify 16", batch=16, ctx=80000, layer="sliding", q_len=8, spread="agentic"),
    "T256": dict(load="verify 32", batch=32, ctx=80000, layer="sliding", q_len=8, spread="agentic"),
}


def shape_id(case):
    """canonical shape id: the judge's own words"""
    sp = f" spread={case['spread']}" if case.get("spread", "fixed") != "fixed" else ""
    ql = f" q_len={case['q_len']}" if case.get("q_len", 1) != 1 else ""
    if "load" in case and "layer" in case and "batch" in case:
        return f"batch={case['batch']} ctx={case['ctx']} layer={case['layer']} load={case['load']}{ql}{sp}"
    if "bs" in case:
        return f"bs={case['bs']} {case.get('sharding','ep8')}" + (f" load={case['load']}" if "load" in case else "")
    if "m" in case:
        return f"m={case['m']} layer={case['layer']}" + (f" load={case['load']}" if "load" in case else "")
    return str(case)


def case_from_judge(problem, c):
    """judge profile JSON case -> floors.py case"""
    if problem in ("decode_layer", "prefill_layer"):
        d = dict(batch=c["batch"], ctx=c["ctx"], layer=c["layer"], q_len=c.get("q_len", 1), spread=c.get("spread", "fixed"))
    elif problem == "moe_w4a16":
        d = dict(bs=c["bs"], sharding=c["sharding"])
    elif problem == "attention_decode":
        d = dict(batch=c["batch"], ctx=c["ctx"], heads=c.get("heads", "tp8"), layer=c["layer"], q_len=c.get("q_len", 1),
                 spread=c.get("spread", "fixed"))
    else:
        d = dict(m=c["m"], layer=c["layer"])
    if "load" in c:
        d["load"] = c["load"]
    return d
