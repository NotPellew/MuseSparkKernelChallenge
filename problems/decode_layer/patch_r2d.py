"""h128 (the attention track's round-2 idea, problems/attention_decode/cand_r2a.py): on the FA3 path, view the
cache's two 64-dim kv heads as ONE 128-dim kv head and give FA3 a block-diagonal FP8 q ([q_h, 0] for kv group 0,
[0, q_h] for group 1), so FA3 gathers each token's 128-byte K and V rows once for all 16 q heads instead of
64 bytes per kv head. Same math: the zero halves contribute exact zeros; each head's output is the matching half.
Plan key h128 (0/1), swept on the FA3 (verify) shapes.
usage: python patch_r2d.py <in.py> <out.py>"""
import sys

src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:80])
    s = s.replace(old, new)


# --- qkv epilogue: Q128 layout [T, 16, 128] with the head's group half written and the other half zeroed
rep("""                       pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps,
                       ROPE: tl.constexpr, SCALED: tl.constexpr, WRITE_GATE: tl.constexpr):""",
    """                       pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps,
                       ROPE: tl.constexpr, SCALED: tl.constexpr, WRITE_GATE: tl.constexpr,
                       Q128: tl.constexpr = False):""")
rep("""        if head < C_HQ:
            dst_q = q8_ptr + offs_m[None, :] * C_QS + head * C_HD + offs_d[:, None]
            tl.store(dst_q, y.to(tl.float8e4nv), mask=m_mask)""",
    """        if head < C_HQ:
            if Q128:
                grp = head // (C_HQ // C_HKV)
                dst_q = q8_ptr + offs_m[None, :] * (2 * C_QS) + head * (2 * C_HD) + offs_d[:, None]
                tl.store(dst_q + grp * C_HD, y.to(tl.float8e4nv), mask=m_mask)
                tl.store(dst_q + (1 - grp) * C_HD, tl.zeros_like(y).to(tl.float8e4nv), mask=m_mask)
            else:
                dst_q = q8_ptr + offs_m[None, :] * C_QS + head * C_HD + offs_d[:, None]
                tl.store(dst_q, y.to(tl.float8e4nv), mask=m_mask)""")
rep("""                EVICT: tl.constexpr, USE_PDL: tl.constexpr):
    \"\"\"qkv projection with the per-head epilogue.""",
    """                EVICT: tl.constexpr, USE_PDL: tl.constexpr, Q128: tl.constexpr = False):
    \"\"\"qkv projection with the per-head epilogue.""")
rep("""                           pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps, ROPE, SCALED, True)""",
    """                           pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps, ROPE, SCALED, True, Q128)""")
rep("""                     M, eps, BLOCK_M: tl.constexpr, ROPE: tl.constexpr, SCALED: tl.constexpr,
                     USE_PDL: tl.constexpr):""",
    """                     M, eps, BLOCK_M: tl.constexpr, ROPE: tl.constexpr, SCALED: tl.constexpr,
                     USE_PDL: tl.constexpr, Q128: tl.constexpr = False):""")
rep("""                       pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps, ROPE, SCALED, False)""",
    """                       pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps, ROPE, SCALED, False, Q128)""")
rep("""        BLOCK_M=bm, BLOCK_K=bk, ROPE=bool(c["rope_theta"]), SCALED=c["kv_scale"] != 1.0, EVICT=bool(ev),
        USE_PDL=pdl, num_warps=nw, num_stages=ns, launch_pdl=pdl)""",
    """        BLOCK_M=bm, BLOCK_K=bk, ROPE=bool(c["rope_theta"]), SCALED=c["kv_scale"] != 1.0, EVICT=bool(ev),
        USE_PDL=pdl, Q128=q8.shape[-1] == 2 * HD, num_warps=nw, num_stages=ns, launch_pdl=pdl)""")
rep("""        ROPE=bool(cfg["rope_theta"]), SCALED=cfg["kv_scale"] != 1.0, USE_PDL=pdl, num_warps=4, launch_pdl=pdl)
    return gate""",
    """        ROPE=bool(cfg["rope_theta"]), SCALED=cfg["kv_scale"] != 1.0, USE_PDL=pdl, Q128=q8.shape[-1] == 2 * HD,
        num_warps=4, launch_pdl=pdl)
    return gate""")

# --- norm-gate kernel: A128 input layout [T, 16, 128], the head's group half
rep("""def _norm_gate_kernel(a_ptr, g_ptr, out_ptr, R, stride_am, stride_gm, eps, BLOCK_R: tl.constexpr,
                      USE_PDL: tl.constexpr):""",
    """def _norm_gate_kernel(a_ptr, g_ptr, out_ptr, R, stride_am, stride_gm, eps, BLOCK_R: tl.constexpr,
                      USE_PDL: tl.constexpr, A128: tl.constexpr = False):""")
rep("""    a = tl.load(a_ptr + tok[:, None] * stride_am + hd[:, None] * C_HD + cols[None, :], mask=mask, other=0.0)""",
    """    if A128:
        a_off = hd * (2 * C_HD) + (hd // (C_HQ // C_HKV)) * C_HD
    else:
        a_off = hd * C_HD
    a = tl.load(a_ptr + tok[:, None] * stride_am + a_off[:, None] + cols[None, :], mask=mask, other=0.0)""")
rep("""    choice = plan["o"]
    if choice[0] == "skinny_fused":
        bn, bm, bk, split, nw, ns, ev, _ = choice[1]""",
    """    choice = plan["o"]
    a128 = attn.shape[1] == 2 * Q_SIZE
    if a128 and choice[0] == "skinny_fused":
        choice = ("skinny", choice[1])  # the fused prologue reads the 64-dim layout: norm-gate kernel instead
    if choice[0] == "skinny_fused":
        bn, bm, bk, split, nw, ns, ev, _ = choice[1]""")
rep("""                                             BLOCK_R=16, USE_PDL=pdl, num_warps=4, launch_pdl=pdl)""",
    """                                             BLOCK_R=16, USE_PDL=pdl, A128=a128, num_warps=4, launch_pdl=pdl)""")

# --- FA3 call on the 128-dim view
rep("""    if _HAS_FA3 and not state.get("force_fallback"):
        scaled = cfg["kv_scale"] != 1.0
        descale = {}
        if scaled:
            b = cfg["batch"]
            descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(b, HKV),
                           v_descale=data["v_scale"].reshape(1, 1).expand(b, HKV))
        out = flash_attn_with_kvcache(
            q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],""",
    """    q128 = q8.shape[-1] == 2 * HD
    if _HAS_FA3 and not state.get("force_fallback"):
        scaled = cfg["kv_scale"] != 1.0
        descale = {}
        nkv = 1 if q128 else HKV
        if scaled:
            b = cfg["batch"]
            descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(b, nkv),
                           v_descale=data["v_scale"].reshape(1, 1).expand(b, nkv))
        kc, vc = data["k_cache"], data["v_cache"]
        if q128:
            kc = kc.view(kc.shape[0], kc.shape[1], 1, 2 * HD)
            vc = vc.view(vc.shape[0], vc.shape[1], 1, 2 * HD)
        out = flash_attn_with_kvcache(
            q=q8, k_cache=kc, v_cache=vc, page_table=data["page_table"],""")
rep("""            scheduler_metadata=data["scheduler_metadata"], **descale)
        if isinstance(out, tuple):
            out = out[0]
        out = out.reshape(T, Q_SIZE)
        return out if out.dtype == torch.bfloat16 else out.to(torch.bfloat16)
    return _attention_fallback(data, q8)""",
    """            scheduler_metadata=None if q128 else data["scheduler_metadata"], **descale)
        if isinstance(out, tuple):
            out = out[0]
        out = out.reshape(T, 2 * Q_SIZE if q128 else Q_SIZE)
        return out if out.dtype == torch.bfloat16 else out.to(torch.bfloat16)
    if q128:  # local stand-in: the 64-dim fallback on each head's half, scattered into the 128-dim layout
        qv = q8.view(T, HKV, HQ // HKV, HKV, HD)
        q64 = torch.stack([qv[:, g, :, g, :] for g in range(HKV)], dim=1).reshape(T, HQ, HD)
        o64 = _attention_fallback(data, q64).view(T, HKV, HQ // HKV, HD)
        o128 = torch.zeros((T, HKV, HQ // HKV, HKV, HD), dtype=o64.dtype, device=o64.device)
        for g in range(HKV):
            o128[:, g, :, g, :] = o64[:, g]
        return o128.reshape(T, 2 * Q_SIZE)
    return _attention_fallback(data, q8)""")

# --- layer: q8 buffer layout from the plan
rep("""        q8 = torch.empty((T, HQ, HD), dtype=FP8, device=dev)""",
    """        h128 = bool(plan.get("h128_s" if cfg["window"] else "h128_f", 0)) and HKV == 2 and HD == 64
        q8 = torch.empty((T, HQ, 2 * HD if h128 else HD), dtype=FP8, device=dev)""")
rep("""mkn=None, pfa_r=0, k1pdl=0, mk1=None, mk2=None)""", """mkn=None, pfa_r=0, k1pdl=0, mk1=None, mk2=None, h128_s=0, h128_f=0)""", 2)
rep("""mk={_fmt_mk(p.get('mk1'))}/{_fmt_mk(p.get('mk2'))}")""",
    """mk={_fmt_mk(p.get('mk1'))}/{_fmt_mk(p.get('mk2'))} h128={p.get('h128_s', 0)}{p.get('h128_f', 0)}")""")
# sweep: h128 on the FA3 (verify) shapes, both layer kinds, first move
rep("""def _alternatives2(b, layer, q_len):
    \"\"\"Round-2 coordinate moves per (bucket, layer kind), most valuable first.\"\"\"
    alts = []""",
    """def _alternatives2(b, layer, q_len):
    \"\"\"Round-2 coordinate moves per (bucket, layer kind), most valuable first.\"\"\"
    alts = []
    if q_len > 1 and _HAS_FA3:
        alts.append(("h128_s" if layer == "sliding" else "h128_f", 1))""")
open(out, "w").write(s)
print("wrote", out)
