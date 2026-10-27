"""Round-2 sweep additions on top of a patch_r2m.py output:
- pfa_r: also prefetch the router hi/lo weights (8.4 MB) into L2 during attention (with o + pooler head);
- pfu 0.5 / 0.75 at T > 8 (the full 67 MB unpooler during the experts), pfu_at 2 (during K2).
usage: python patch_r2c.py <in.py> <out.py>"""
import sys

src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:80])
    s = s.replace(old, new)


rep("""            _pf_launch_rows(_pf_rows_args(state["o"], _split_of(plan["o"]), 1.0),
                            _pf_rows_args(state["pooler"], _split_of(plan["pooler"]), frac) if frac > 0 else None,
                            pfl)
""", """            _pf_launch_rows(_pf_rows_args(state["o"], _split_of(plan["o"]), 1.0),
                            _pf_rows_args(state["pooler"], _split_of(plan["pooler"]), frac) if frac > 0 else None,
                            pfl)
            if plan.get("pfa_r", 0):
                rs = _split_of(plan["router"])
                _pf_launch_rows(_pf_rows_args(state["router_hi"], rs, 1.0), _pf_rows_args(state["router_lo"], rs, 1.0),
                                pfl)
""")
rep("""pfu_at=1, pfline=0, mkn=None)""", """pfu_at=1, pfline=0, mkn=None, pfa_r=0)""")
rep("""            f"pfu={p['pfu']}@{p['pfu_at']} pfl={p['pfline']} mkn={_fmt_mkn(p.get('mkn'))}")""",
    """            f"pfu={p['pfu']}@{p['pfu_at']} pfl={p['pfline']} mkn={_fmt_mkn(p.get('mkn'))} pfr={p.get('pfa_r', 0)}")""")
rep("""pfa_s=-1, pfa_f=-1, pfw2=0, pfu=0,
             mkn=None)""", """pfa_s=-1, pfa_f=-1, pfw2=0, pfu=0,
             mkn=None, pfa_r=0)""")
rep("""        alts += [("pfa_s", 0.0), ("pfa_s", 0.25), ("pfa_s", 0.5)]
        if b <= 32:
            alts += [("pfw2", 1.0), ("pfw2", 0.5)]
        alts += [("pfu", 1.0 if b <= 8 else 0.25), ("pfu_at", 2), ("pfline", 1)]
    else:
        if q_len == 1 and b in (16, 32):
            alts.append(("c1_f", False))
        alts += [("pfa_f", 0.0), ("pfa_f", 0.25)]""",
    """        alts += [("pfa_s", 0.0), ("pfa_s", 0.25), ("pfa_s", 0.5), ("pfa_r", 1)]
        if b <= 32:
            alts += [("pfw2", 1.0), ("pfw2", 0.5)]
        alts += [("pfu", 1.0)] if b <= 8 else [("pfu", 0.25), ("pfu", 0.5), ("pfu", 0.75)]
        alts += [("pfu_at", 2), ("pfline", 1)]
    else:
        if q_len == 1 and b in (16, 32):
            alts.append(("c1_f", False))
        alts += [("pfa_f", 0.0), ("pfa_f", 0.25), ("pfa_r", 1)]""")
rep("""                if key == "pfu_at" and not best.get("pfu"):
                    continue""", """                if key == "pfu_at" and not best.get("pfu"):
                    continue
                if key == "pfa_r" and best.get("pfa_s" if layer == "sliding" else "pfa_f", -1) < 0:
                    cand0 = dict(best, **{"pfa_s" if layer == "sliding" else "pfa_f": 0.0})
                    tt, ran, msg = measure(dict(cand0, pfa_r=1))
                    row.append(f"pfa_r:1(+pfa0)=" + (f"{tt:.1f}" if tt is not None else msg))
                    if tt is not None and tt < best_t - 0.3:
                        best, best_t = ran, tt
                    continue""")
rep("""    _row_norm_kernel[(T,)](p, state["w_pre_expert"], xm, RMS_EPS, H=D_EXPERT, USE_PDL=pdl, num_warps=8,
                           launch_pdl=pdl)
    main.wait_stream(side)
""", """    # k1pdl: the routing joins before row_norm, so the first expert GEMM's only upstream node is row_norm and it can
    # be PDL-launched: its in-CTA routing and first weight loads overlap row_norm (it reads x after griddepcontrol.wait).
    k1pdl = bool(plan.get("k1pdl", 0)) and pdl and use_ms
    if k1pdl:
        main.wait_stream(side)
    _row_norm_kernel[(T,)](p, state["w_pre_expert"], xm, RMS_EPS, H=D_EXPERT, USE_PDL=pdl, num_warps=8,
                           launch_pdl=pdl)
    if not k1pdl:
        main.wait_stream(side)
""")
rep("""        mo = _ms_moe(xm, lids, tw, state["ms"], after_k1, choice=mch)""",
    """        mo = _ms_moe(xm, lids, tw, state["ms"], after_k1, choice=mch, k1pdl=k1pdl)""")
rep("""def _ms_fused2(x, ids, topw, state, choice, lstart, lcount, after_k1=None):""",
    """def _ms_fused2(x, ids, topw, state, choice, lstart, lcount, after_k1=None, k1pdl=False):""")
rep("""    _ms_gemm1(state, v1, _ms_grid(v1, bs, c1), ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when)
    if after_k1 is not None:""",
    """    _ms_gemm1(state, v1, _ms_grid(v1, bs, c1), ids, x, inter, lstart, lcount, bool(k1pdl), x1, pf1, pm, ev1, w2kb,
              w2when)
    if after_k1 is not None:""")
rep("""def _ms_moe(xm, lids, tw, st, after_k1=None, choice=None):""",
    """def _ms_moe(xm, lids, tw, st, after_k1=None, choice=None, k1pdl=False):""")
rep("""    return _ms_fused2(xm, lids, tw, st, ch, 0, LOCAL_EXPERTS, after_k1)""",
    """    return _ms_fused2(xm, lids, tw, st, ch, 0, LOCAL_EXPERTS, after_k1, k1pdl)""")
rep("""pfu_at=1, pfline=0, mkn=None, pfa_r=0)""", """pfu_at=1, pfline=0, mkn=None, pfa_r=0, k1pdl=0)""")
rep("""             mkn=None, pfa_r=0)""", """             mkn=None, pfa_r=0, k1pdl=0)""")
rep("""pfr={p.get('pfa_r', 0)}")""", """pfr={p.get('pfa_r', 0)} k1p={p.get('k1pdl', 0)}")""")
rep("""        alts += [("mkn", k) for k in MKN_ALTS]""", """        alts += [("k1pdl", 1)] + [("mkn", k) for k in MKN_ALTS]""")
# per-bucket MS variant alternatives (the MoE track's C3 sweep runner-up per kernel, (k, ctas/SM) in DEFAULTS format)
rep("""        missing = need - set(_ms_VARIANTS)""", """        for ent in _ms_extra_variants():
            need.add(ent)
        missing = need - set(_ms_VARIANTS)""")
rep("""def _ms_setup(weights):""", """# In-layer MS variant alternatives per bucket: (K1 alternatives, K2 alternatives), each ((nw, ks, rb, nt8, dss,
# adapt, minb), ctas/SM) = the MoE track's C3 sweep runner-up (304f643c1aef4ac6) for that kernel.
MS_ALTS = {
    1: ([((8, 2, 1, 1, 2, 0, 2), 2)], [((8, 4, 1, 1, 2, 0, 2), 2)]),
    8: ([((8, 2, 1, 1, 2, 0, 2), 2)], [((8, 4, 1, 1, 2, 0, 2), 2)]),
    16: ([((8, 4, 1, 1, 1, 0, 3), 3)], [((8, 2, 1, 1, 2, 0, 2), 2)]),
    32: ([((8, 1, 1, 1, 2, 0, 2), 2)], [((8, 2, 1, 1, 2, 0, 2), 2)]),
    128: ([((8, 1, 1, 4, 1, 1, 2), 2)], [((8, 1, 1, 1, 2, 0, 2), 2)]),
    256: ([((8, 2, 2, 2, 1, 0, 2), 2)], [((8, 1, 2, 4, 1, 1, 1), 1)]),
}


def _ms_extra_variants():
    \"\"\"Variant tuples the plans may launch beyond the MS table (mk1/mk2 keys; all MS_ALTS when tuning).\"\"\"
    out = set()
    for p in DEFAULT_PLANS.values():
        for key, g in (("mk1", 1), ("mk2", 0)):
            if p.get(key) is not None:
                k = p[key][0]
                out.add((k[0], k[1], k[2], k[3], k[4], g, k[6], 0, k[5]))
    if TUNE:
        for a1, a2 in MS_ALTS.values():
            for alts, g in ((a1, 1), (a2, 0)):
                for k, _ in alts:
                    out.add((k[0], k[1], k[2], k[3], k[4], g, k[6], 0, k[5]))
    return out


def _ms_setup(weights):""")
rep("""        mch = _ms_pick(state["ms"], T)
        if plan.get("mkn") is not None:""", """        mch = _ms_pick(state["ms"], T)
        if plan.get("mk1") is not None:
            k, cps = plan["mk1"]
            mch = (_ms_vid(*k[:5], 1, 0, *k[5:]), cps) + tuple(mch[2:])
        if plan.get("mk2") is not None:
            k, cps = plan["mk2"]
            mch = tuple(mch[:2]) + (_ms_vid(*k[:5], 0, 0, *k[5:]), cps) + tuple(mch[4:])
        if plan.get("mkn") is not None:""")
rep("""mkn=None, pfa_r=0, k1pdl=0)""", """mkn=None, pfa_r=0, k1pdl=0, mk1=None, mk2=None)""", 2)
rep("""k1p={p.get('k1pdl', 0)}")""", """k1p={p.get('k1pdl', 0)} mk={_fmt_mk(p.get('mk1'))}/{_fmt_mk(p.get('mk2'))}")


def _fmt_mk(m):
    return "t" if m is None else "".join(str(v) for v in m[0]) + f"c{m[1]}"
""")
rep("""        alts += [("k1pdl", 1)] + [("mkn", k) for k in MKN_ALTS]""",
    """        alts += [("k1pdl", 1)] + [("mkn", k) for k in MKN_ALTS]
        if b in MS_ALTS:
            alts += [("mk1", a) for a in MS_ALTS[b][0]] + [("mk2", a) for a in MS_ALTS[b][1]]""")
# compact log: short labels for knob tuples; plans printed as diffs against DEFAULT_PLANS (freeze2 applies them)
rep("""                row.append(f"{key}:{val}=" + (f"{tt:.1f}" if tt is not None else msg))""",
    """                lab = _fmt_mkn(val) if key == "mkn" else _fmt_mk(val) if key in ("mk1", "mk2") else val
                row.append(f"{key}:{lab}=" + (f"{tt:.1f}" if tt is not None else msg))""")
rep("""        print("[plans_repr] " + repr({b: {k: v for k, v in p.items() if not k.startswith("_")}
                                      for b, p in sorted(state["plans"].items())}), flush=True)""",
    """        print("[plans_diff] " + repr({b: {k: v for k, v in p.items() if not k.startswith("_")
                                          and DEFAULT_PLANS.get(b, {}).get(k, R2_KEYS.get(k)) != v}
                                      for b, p in sorted(state["plans"].items())}), flush=True)""")
open(out, "w").write(s)
print("wrote", out)
