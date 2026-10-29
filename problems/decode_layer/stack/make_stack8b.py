"""stack8b = stack/cand_stack_rw8_o1c_tgfinpf.py (stack8, 0dbaf9eb, read only, md5-checked) + the two P2 fixes of Astra's
review (dev/research/review_stack8_astra.md):
  F1 (inherited, MoE CUDA) wgs_split: `((g1 - 1) >> 4) << 4` left-shifted a negative value (C++17 UB) on an empty stage
     range (S.njF + S.njS == 0: e.g. T=385's last one-token chunk with eight non-local routes, still on WGS). Fix: return
     g0 when g1 <= g0, before the arithmetic. Non-empty ranges: the same value as before (g1 >= 1 there). The MoE source
     changes, so the MoE extension names gain _s8b (no cache entry of another source is reused).
     Portable: the same function body appears in the MoE standalone (c1b lineage); FIX_OLD / FIX_NEW below are the pair.
  F2 (O1 prepare check) _np_o1_check: every case now (a) applies ALL of reference.check_routing's predicates to the O1
     ids against fp64 synthetic biased scores (ids in range, no duplicates, selected gap <= 2e-3 (the judge allows 5e-2),
     no mandatory local expert dropped (KEEP_TOL 0.03 margin over the 9th), local route / distinct counts within
     LOCAL_SLACK / DISTINCT_SLACK), and (b) compares EVERY token's out / s2 with the v2bw4 path (O1 off) run with the O1
     path's own ids and weights (a prepare-only routing override in _after_attention, set and cleared inside the check).
     Cost: 2 _after_attention calls per case, as before (O1, then the override run), plus an fp64 h / router per case.
     The [o1] line now reports top-8 SET changes vs the fp64 top-8 (informative).
Extension names: MoE ..._ur_s8b_ (bf16_proj unchanged: rw8c_). usage: python3 problems/decode_layer/stack/make_stack8b.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
BASE = HERE / "cand_stack_rw8_o1c_tgfinpf.py"
s = BASE.read_text()
if hashlib.md5(s.encode()).hexdigest() != "0dbaf9eb25cf4e9f08db95fc457567c3":
    sys.exit("stack8 is not the base this generator was written for")
OUT = HERE / "cand_stack8b.py"


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:140]!r}")
    s = s.replace(old, new)


# ---------------------------------------------------------------------------------- F1: wgs_split (portable pair)
FIX_OLD = """__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage"""
FIX_NEW = """__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  if (g1 <= g0) return g0;   // empty range: no left shift of a negative value (C++17 UB; Astra review stack8 P2-1)
  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage"""
sub(FIX_OLD, FIX_NEW)
sub('name=f"np2rrw_dl_okc_moe_w4a16_v216x_ur_{tag}_sm{arch}"', 'name=f"np2rrw_dl_okc_moe_w4a16_v216x_ur_s8b_{tag}_sm{arch}"')

# ---------------------------------------------------------------------------------- F2a: prepare-only routing override
sub("""    # 5. experts
    if use_ma:""", """    ov_ = state.get("np_route_override")   # NotPellew stack8b: prepare's O1 check only (route with given ids / weights)
    if ov_ is not None:
        ids, wts = ov_[0].clone(), ov_[1].clone()
        lid_ = (ids - data["local_start"].to(ids.dtype) + 256) % 256
        lids = torch.where(lid_ < 32, lid_, torch.full_like(lid_, -1)).to(torch.int32).contiguous()
    if state.get("np_keep_route"):          # NotPellew stack8b: prepare's O1 check only (this call's ids / weights)
        state["np_route_last"] = (ids, wts)
    # 5. experts
    if use_ma:""")

# ---------------------------------------------------------------------------------- F2b: the check
a = s.index("def _np_o1_check(st):")
b = s.index("\ndef _np_rr_use(state, T, v2):")
NEW_CHECK = '''def _np_o1_route_ok(ids, bs, ls):
    """NotPellew stack8b: reference.check_routing's predicates on fp64 biased scores bs [T, 256] (the selected-score gap
    tighter: 2e-3, the judge allows 5e-2). None if acceptable, else the reason."""
    ids = ids.long()
    if int(ids.min()) < 0 or int(ids.max()) >= 256:
        return "expert id out of range"
    r_ = ids.sort(-1).values
    if bool((r_[:, 1:] == r_[:, :-1]).any()):
        return "a token routed to the same expert twice"
    best = bs.topk(8, dim=-1)
    gap = float((best.values[:, -1:] - bs.gather(1, ids)).max())
    if gap > 2e-3:
        return f"selected expert {gap:.2e} below the 8th best (> 2e-3)"
    ninth = bs.topk(9, dim=-1).values[:, -1:]
    kept = (best.indices[:, :, None] == ids[:, None, :]).any(-1)
    loc = (best.indices - ls) % 256 < 32
    lost = loc & ~kept & (best.values - ninth > 0.03)
    if bool(lost.any()):
        return "dropped a local expert more than 0.03 above the 9th best"

    def load(x):
        lx = x[(x - ls) % 256 < 32]
        return int(lx.numel()), int(torch.unique(lx).numel())
    (nr, nd), (rr_, rd_) = load(ids), load(best.indices)
    if nr < rr_ * (1 - 0.08) - 4:
        return f"{nr} local routes where the reference has {rr_}"
    if nd < rd_ * (1 - 0.15) - 2:
        return f"{nd} local experts touched where the reference touches {rd_}"
    return None


def _np_o1_check(st):
    """NotPellew o1 (stack8b): O1 on vs the v2bw4 path (O1 off: RR on, _boundary1) run with the O1 path's OWN ids and
    weights, real weights, random o_in / stream at T 1 / 2 / 3 / 5 / 8, local_start 0 / 96, stream scales 2 / 0.02 / 30.
    Every case: the O1 ids pass all of reference.check_routing's predicates against the fp64 h of the same input; out / s2
    of EVERY token close to the override run; the O1 path taken. O1 off on any miss."""
    st["o1_ok"] = False
    if not NP_O1 or not st.get("np_rr_ok") or st.get("bfp") is None:
        return
    if st["gate1"].dtype != torch.bfloat16 or st["g_preffn"].dtype != torch.bfloat16:
        print("[o1] gate / norm weights not BF16: O1 off", flush=True)
        return
    dev = st["gate1"].device
    g = torch.Generator(device=dev).manual_seed(7719)
    wo = st["o"].double()
    rw = (st["pr"][4096:4352].double() + st["pr"][4352:4608].double())   # the router as hi + lo
    gw = 1.0 + st["g_preffn"].double()
    wg = st["gate1"].double() / 0.3
    b1 = torch.sigmoid(wg)
    a1 = torch.sqrt(torch.clamp(torch.sigmoid(-wg) * (1.0 + b1), min=1e-3))
    worst, used, chg, ntok = 0.0, [], 0, 0
    try:
        for T in (1, 2, 3, 5, 8):
            for ls in (0, 96):
                for sc in (2.0, 0.02, 30.0):
                    o_in = (torch.randn((T, 1024), generator=g, device=dev) * 0.5).to(torch.bfloat16)
                    data = {"stream": torch.randn((T, HIDDEN), generator=g, device=dev) * sc,
                            "local_start": torch.tensor([ls], dtype=torch.int32, device=dev)}
                    st["o1_ok"] = True
                    st["o1_last"] = False
                    st["np_keep_route"] = True
                    new = _after_attention(data, st, o_in, None, T)
                    st["np_keep_route"] = False
                    nids, nwts = (x.clone() for x in st.pop("np_route_last"))
                    torch.cuda.synchronize()
                    if st["o1_last"]:
                        used.append(T)
                    st["o1_ok"] = False   # the reference: v2bw4's path, routed with the O1 path's own ids / weights
                    st["np_route_override"] = (nids, nwts)
                    ref = _after_attention(data, st, o_in, None, T)
                    st.pop("np_route_override", None)
                    torch.cuda.synchronize()
                    a = (o_in.double() @ wo.T).to(torch.bfloat16).double()
                    s1 = a1 * data["stream"].double() + b1 * a / torch.sqrt(a.pow(2).mean(-1, keepdim=True) + 1e-8)
                    h = s1 / torch.sqrt(s1.pow(2).mean(-1, keepdim=True) + 1e-5) * gw
                    bs = torch.sigmoid((h @ rw.T) * 0.1767766952966369) + st["bias"].double()
                    why = _np_o1_route_ok(new[2], bs, ls)
                    if why is not None:
                        print(f"[o1] check T={T} ls={ls} sc={sc}: {why}: O1 off", flush=True)
                        st["o1_ok"] = False
                        return
                    ntok += T
                    chg += int((new[2].long().sort(-1).values != bs.topk(8, -1).indices.sort(-1).values).any(-1).sum())
                    e1 = float((new[0].float() - ref[0].float()).norm() / ref[0].float().norm())
                    e2 = float((new[1] - ref[1]).norm() / ref[1].norm())
                    worst = max(worst, e1, e2)
                    if not (e1 < 2e-2 and e2 < 5e-3):
                        print(f"[o1] check T={T} ls={ls} sc={sc}: rel out {e1:.2e}, s2 {e2:.2e}: O1 off", flush=True)
                        st["o1_ok"] = False
                        return
        if sorted(set(used)) != [1, 2, 3, 5, 8]:
            print(f"[o1] check: the O1 path ran only at {sorted(set(used))}: O1 off", flush=True)
            st["o1_ok"] = False
            return
        st["o1_ok"] = True
    except Exception as ex:  # noqa: BLE001
        st["o1_ok"] = False
        print("[o1] check failed, O1 off:", repr(ex)[:200], flush=True)
        return
    finally:
        st["np_keep_route"] = False
        st.pop("np_route_override", None)
        st.pop("np_route_last", None)
    print(f"[o1] O1 on (_boundary1 deleted at T <= 8), every token checked, worst rel {worst:.1e}, top-8 set vs fp64 "
          f"changed on {chg}/{ntok} tokens (all within the reference routing rules)", flush=True)

'''
s = s[:a] + NEW_CHECK + s[b:]
sub("# Changes by team NotPellew (", "# Changes by team NotPellew (stack8b = stack8 + Astra's P2 fixes: MoE wgs_split empty-range guard, full O1 "
    "prepare check (problems/decode_layer/stack/make_stack8b.py); ")
OUT.write_text(s)
print(f"wrote {OUT} {len(s.encode())} bytes md5 {hashlib.md5(s.encode()).hexdigest()}")
