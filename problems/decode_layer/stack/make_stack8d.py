"""stack8d = stack/cand_stack8b.py (f26366b8, read only, md5-checked) + the fixes for the 29d5090c35d64521 submit failure
(the judge's prepare turned O1 off: "[o1] check T=1 ls=0 sc=0.02: rel out 5.41e-03, s2 5.18e-03: O1 off"; the O1-off path,
never gated, then failed a timing recheck at verify 1 full, rep 17):
  D1 rw8 only when O1 is on (o1f): with O1 off the fused kernel's router epilogue is v2bw4's consumer finalization +
     barrier-2 verdict again (the 8-token instance, where o1f is a compile-time false, loses the rw8 code entirely).
  D2 the O1 prepare check's tolerances derived from the judge's own bounds, with margin (no coin flip on the measured
     5.1-5.4e-3 natural difference):
     - out (hidden):       rel L2 < 2.0e-2   (the judge's hidden bound is >= 0.070 on every gate case: >= 3.5x margin;
                                             natural O1-vs-reference difference 5.4e-3: 3.7x headroom)
     - s2 as the judge measures it, the update s2 - a1 a2 s (KernelLab P3 b; the judge compares stream - carried with
       carried = alpha1 * alpha2 * stream, reference.py:653; a2 s1 instead would also remove the attention branch and leave
       ~0 when the MoE output is 0 — 0616's T=1 ls=96 case):
                           rel L2 < 2.5e-2   (the judge's update bound is >= 0.11: >= 4.4x margin)
     - O1's route weights vs the fp64 judge weights at the selected experts (KernelLab P3 a): max abs < 2e-3
       (weights sum to 1; a wrong expert or score shows as >= 1e-2)
     The routing predicates and every-token comparison of stack8b stay.
  D3 prepare prints the path the run will take: [path] T <= 8: O1 ON|OFF (at T ...), RR ON|OFF, router epilogue rw8|v2bw4
     (rw8 on the agent-attention path; the FA3 fallback runs O1 off with the consumer epilogue).
  D4 (Kimi F2) one predicate: _np_o1_static is shared by _np_o1_use and the [path] line; every call records the epilogue it
     took in state["np_last_path"] (the soaks print the captured graph's path).
Extension name rw8e_ (bf16_proj); MoE builds are stack8b's (_ur_s8b_). usage: python3 problems/decode_layer/stack/make_stack8d.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
s = (HERE / "cand_stack8b.py").read_text()
if hashlib.md5(s.encode()).hexdigest() != "f26366b89f5a7f2e604d225025dbbff8":
    sys.exit("cand_stack8b.py is not the base this generator was written for")
OUT = HERE / "cand_stack8d.py"


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:140]!r}")
    s = s.replace(old, new)


# D1
sub("      if (M <= 8) {   // NotPellew rw8: the routing warps' router epilogue only up to 8 tokens",
    "      if (o1f) {   // NotPellew rw8 (stack8d): the routing warps' router epilogue only with O1 on (<= 8 tokens)")
sub("    if (MT == 1 && M <= 8) {   // NotPellew rw8", "    if (MT == 1 && o1f) {   // NotPellew rw8 (stack8d: only with O1 on)")
sub("      } else {   // rw8: 9..16 tokens as before (the consumers finalize, verdict on named barrier 2)",
    "      } else {   // rw8: O1 off or 9..16 tokens: as v2bw4 (the consumers finalize, verdict on named barrier 2)")
sub("    if constexpr (MT == 1) {   // rw8: 9..16 tokens: hand the verdict to the routing warps (no wait), as before",
    "    if constexpr (MT == 1) {   // rw8: O1 off or 9..16 tokens: hand the verdict to the routing warps (no wait), as v2bw4")

# D2: judge-derived tolerances, the update metric, the weights check
sub("""    wg = st["gate1"].double() / 0.3
    b1 = torch.sigmoid(wg)
    a1 = torch.sqrt(torch.clamp(torch.sigmoid(-wg) * (1.0 + b1), min=1e-3))
    worst, used, chg, ntok = 0.0, [], 0, 0""", """    wg = st["gate1"].double() / 0.3
    b1 = torch.sigmoid(wg)
    a1 = torch.sqrt(torch.clamp(torch.sigmoid(-wg) * (1.0 + b1), min=1e-3))
    wg2 = st["gate2"].double() / 0.3   # (stack8d) the FFN residual gate: the judge's carried stream is a1 * a2 * s
    a2 = torch.sqrt(torch.clamp(torch.sigmoid(-wg2) * (1.0 + torch.sigmoid(wg2)), min=1e-3))
    worst, worst_w, used, chg, ntok = 0.0, 0.0, [], 0, 0""")
sub("""                    e1 = float((new[0].float() - ref[0].float()).norm() / ref[0].float().norm())
                    e2 = float((new[1] - ref[1]).norm() / ref[1].norm())
                    worst = max(worst, e1, e2)
                    if not (e1 < 2e-2 and e2 < 5e-3):
                        print(f"[o1] check T={T} ls={ls} sc={sc}: rel out {e1:.2e}, s2 {e2:.2e}: O1 off", flush=True)
                        st["o1_ok"] = False
                        return""", """                    # (stack8d) tolerances from the judge's bounds (hidden >= 0.070, update >= 0.11 on every gate case)
                    e1 = float((new[0].float() - ref[0].float()).norm() / ref[0].float().norm())
                    carried = (a1 * a2 * data["stream"].double()).float()   # the judge's carried stream (reference.py:653)
                    e2 = float((new[1] - ref[1]).norm() / (ref[1] - carried).norm())   # the update, as the judge measures
                    sc_ = torch.sigmoid((h @ rw.T) * 0.1767766952966369).gather(1, new[2].long())
                    ew = float((nwts.double() - sc_ / (sc_.sum(-1, keepdim=True) + 1e-15)).abs().max())
                    worst = max(worst, e1, e2)
                    worst_w = max(worst_w, ew)
                    if not (e1 < 2.0e-2 and e2 < 2.5e-2 and ew < 2e-3):
                        print(f"[o1] check T={T} ls={ls} sc={sc}: rel out {e1:.2e} (< 2.0e-2), update {e2:.2e} (< 2.5e-2), "
                              f"weights {ew:.1e} (< 2e-3): O1 off", flush=True)
                        st["o1_ok"] = False
                        return""")
sub("""    print(f"[o1] O1 on (_boundary1 deleted at T <= 8), every token checked, worst rel {worst:.1e}, top-8 set vs fp64 "
          f"changed on {chg}/{ntok} tokens (all within the reference routing rules)", flush=True)""",
    """    print(f"[o1] O1 on (_boundary1 deleted at T <= 8), every token checked, worst rel {worst:.1e} (out < 2.0e-2, update "
          f"< 2.5e-2), weights {worst_w:.1e} (< 2e-3), top-8 set vs fp64 changed on {chg}/{ntok} tokens (all within the "
          f"reference routing rules)", flush=True)""")
# D3 the path the run will take, stated in prepare's log (KernelLab 29za (4): the check log must show the submit's path)
sub("""        _np_o1_check(st)    # NotPellew o1
        _np_ph("o1 check")""", """        _np_o1_check(st)    # NotPellew o1
        _np_ph("o1 check")
    o1t_ = [t for t in range(1, 9) if _np_o1_static(st, t)]   # NotPellew stack8d (Kimi F2): the same predicate as _np_o1_use
    print(f"[path] T <= 8: O1 {'ON' if o1t_ else 'OFF'}{(' at T ' + str(o1t_)) if o1t_ else ''}, RR {'ON' if st.get('np_rr_ok') else 'OFF'}, "
          f"router epilogue {'rw8 (routing warps, with O1) on the agent-attention path; the FA3 fallback runs O1 off with the v2bw4 consumer epilogue' if o1t_ else 'v2bw4 (consumers)'}; "
          f"T 9..16: RR {'ON' if st.get('np_rr_ok') else 'OFF'}, router epilogue v2bw4 (consumers)", flush=True)   # NotPellew stack8d""")
# D4 (Kimi F2) one predicate: _np_o1_static (prepare-time part) is what _np_o1_use and the [path] line both use; each call
#    records the epilogue it took (state["np_last_path"]; a captured graph replays the path of its capture call)
sub("""def _np_o1_use(state, data, T, v2, gate):
    \"\"\"NotPellew o1 applies: T <= 8, RR on, the decode glue (no gluev2, o_in already normed), the o projection on sk2
    (BF16 out), FP32 stream, BF16 gate / norm weights, prepare's check passed.\"\"\"
    if not NP_O1 or T > 8 or v2 or gate is not None or not state.get("o1_ok") or not _np_rr_use(state, T, v2):
        return False
    st_ = data["stream"]
    if st_.dtype != torch.float32 or not st_.is_contiguous() or tuple(st_.shape) != (T, HIDDEN):
        return False
    mmp_ = state.get("mm_pick", {})""", """def _np_o1_static(state, T):
    \"\"\"NotPellew stack8d: the prepare-time part of _np_o1_use (T <= 8, RR on, prepare's check passed, the o projection on
    sk2); _np_o1_use adds the per-call part (decode glue, no FA3 fallback gate, FP32 stream).\"\"\"
    if not NP_O1 or T > 8 or not state.get("o1_ok") or not _np_rr_use(state, T, False):
        return False
    mmp_ = state.get("mm_pick", {})""")
sub("""    b_ = state["bfp"]
    ch = b_.get("choice", {}).get(("o", T)) or bfp__nearby_choice("o", T, b_) or bfp__static_choice("o", T, b_)
    return ch[0] == "sk2" and "o8h_r88" in b_.get("sk2", {})
""", """    b_ = state["bfp"]
    ch = b_.get("choice", {}).get(("o", T)) or bfp__nearby_choice("o", T, b_) or bfp__static_choice("o", T, b_)
    return ch[0] == "sk2" and "o8h_r88" in b_.get("sk2", {})


def _np_o1_use(state, data, T, v2, gate):
    \"\"\"NotPellew o1 applies: _np_o1_static (prepare-time part) + the decode glue (no gluev2, o_in already normed: the FA3
    fallback passes a gate and runs O1 off) + an FP32 contiguous stream.\"\"\"
    if v2 or gate is not None or not _np_o1_static(state, T):
        return False
    st_ = data["stream"]
    return st_.dtype == torch.float32 and st_.is_contiguous() and tuple(st_.shape) == (T, HIDDEN)
""")
sub("""    state["np_rr_last"] = rr
""", """    state["np_rr_last"] = rr
    state["np_last_path"] = (f"T={T} " + ("O1 + rw8 epilogue" if o1 else ("RR, consumer epilogue" if rr else "no RR")) +
                             (" (FA3 fallback)" if gate is not None else ""))   # NotPellew stack8d: the path this call took
""")
sub('name=f"rw8c_dl_okc_bf16proj_v86y4_{arch}"', 'name=f"rw8e_dl_okc_bf16proj_v86y4_{arch}"')
sub("# Changes by team NotPellew (stack8b = ", "# Changes by team NotPellew (stack8d = stack8b + rw8 only with O1 on + judge-derived O1 check tolerances "
    "(problems/decode_layer/stack/make_stack8d.py); stack8b = ")
OUT.write_text(s)
print(f"wrote {OUT} {len(s.encode())} bytes md5 {hashlib.md5(s.encode()).hexdigest()}")
