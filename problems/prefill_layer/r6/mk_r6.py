"""Assemble a round-6 prefill candidate: cand_r4_f4.py + the MoE track's fused kernels (cand_r14_fm.py) as MoE choices
"fu" (all local routes fused) and "hf" (hybrid: hot experts via dequant + quack, cold via the fused kernels).
usage: python mk_r6.py OUT.py --tuned "<python dict literal of TUNED moe overrides>" [--lab] [--fallback "<dict>"]"""
import argparse
import ast
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PF = os.path.dirname(HERE)
MOE = os.path.join(os.path.dirname(PF), "moe_w4a16")

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tuned", default="{}")
ap.add_argument("--fallback", default="{}")
ap.add_argument("--lab", action="store_true")
ap.add_argument("--labfile", default="lab_block.py")
ap.add_argument("--lab753b", default="(520, 240, 180, 110, 70, 45, 30, 14, 9, 7, 5, 4, 3, 2)")
ap.add_argument("--doc", default="")
ap.add_argument("--a8", action="store_true", help="adaptive 64-token tiles (NT8=8 variants, config b1024w8)")
args = ap.parse_args()

base = open(os.path.join(PF, "cand_r4_f4.py")).read()
moe = open(os.path.join(MOE, "cand_r14_fm.py")).read().split("\n")


def grab(start_pat, end_pat):
    s = next(i for i, l in enumerate(moe) if l.startswith(start_pat))
    e = next(i for i in range(s + 1, len(moe)) if moe[i].startswith(end_pat))
    return "\n".join(moe[s:e])


cuda = grab('CUDA_SRC = r"""', "# -------------------------------------------------------------------------------"
            "---------------- python driver")
cuda = (cuda.replace('CUDA_SRC = r"""', '_FX_CUDA = r"""', 1).replace('HOST_TMPL = r"""', '_FX_HOST = r"""', 1)
        .replace('PYBIND = r"""', '_FX_PYBIND = r"""', 1)
        .replace("def build_source(", "def _fx_build_source(", 1)
        .replace("return feats + CUDA_SRC + HOST_TMPL %", "return feats + _FX_CUDA + _FX_HOST %", 1))
assert "CUDA_SRC" not in cuda and "HOST_TMPL" not in cuda.replace("_FX_HOST", "")
if args.a8:  # r6: adaptive width 8 (64 tokens) for experts with > 32 routes on NT8 = 8 variants (NT8 <= 4 unchanged)
    o1 = "    if (adapt) w = min(NTMAX, c <= 8 ? 1 : (c <= 16 ? 2 : 4));"
    n1 = "    if (adapt) w = min(NTMAX, c <= 8 ? 1 : (c <= 16 ? 2 : (c <= 32 ? 4 : 8)));"
    assert cuda.count(o1) == 1
    cuda = cuda.replace(o1, n1)
    o2 = "    } else if (NT8 >= 4 && ti.w == 4) {"
    n2 = ("    } else if (NT8 >= 8 && ti.w == 8) {\n"
          "      task_body<(NT8 >= 8 ? 8 : 1), NT8, NW, KS, RB, DSS, GATED, SFGEN, XCG, SSQ, CPA, XD, XR, U2, LH, PR>"
          "(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc, xring);\n"
          "    } else if (NT8 >= 4 && ti.w == 4) {")
    assert cuda.count(o2) == 1
    cuda = cuda.replace(o2, n2)
rep = grab("# Layout L11", "# -------------------------------------------------------------------------------"
           "-------------- launching")
for a, b in (("_TGT", "_FX_TGT"), ("POS[", "_FX_POS["), ("POS =", "_FX_POS ="), (" in POS ", " in _FX_POS "),
             ("_row_order(", "_fx_row_order("), ("_repack_one(", "_fx_repack_one("), ("def _repack(", "def _fx_repack("),
             ("assert K == HD", "assert K == FX_HD")):
    rep = rep.replace(a, b)
assert re.search(r"\bPOS\b", rep.replace("_FX_POS", "")) is None, "unrenamed POS"
fx = open(os.path.join(HERE, "fx_block.py")).read()
if args.a8:
    o = "    (8, 4, 1, 1, 2050, 2, 0),\n)"
    assert fx.count(o) == 1
    fx = fx.replace(o, "    (8, 4, 1, 1, 2050, 2, 0),\n    (8, 1, 1, 8, 1, 1, 1),\n)")
    o = "    (8, 1, 2, 4, 513, 1, 1),\n)"
    assert fx.count(o) == 1
    fx = fx.replace(o, "    (8, 1, 2, 4, 513, 1, 1),\n    (8, 1, 1, 8, 513, 1, 1),\n)")
    o = '    "f3": '
    assert fx.count(o) == 1
    fx = fx.replace(o, '    "b1024w8": ((8, 1, 1, 8, 1, 1, 1), 1, (8, 1, 1, 8, 513, 1, 1), 1),\n    "f3": ')
block = ("\n# ------------------------------------------------------------------ fused MoE kernels: CUDA source "
         "(verbatim from muse_moe_w4a16 cand_r14_fm.py)\n" + cuda.rstrip() + "\n\n\n" + rep.rstrip() + "\n" + fx)

anchor = "# ------------------------------------------------------------------ the layer"
assert base.count(anchor) == 1
out = base.replace(anchor, block + "\n\n" + anchor, 1)

# dispatch
old = """    if choice[0] == "hy":
        return _moe_hybrid(x, topk_w, lid, state, choice)
    T = x.shape[0]"""
assert out.count(old) == 1
out = out.replace(old, """    if choice[0] == "hy":
        return _moe_hybrid(x, topk_w, lid, state, choice)
    if choice[0] == "fu":
        return _moe_fused(x, topk_w, lid, state, choice)
    if choice[0] == "hf":
        return _moe_hybrid_fx(x, topk_w, lid, state, choice)
    T = x.shape[0]""", 1)

# choice printing
old = """def _fmt_choice(k):
    return k[0] + "".join("/" + _fmt_cfg(x) for x in k[1:3])"""
assert out.count(old) == 1
out = out.replace(old, """def _fmt_choice(k):
    if k[0] in ("fu", "hf"):
        return "/".join(str(x) for x in k)
    return k[0] + "".join("/" + _fmt_cfg(x) for x in k[1:3])""", 1)

# prepare: scratch for hf, fused kernels when any choice (or the LAB) uses them
old = """    if not TUNE and any(k[0] == "moe" and v[0] in ("deq", "gmm", "qk", "hy") for k, v in state["tuned"].items()):"""
assert out.count(old) == 1
out = out.replace(old, """    if not TUNE and (LAB or any(k[0] == "moe" and v[0] in ("deq", "gmm", "qk", "hy", "hf")
                                for k, v in state["tuned"].items())):""", 1)
old = """    if "import_error" in _Q:
        print(f"[prepare] quack unavailable: {_Q['import_error']}", flush=True)
    torch.cuda.synchronize()
    if TUNE:"""
assert out.count(old) == 1
out = out.replace(old, """    if "import_error" in _Q:
        print(f"[prepare] quack unavailable: {_Q['import_error']}", flush=True)
    state["fx_ok"] = False
    if LAB or any(k[0] == "moe" and v[0] in ("fu", "hf") for k, v in list(state["tuned"].items()) + list(FALLBACK.items())):
        t_fx = time.time()
        try:
            _fx_prepare(state, weights)
        except Exception as e:  # noqa: BLE001
            state["fx_ok"] = False
            msg = str(e)
            i = msg.find("error")
            print(f"[fx] unavailable ({type(e).__name__}): {msg[:300]} ... {msg[max(0, i - 200):i + 800]}", flush=True)
        print(f"[fx] prepare {time.time() - t_fx:.1f}s ok={state['fx_ok']}", flush=True)
        torch.cuda.empty_cache()
    torch.cuda.synchronize()
    if TUNE:""", 1)

# validate: a fu/hf choice without working fused kernels is not validated as such
old = """    for key in sorted([k for k in state["tuned"] if k[0] == "moe"], key=str):
        choice = state["tuned"][key]
        if choice == _default_moe(key[1]):
            continue"""
assert out.count(old) == 1
out = out.replace(old, """    for key in sorted([k for k in state["tuned"] if k[0] == "moe"], key=str):
        choice = state["tuned"][key]
        if choice == _default_moe(key[1]):
            continue
        if choice[0] in ("fu", "hf") and not state.get("fx_ok"):
            print(f"[validate] moe T{key[1]} {_fmt_choice(choice)}: fused kernels unavailable", flush=True)
            fb = FALLBACK.get(key)
            if fb is not None and fb[0] not in ("fu", "hf") and _validate_one(state, key, fb, dev, gen):
                state["tuned"][key] = fb
                print(f"[validate] moe T{key[1]} -> FALLBACK {_fmt_choice(fb)}", flush=True)
            else:
                print(f"[validate] moe T{key[1]} -> default", flush=True)
                state["tuned"].pop(key)
            continue""", 1)

# validation: an "hf" choice with a small-T all-fused branch also replays that branch (T=300) in prepare
old = """        res = [r_ for _ in range(VALIDATE_ROUNDS) for r_ in _moe_replay_check(state, choice, key[1], dev, gen)]"""
assert out.count(old) == 1
out = out.replace(old, old + """
        if choice[0] == "hf" and len(choice) > 5 and choice[5] >= 300:
            res += _moe_replay_check(state, choice, 300, dev, gen)""", 1)

# tables
m = re.search(r"^TUNED: dict = (\{.*\})$", out, re.M)
tuned = ast.literal_eval(m.group(1))
tuned.update(ast.literal_eval(args.tuned))
out = out[:m.start()] + "TUNED: dict = " + repr(tuned) + out[m.end():]
m = re.search(r"^FALLBACK: dict = (\{.*?\})\n", out, re.M | re.S)
fb = ast.literal_eval(m.group(1))
fb.update(ast.literal_eval(args.fallback))
out = out[:m.start()] + "FALLBACK: dict = " + repr(fb) + "\n" + out[m.end():]

# LAB
lab = open(os.path.join(HERE, args.labfile)).read().replace("LAB753B", args.lab753b)
if not args.lab:
    lab = "\n\nLAB = False\n"
anchor = "\n\ndef prepare(weights):"
assert out.count(anchor) == 1
out = out.replace(anchor, lab + anchor, 1)
old = """    state["cnt"].zero_()
    torch.cuda.synchronize()
    return state"""
assert out.count(old) == 1
out = out.replace(old, """    if LAB:
        try:
            _lab(state)
        except Exception as e:  # noqa: BLE001
            print(f"LAB failed {type(e).__name__}: {str(e)[:300]}", flush=True)
    state["cnt"].zero_()
    torch.cuda.synchronize()
    return state""", 1)

if args.doc:
    old = "Kept from f1: SGLang Marlin at T=753, "
    assert out.count(old) == 1
    out = out.replace(old, args.doc.rstrip() + "\nKept from f1: SGLang Marlin at T=753 where the table has no entry, ", 1)
open(args.out, "w").write(out)
print("wrote", args.out, len(out.split("\n")), "lines")
