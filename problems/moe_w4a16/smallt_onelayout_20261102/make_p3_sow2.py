"""keell/cand_keell_p3_sow2.py = keell/cand_keell_p3_sow.py (e3c3e1ff) + separable exact-once patches. Deterministic.

  D      SOW only at T <= 3 (judge d311b8ff / ce05f414; cost-model crossover about T = 4)
  iii-a  bfp sk2 launcher passes the output's row stride (out.stride(0)) as the kernel's N argument. Inside the stock
         sk2 kernel N is used only as the output row stride (`out + tt * N + cta * R + row`); the grid still comes from the
         logical N. Every existing caller passes a contiguous [M, N] output, so their kernel argument is unchanged.
  iii-b  prepare (appended wrapper): one persistent per-layer [8, 8192] BF16 "gathered unpooler output" buffer, zeroed
         once. It models the identity all-gather's output (columns >= 1024 = the other ranks; serving fills them).
  iii-c  T <= 8, unpooler on the bfp sk2 kernel: the sliced unpooler writes its 1024 columns straight into columns
         [0, 1024) of that buffer (row stride 8192) and boundary-2 reads the full 8192-wide buffer exactly as it reads the
         F.pad tensor today (same kernel, same arguments, S = 1, nu = 8192). Nothing else writes the buffer. Any other
         case (another unpooler kernel choice) keeps the original dense + F.pad path.
  A1..A7 decode attention (ATT7): BF16 round trips in pairs, __floats2bfloat162_rn (F2FP) instead of one
         __float2bfloat16_rn per value (F2F.BF16.F32, XU pipe); same RN-even values. A2 / A3 / A4 also round after RoPE
         only when RoPE ran (otherwise the value is already B(x), and B(B(x)) = B(x)). The rmsnorm sums keep their order.
  S1, S2 SOW v2 (sow_v2_patches.py): two-group unit order at M <= 4, paired BF16 in the helper epilogue.

Usage: python3 -I make_p3_sow2.py [--skip A5,S1] [--out NAME]
"""
import argparse
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
DEC = HERE.parents[1] / "decode_layer" / "pubbase_20261102" / "keell"
BASE = DEC / "cand_keell_p3_sow.py"
BASE_MD5 = "e3c3e1ffe4c1778370b986074bd67ca1"
sys.path.insert(0, str(HERE))
import sow_v2_patches  # noqa: E402

P = {}  # name -> list of (old, new, expected_count)

P["D"] = [("SOW_MAX_T = 8\n", "SOW_MAX_T = 3\n", 1)]

P["iii-a"] = [
    ("    OutT* op = reinterpret_cast<OutT*>(out.data_ptr());\n",
     "    OutT* op = reinterpret_cast<OutT*>(out.data_ptr());\n"
     "    // the kernel's N argument is only its output row stride (out + tt * N + ...); the grid uses the logical N\n"
     "    const int ldo = out.dim() == 2 ? (int)out.stride(0) : N;\n"
     "    TORCH_CHECK(out.stride(-1) == 1 && ldo >= N, \"sk2: output rows must be contiguous\");\n", 1),
    ("M, N, K, (int)dg, dbg,", "M, ldo, K, (int)dg, dbg,", 2),
]

P["iii-c"] = [
    ("    wu = state[\"unpool_slice\"] if T <= 8 else state[\"unpool\"]\n"
     "    P, S = dense(m, wu, T, state, \"un\")\n"
     "    nu = wu.shape[0]\n"
     "    if T <= 8:\n"
     "        # Identity all-gather stand-in, exactly as baseline F.pad: serving fills\n"
     "        # the other ranks' columns here. No boundary-2 work precedes this point.\n"
     "        P = F.pad(P, (0, HIDDEN - nu))\n"
     "        nu = HIDDEN\n",
     "    wu = state[\"unpool_slice\"] if T <= 8 else state[\"unpool\"]\n"
     "    P = _np_gather_unpool(m, wu, T, state) if T <= 8 else None\n"
     "    if P is not None:\n"
     "        # [1, T, 8192] all-gather output: this rank's 1024 columns written in place by the unpooler, the other\n"
     "        # ranks' columns from the all-gather (identity here: zero). Boundary 2 reads all 8192 columns as before.\n"
     "        S, nu = 1, HIDDEN\n"
     "    else:\n"
     "        P, S = dense(m, wu, T, state, \"un\")\n"
     "        nu = wu.shape[0]\n"
     "        if T <= 8:\n"
     "            # Identity all-gather stand-in, exactly as baseline F.pad: serving fills\n"
     "            # the other ranks' columns here. No boundary-2 work precedes this point.\n"
     "            P = F.pad(P, (0, HIDDEN - nu))\n"
     "            nu = HIDDEN\n", 1),
]

IIIB_TAIL = '''


# ---- NotPellew iii-b (make_p3_sow2.py): the layer's persistent all-gather output for the T <= 8 unpooler ----
_NP_GATHER_T = 8


def _np_gather_unpool(m, wu, T, state):
    """T <= 8: the sliced unpooler (this rank's 1024 columns) on the bfp sk2 kernel, written into columns [0, 1024) of
    the layer's persistent [8, 8192] BF16 all-gather output. Columns 1024.. are the other ranks' (zero under the
    identity all-gather, filled by the real all-gather in serving); nothing here writes them. Same GEMM, weights and
    arguments as dense(m, wu, T, state, "un"). Returns [1, T, 8192], or None to keep the original path."""
    G = state.get("np_gather")
    bst = state.get("bfp")
    if G is None or bst is None or T > _NP_GATHER_T or wu.shape[0] != 1024 or T > BFP_MAX_T:
        return None
    if state.get("mm_pick", {}).get((T, "un"), False) != "bfp":
        return None
    layer = _BFP_LAYER["un"]
    choice = bst.get("choice", {}).get((layer, T)) or bfp__nearby_choice(layer, T, bst) or bfp__static_choice(layer, T, bst)
    if not choice or choice[0] != "sk2" or bfp__sk2_name(layer, T) not in bst.get("sk2", {}):
        return None
    _bfp_pdl(T, "un")
    ci, wstream, tab, pmax, b4, n_rows = bst["sk2"][bfp__sk2_name(layer, T)]
    ext = bfp__get_ext()
    ext.sk2_set_pdl(bfp_SK2_PDL)
    ext.sk2(wstream, m, G[:T, :1024], tab, pmax, b4, T, 1024, wu.shape[1], ci, bfp__sk2_tokr(T), 0, bst["dummy"])
    return G[:T].view(1, T, HIDDEN)


_np_gather_parent_prepare = prepare


def prepare(weights):
    st = _np_gather_parent_prepare(weights)
    st["np_gather"] = torch.zeros((_NP_GATHER_T, HIDDEN), dtype=torch.bfloat16, device=weights["unpooler"].device)
    torch.cuda.synchronize()
    return st
'''

P["A1"] = [
    ("__device__ __forceinline__ float bf16r(float x) {\n  return __bfloat162float(__float2bfloat16_rn(x));\n}\n",
     "__device__ __forceinline__ float bf16r(float x) {\n  return __bfloat162float(__float2bfloat16_rn(x));\n}\n"
     "// B(a), B(b) as one cvt.rn.bf16x2.f32 (F2FP) instead of two cvt.rn.bf16.f32 (F2F.BF16.F32, XU pipe): same values\n"
     "__device__ __forceinline__ void bf16r2(float& a, float& b) {\n"
     "  const float2 r = __bfloat1622float2(__floats2bfloat162_rn(a, b));\n"
     "  a = r.x;\n"
     "  b = r.y;\n"
     "}\n", 1),
]

P["A2"] = [  # q_len-8 sm_90 Q pass (16 values per thread)
    ("#pragma unroll\n"
     "      for (int e = 0; e < 16; ++e) x[e] = bf16r(x[e] * r);\n"
     "      if (p.rope) {\n"
     "#pragma unroll\n"
     "        for (int e = 0; e < 8; ++e) {\n"
     "          const int i = q4 * 8 + e;\n"
     "          const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];\n"
     "          const float a0 = x[2 * e], a1 = x[2 * e + 1];\n"
     "          x[2 * e] = a0 * c - a1 * sn;\n"
     "          x[2 * e + 1] = a0 * sn + a1 * c;\n"
     "        }\n"
     "      }\n"
     "      for (int e = 0; e < 16; ++e) x[e] = bf16r(x[e]);\n",
     "#pragma unroll\n"
     "      for (int e = 0; e < 16; ++e) x[e] *= r;\n"
     "#pragma unroll\n"
     "      for (int e = 0; e < 8; ++e) bf16r2(x[2 * e], x[2 * e + 1]);\n"
     "      if (p.rope) {\n"
     "#pragma unroll\n"
     "        for (int e = 0; e < 8; ++e) {\n"
     "          const int i = q4 * 8 + e;\n"
     "          const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];\n"
     "          const float a0 = x[2 * e], a1 = x[2 * e + 1];\n"
     "          x[2 * e] = a0 * c - a1 * sn;\n"
     "          x[2 * e + 1] = a0 * sn + a1 * c;\n"
     "        }\n"
     "#pragma unroll\n"
     "        for (int e = 0; e < 8; ++e) bf16r2(x[2 * e], x[2 * e + 1]);   // (no RoPE: x is already B(x))\n"
     "      }\n", 1),
]

P["A3"] = [  # generic Q pass (8 values per thread: q_len 1, QDIR)
    ("#pragma unroll\n"
     "    for (int e = 0; e < 8; ++e) x[e] = bf16r(x[e] * r);\n"
     "    if (p.rope) {\n"
     "#pragma unroll\n"
     "      for (int e = 0; e < 4; ++e) {\n"
     "        const int i = partL * 4 + e;\n"
     "        const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];\n"
     "        const float a0 = x[2 * e], a1 = x[2 * e + 1];\n"
     "        x[2 * e] = a0 * c - a1 * sn;\n"
     "        x[2 * e + 1] = a0 * sn + a1 * c;\n"
     "      }\n"
     "    }\n"
     "    for (int e = 0; e < 8; ++e) x[e] = bf16r(x[e]);\n",
     "#pragma unroll\n"
     "    for (int e = 0; e < 8; ++e) x[e] *= r;\n"
     "#pragma unroll\n"
     "    for (int e = 0; e < 4; ++e) bf16r2(x[2 * e], x[2 * e + 1]);\n"
     "    if (p.rope) {\n"
     "#pragma unroll\n"
     "      for (int e = 0; e < 4; ++e) {\n"
     "        const int i = partL * 4 + e;\n"
     "        const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];\n"
     "        const float a0 = x[2 * e], a1 = x[2 * e + 1];\n"
     "        x[2 * e] = a0 * c - a1 * sn;\n"
     "        x[2 * e + 1] = a0 * sn + a1 * c;\n"
     "      }\n"
     "#pragma unroll\n"
     "      for (int e = 0; e < 4; ++e) bf16r2(x[2 * e], x[2 * e + 1]);   // (no RoPE: x is already B(x))\n"
     "    }\n", 1),
]

P["A4"] = [  # new-K pass (8 values per thread; V rows keep their path)
    ("#pragma unroll\n"
     "        for (int e = 0; e < 8; ++e) x[e] = bf16r(x[e] * r);\n"
     "        if (p.rope && live) {\n"
     "#pragma unroll\n"
     "          for (int e = 0; e < 4; ++e) {\n"
     "            const int i = partL * 4 + e;\n"
     "            const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];\n"
     "            const float a0 = x[2 * e], a1 = x[2 * e + 1];\n"
     "            x[2 * e] = a0 * c - a1 * sn;\n"
     "            x[2 * e + 1] = a0 * sn + a1 * c;\n"
     "          }\n"
     "        }\n"
     "        for (int e = 0; e < 8; ++e) x[e] = bf16r(x[e]);\n",
     "#pragma unroll\n"
     "        for (int e = 0; e < 8; ++e) x[e] *= r;\n"
     "#pragma unroll\n"
     "        for (int e = 0; e < 4; ++e) bf16r2(x[2 * e], x[2 * e + 1]);\n"
     "        if (p.rope && live) {\n"
     "#pragma unroll\n"
     "          for (int e = 0; e < 4; ++e) {\n"
     "            const int i = partL * 4 + e;\n"
     "            const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];\n"
     "            const float a0 = x[2 * e], a1 = x[2 * e + 1];\n"
     "            x[2 * e] = a0 * c - a1 * sn;\n"
     "            x[2 * e + 1] = a0 * sn + a1 * c;\n"
     "          }\n"
     "#pragma unroll\n"
     "          for (int e = 0; e < 4; ++e) bf16r2(x[2 * e], x[2 * e + 1]);   // (no RoPE or a dead row: x is already B(x))\n"
     "        }\n", 1),
]

P["A5"] = [  # finalize, 4 values per thread
    ("      float y[4] = {bf16r(a.x * inv), bf16r(a.y * inv), bf16r(a.z * inv), bf16r(a.w * inv)};\n",
     "      float y[4] = {a.x * inv, a.y * inv, a.z * inv, a.w * inv};\n"
     "      bf16r2(y[0], y[1]);\n"
     "      bf16r2(y[2], y[3]);\n", 1),
]

P["A6"] = [  # finalize, 8 values per thread (two float4)
    ("      float y[8] = {bf16r(xa[u].x * inv), bf16r(xa[u].y * inv), bf16r(xa[u].z * inv), bf16r(xa[u].w * inv),\n"
     "                    bf16r(xb[u].x * inv), bf16r(xb[u].y * inv), bf16r(xb[u].z * inv), bf16r(xb[u].w * inv)};\n",
     "      float y[8] = {xa[u].x * inv, xa[u].y * inv, xa[u].z * inv, xa[u].w * inv,\n"
     "                    xb[u].x * inv, xb[u].y * inv, xb[u].z * inv, xb[u].w * inv};\n"
     "#pragma unroll\n"
     "      for (int e = 0; e < 4; ++e) bf16r2(y[2 * e], y[2 * e + 1]);\n", 1),
]

P["A7"] = [  # finalize loops (8 values; the sum of squares keeps its order e = 0..7)
    ("#pragma unroll\n      for (int e = 0; e < 8; ++e) { y[e] = bf16r(y[e] * inv); ss += y[e] * y[e]; }\n",
     "#pragma unroll\n      for (int e = 0; e < 8; ++e) y[e] *= inv;\n"
     "#pragma unroll\n      for (int e = 0; e < 4; ++e) bf16r2(y[2 * e], y[2 * e + 1]);\n"
     "#pragma unroll\n      for (int e = 0; e < 8; ++e) ss += y[e] * y[e];\n", 2),
    ("#pragma unroll\n    for (int e = 0; e < 8; ++e) { y[e] = bf16r(y[e] * inv); ss += y[e] * y[e]; }\n",
     "#pragma unroll\n    for (int e = 0; e < 8; ++e) y[e] *= inv;\n"
     "#pragma unroll\n    for (int e = 0; e < 4; ++e) bf16r2(y[2 * e], y[2 * e + 1]);\n"
     "#pragma unroll\n    for (int e = 0; e < 8; ++e) ss += y[e] * y[e];\n", 1),
]

for _name in ("S1", "S2"):
    P[_name] = [(old, new, 1) for old, new in sow_v2_patches.PATCHES[_name]]

ORDER = ["D", "iii-a", "iii-c", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "S1", "S2"]   # iii-b is the appended tail
HEADER = [
    "NotPellew p3_sow2 (generator problems/moe_w4a16/smallt_onelayout_20261102/make_p3_sow2.py, 2026-11-02): parent",
    "keell/cand_keell_p3_sow.py (md5 e3c3e1ff) + exact-once patches {applied}: D SOW only at T <= 3;",
    "iii zero-tail all-gather buffer written in place by the T <= 8 unpooler (no F.pad launches; boundary 2 reads all",
    "8192 columns as before); A1-A7 paired BF16 round trips in the decode attention (same values); S1 / S2 SOW v2",
    "(two-group order at M <= 4, paired BF16 in its epilogue). Details: that generator's docstring.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", default="")
    ap.add_argument("--out", default="cand_keell_p3_sow2.py")
    args = ap.parse_args()
    skip = {s for s in args.skip.split(",") if s}
    bad = skip - set(ORDER) - {"iii-b"}
    if bad:
        sys.exit(f"unknown patch names {bad}")
    if ("iii-c" in skip) != ("iii-b" in skip):
        sys.exit("iii-b and iii-c go together")
    if "A1" in skip and skip.isdisjoint({"A2", "A3", "A4", "A5", "A6", "A7"}) is False:
        pass
    if "A1" in skip and not {"A2", "A3", "A4", "A5", "A6", "A7"} <= skip:
        sys.exit("A2-A7 need A1 (bf16r2)")
    raw = BASE.read_bytes()
    if hashlib.md5(raw).hexdigest() != BASE_MD5:
        sys.exit("base md5 mismatch")
    s = raw.decode()
    applied = []
    for name in ORDER:
        if name in skip:
            continue
        for old, new, want in P[name]:
            n = s.count(old)
            if n != want:
                sys.exit(f"patch {name}: anchor matched {n} times (want {want}): {old[:70]!r}")
            s = s.replace(old, new)
        applied.append(name)
    if "iii-b" not in skip:
        s = s.rstrip("\n") + IIIB_TAIL
        applied.insert(applied.index("iii-c") if "iii-c" in applied else len(applied), "iii-b")
    first, rest = s.split("\n", 1)
    assert first == "# okc: problem=muse_decode_layer"
    hdr = "".join("# " + h.format(applied=",".join(applied)) + "\n" for h in HEADER)
    out_text = first + "\n" + hdr + rest
    out = DEC / args.out
    if out.exists() and out.read_text() != out_text:
        sys.exit(f"{out} exists with different content; refusing to overwrite")
    out.write_text(out_text)
    print(out.name, hashlib.md5(out_text.encode()).hexdigest(), len(out_text.encode()), "patches:", ",".join(applied))


if __name__ == "__main__":
    main()
