#!/usr/bin/env python3
"""Decode TG / FINPF generator. Both switches default OFF.

Takes any decode base (v2bw4 today; cand_o1.py if O1 wins) and writes a patched
copy. It does not edit the base.

  python3 problems/decode_layer/tg_port/make_tgport.py <base.py> --tg -o <out.py>
  python3 problems/decode_layer/tg_port/make_tgport.py <base.py> --finpf -o <out.py>
  python3 problems/decode_layer/tg_port/make_tgport.py <base.py> --tg --finpf -o <out.py>

--tg     OKC_UR gated two-group phase order in the TINY moe_fused only.
         Hunks are make_ur.make_tg(..., gate=True): c1b's anchors, not a copy of
         cand_push_c1b.py. Only MOE_TINY_DEFINES gains -DOKC_UR=1. The moe
         load_inline name gains _ur_ so the changed CUDA text cannot reuse
         another build's cache entry.
--finpf  Append -DOKC_FINPF=1 to MOE_TINY_DEFINES (no-op when that tuple, or a
         later reassignment, already has it). The module name stays: the TINY
         tag changes, and every other build's source bytes do not.

Decode's NP_WAR_FENCE consumer release is left as it is. hard5's empty
NP_READ_PROXY_FENCE is not imported. A drifted ring_issue body fails closed
instead of pasting make_ur's inlined ws_issue over it.

Regenerate on another base (both switches, or either one):

  python3 problems/decode_layer/tg_port/make_tgport.py \\
    problems/decode_layer/o1_nobarrier/cand_o1.py --tg --finpf \\
    -o problems/decode_layer/tg_port/cand_o1_tgfinpf.py
"""
import argparse
import hashlib
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MAKE_UR = os.path.join(REPO, "problems", "moe_w4a16", "unitready", "make_ur.py")
ONE_MB = 1_000_000

# hard5 and v2bw4 share this body (division address math, same TMA asm).
# make_tg inlines a shift-form copy of that asm into ws_issue. If a base's
# ring_issue is not this text, stop.
RING_ISSUE = """\
template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#else
  for (int i = threadIdx.x; i < UNIT_BYTES / 16; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}"""

MARKER_HDR = "# Rebase hard5. Upstream MoE host plus decode np1b's MoE CUDA, fences kept."
MARKER_NAME = 'name=f"okc_moe_w4a16_v216h5_{tag}_sm{arch}"'
INTRO = (
    "# unitready TG (lab, problems/moe_w4a16/unitready/make_ur.py tg): hard5 + two-group phase order in the WS builds.\n"
    "# Base: rebase/cand_vj_hard5.py md5 b5569bc7. Do not submit from here.\n"
    "# Rebase hard5. Upstream MoE host plus decode np1b's MoE CUDA, fences kept.\n"
    'name=f"okc_moe_w4a16_urtg_{tag}_sm{arch}"\n'
)
DECODE_NAME = 'name=f"np2rrw_dl_okc_moe_w4a16_v216x_{tag}_sm{arch}"'
DECODE_NAME_UR = 'name=f"np2rrw_dl_okc_moe_w4a16_v216x_ur_{tag}_sm{arch}"'
FENCE_KEYS = (
    "NP_READ_PROXY_FENCE",
    "NP_WAR_FENCE(",
    "NP_GLOBAL_PROXY_FENCE(",
    "fence.proxy.async",
)


def load_make_ur():
    spec = importlib.util.spec_from_file_location("make_ur", MAKE_UR)
    mu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mu)
    return mu


def fence_counts(t):
    return {k: t.count(k) for k in FENCE_KEYS}


def moe_cuda(t):
    a = t.index('MOE_CUDA_SRC = r"""')
    b = t.index('MOE_CPP_SRC = r"""')
    return t[a:b]


def append_tiny_flag(t, flag, comment):
    """Append one -D flag to MOE_TINY_DEFINES. No-op if the tuple or a following
    reassignment already contains it. The assignment must be one line."""
    lines = t.split("\n")
    tuple_i = None
    last_i = None
    for i, line in enumerate(lines):
        code = line.split("#", 1)[0]
        if code.startswith("MOE_TINY_DEFINES = ("):
            if tuple_i is not None:
                raise SystemExit("MOE_TINY_DEFINES tuple is assigned more than once")
            if ")" not in code:
                raise SystemExit("MOE_TINY_DEFINES tuple is not one line")
            tuple_i = i
            last_i = i
        elif tuple_i is not None and code.startswith("MOE_TINY_DEFINES = MOE_TINY_DEFINES + ("):
            if i != last_i + 1:
                raise SystemExit("MOE_TINY_DEFINES reassignment is not contiguous")
            last_i = i
    if tuple_i is None:
        raise SystemExit("MOE_TINY_DEFINES tuple not found")
    code_blob = "\n".join(lines[i].split("#", 1)[0] for i in range(tuple_i, last_i + 1))
    if flag in code_blob:
        return t, False
    lines.insert(last_i + 1, f'MOE_TINY_DEFINES = MOE_TINY_DEFINES + ("{flag}",)  # {comment}')
    return "\n".join(lines), True


def apply_tg(t, mu):
    if t.count(RING_ISSUE) != 1:
        raise SystemExit(
            f"ring_issue body is not the known hard5/v2bw4 text (count {t.count(RING_ISSUE)}); "
            "refusing to paste the TG issue site"
        )
    if "#if OKC_UR" in t or "-DOKC_UR" in t:
        raise SystemExit("base already has OKC_UR; refusing to gate TG twice")
    if MARKER_HDR in t or MARKER_NAME in t or DECODE_NAME_UR in t:
        raise SystemExit("base already carries a make_tg marker or the _ur_ moe name")
    if t.count(DECODE_NAME) != 1:
        raise SystemExit(f"decode moe load_inline name count is {t.count(DECODE_NAME)}, want 1")
    # make_tg rewrites two hard5-only strings before the CUDA hunks. Inject them,
    # run the gated hunks, then strip the injected lines. The decode name is unchanged
    # by that pass and is renamed below.
    injected = MARKER_HDR + "\n" + MARKER_NAME + "\n" + t
    out = mu.make_tg(injected, gate=True)
    if not out.startswith(INTRO):
        raise SystemExit("make_tg intro did not land where the injected markers were")
    out = out[len(INTRO):]
    if not out.startswith("# okc: problem=muse_decode_layer\n"):
        raise SystemExit("base lost its okc problem line")
    out = mu.rep(
        out,
        "#define UR_J0(J) (((J) + 1) >> 1)",
        "#define UR_J0(J) (((J) + 1) >> 1)\n"
        "#ifndef OKC_UR\n"
        "#define OKC_UR 0  // tg_port: the TINY build sets -DOKC_UR=1; off keeps this base's WS code\n"
        "#endif",
    )
    out = mu.rep(out, DECODE_NAME, DECODE_NAME_UR)
    out, added = append_tiny_flag(out, "-DOKC_UR=1", "tg_port: two-group phase order in the M <= 4 moe_fused only")
    if not added:
        raise SystemExit("MOE_TINY_DEFINES already had -DOKC_UR=1")
    return out


def stamp(t, base_rel, base_md5, tg, finpf):
    first, rest = t.split("\n", 1)
    if first != "# okc: problem=muse_decode_layer":
        raise SystemExit(f"first line is not a decode okc header: {first!r}")
    note = (
        f"# tg_port problems/decode_layer/tg_port/make_tgport.py "
        f"base={base_rel} md5={base_md5} tg={int(tg)} finpf={int(finpf)}"
    )
    return first + "\n" + note + "\n" + rest


def main(argv):
    ap = argparse.ArgumentParser(description="Emit a decode file with TG and/or TINY FINPF. Both default off.")
    ap.add_argument("base")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--tg", action="store_true", help="OKC_UR gated TG in the TINY moe_fused only")
    ap.add_argument("--finpf", action="store_true", help="add -DOKC_FINPF=1 to MOE_TINY_DEFINES")
    args = ap.parse_args(argv)
    if not args.tg and not args.finpf:
        ap.error("refusing to write: pass --tg and/or --finpf (both default off)")
    base_path = os.path.abspath(args.base)
    out_path = os.path.abspath(args.output)
    if base_path == out_path:
        raise SystemExit("output path is the base path")
    with open(base_path, encoding="utf-8") as fh:
        raw = fh.read()
    base_md5 = hashlib.md5(raw.encode()).hexdigest()
    before = fence_counts(raw)
    cuda_before = moe_cuda(raw)
    mu = load_make_ur()
    t = raw
    if args.tg:
        t = apply_tg(t, mu)
    finpf_added = False
    if args.finpf:
        t, finpf_added = append_tiny_flag(
            t, "-DOKC_FINPF=1", "tg_port: TINY final-item pos/topk_w prefetch before the grid barrier"
        )
    try:
        rel = os.path.relpath(base_path, REPO)
    except ValueError:
        rel = base_path
    t = stamp(t, rel, base_md5, args.tg, args.finpf)
    after = fence_counts(t)
    if after != before:
        raise SystemExit(f"fence counts changed: {before} -> {after}")
    if "NP_READ_PROXY_FENCE" in t and before["NP_READ_PROXY_FENCE"] == 0:
        raise SystemExit("NP_READ_PROXY_FENCE appeared")
    if not args.tg and moe_cuda(t) != cuda_before:
        raise SystemExit("finpf-only emit changed MOE_CUDA_SRC")
    if args.tg and DECODE_NAME_UR not in t:
        raise SystemExit("tg emit did not rename the moe module")
    if not args.tg and DECODE_NAME_UR in t:
        raise SystemExit("finpf-only emit renamed the moe module")
    nbytes = len(t.encode())
    if nbytes >= ONE_MB:
        raise SystemExit(f"output is {nbytes} bytes, limit is {ONE_MB}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(t)
    with open(base_path, encoding="utf-8") as fh:
        still = fh.read()
    if still != raw:
        raise SystemExit("base file changed while emitting")
    digest = hashlib.md5(t.encode()).hexdigest()
    print(
        f"{os.path.relpath(out_path, REPO)} {digest} bytes={nbytes} "
        f"tg={int(args.tg)} finpf={int(args.finpf)} finpf_added={int(finpf_added)} "
        f"base={base_md5} fences={after}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
