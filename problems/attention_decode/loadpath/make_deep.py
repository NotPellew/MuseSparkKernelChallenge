#!/usr/bin/env python3
"""Generate the research-only full-kernel load-path lab; never edits hard3."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "fullq8" / "lab_fq8.py"
BASE_MD5 = "3459a0d620293b30a392b22c74a85eaa"


def sub(s, old, new, count=1):
    n = s.count(old)
    if n != count:
        raise SystemExit(f"anchor found {n}x (want {count}): {old[:100]!r}")
    return s.replace(old, new)


def lab_source():
    s = BASE.read_text()
    if hashlib.md5(s.encode()).hexdigest() != BASE_MD5:
        raise SystemExit("fullq8 lab md5 changed")
    s = sub(s, 'name=f"okc_attn_fq8lab{tag}_{arch}"', 'name=f"okc_attn_lpload{tag}_{arch}"')
    s = sub(s, "#ifndef FQ_PFD\n#define FQ_PFD 1\n#endif\n",
            "#ifndef FQ_PFD\n#define FQ_PFD 1\n#endif\n"
            "#ifndef LP_PROF\n#define LP_PROF 0\n#endif\n"
            "#ifndef LP_NORED\n#define LP_NORED 0\n#endif\n"
            "#ifndef LP_NOFIN\n#define LP_NOFIN 0\n#endif\n")
    s = sub(s, "  if (do_red) {   // (one branch, not one per row: the post-loop merge runs straight-line from a cold cache)",
            "  if (do_red && !(LP_NORED && FLAT && L == 8)) {   // LP_NORED: timing-only ablation")
    s = sub(s, "// Flat grids whose CTAs are all resident: once every CTA has merged all its segments (grid-wide count),",
            "#define LP_MARK(k) do { if (LP_PROF && p.dbg && threadIdx.x == 0) { \\\n"
            "    const int lp_c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z); \\\n"
            "    p.dbg[131072 + lp_c * 8 + (k)] = gtime(); } } while (0)\n\n"
            "// Flat grids whose CTAs are all resident: once every CTA has merged all its segments (grid-wide count),")
    s = sub(s, "__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {\n  const int tid = threadIdx.x;\n  pdl_wait();",
            "__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {\n  const int tid = threadIdx.x;\n"
            "  if constexpr (L == 8) { if (LP_NOFIN) return; }   // timing-only ablation\n"
            "  LP_MARK(0);\n  pdl_wait();")
    s = sub(s, "  csync<WS, NT>();\n  const int pairs = p.Hkv >> 1;\n  const int rows = p.B * pairs * L * 16;",
            "  csync<WS, NT>();\n  LP_MARK(1);\n  const int pairs = p.Hkv >> 1;\n  const int rows = p.B * pairs * L * 16;")
    s = sub(s, "  if (!OKC_SENSE && !PAR) {\n    csync<WS, NT>();",
            "  LP_MARK(2);\n  if (!OKC_SENSE && !PAR) {\n    csync<WS, NT>();")
    s = sub(s, "  }\n}\n\ntemplate <int L, bool FLAT, int MODE = 0>\n__global__ void __launch_bounds__",
            "  }\n  LP_MARK(3);\n}\n\ntemplate <int L, bool FLAT, int MODE = 0>\n__global__ void __launch_bounds__")
    return s


if __name__ == "__main__":
    src = lab_source()
    out = HERE / "deep_lab.py"
    out.write_text(src)
    print(out, hashlib.md5(src.encode()).hexdigest())
