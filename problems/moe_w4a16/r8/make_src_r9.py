"""moe_cuda_src_r9.py = moe_cuda_src_r8x.py (r7 x-prefetch ring + r8 K3 fix + unrolled <=2-stage cp.async ring) with the
x prefetch depth XD as an explicit per-variant choice, encoded in the dss template slot: DSSE = dss + 64 * xsel,
xsel 0 = r7's rule (cp.async ring: 2 or 4, register ring: 1), 1 -> XD 2, 2 -> XD 4, 3 -> XD 1.
Variants with xsel 0 are byte-identical to r8x."""
import sys
src = open(sys.argv[1]).read()
def sub(old, new, n=1):
    global src
    assert src.count(old) == n, (old, src.count(old))
    src = src.replace(old, new)
sub("""  constexpr bool CPA = DSSE >= 16;
  constexpr int DSS = CPA ? DSSE - 16 : DSSE;
  static_assert(DSS >= 1 && NSS % DSS == 0, "DSS must divide NSS");
  extern __shared__ __align__(16) unsigned char smem[];
  griddep_launch();""", """  constexpr int DSSB = DSSE % 64, XSEL = DSSE / 64;   // r9: DSSE = dss + 64 * xsel (x prefetch depth choice)
  constexpr bool CPA = DSSB >= 16;
  constexpr int DSS = CPA ? DSSB - 16 : DSSB;
  static_assert(DSS >= 1 && NSS % DSS == 0, "DSS must divide NSS");
  extern __shared__ __align__(16) unsigned char smem[];
  griddep_launch();""")
sub("  constexpr int XD = CPA ? (NT8 == 1 ? (MINB >= 3 ? 2 : 4) : 2) : 1;   // deeper x prefetch where the CPA ring freed registers",
    "  constexpr int XD = XSEL == 1 ? 2 : XSEL == 2 ? 4 : XSEL == 3 ? 1\n"
    "                   : (CPA ? (NT8 == 1 ? (MINB >= 3 ? 2 : 4) : 2) : 1);   // r7 rule unless the variant picks XD")
sub("  if (v.dss >= 16) b = ((b + 15) & ~(size_t)15) + (size_t)v.nw * (v.dss - 16) * v.rb * CPA_SLOT;   // cp.async ring",
    "  if (v.dss %% 64 >= 16) b = ((b + 15) & ~(size_t)15) + (size_t)v.nw * (v.dss %% 64 - 16) * v.rb * CPA_SLOT;   // cp.async ring")  # HOST_TMPL is %-formatted
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2])
