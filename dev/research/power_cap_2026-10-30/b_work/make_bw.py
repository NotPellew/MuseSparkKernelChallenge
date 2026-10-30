"""Generate c1b_bw.py = c1b (unitready/cand_push_c1b.py, md5 832a2eae) + a compile-time switch in mbar_wait (b_work only).

OKC_BWAIT = 0  c1b's loop: mbarrier.try_wait.parity without a suspend hint, branch back (unchanged code path)
OKC_BWAIT = 1  try_wait; on failure __nanosleep(ns), ns = 16, 32, 64, then 100 (exponential, capped at 100 ns)
OKC_BWAIT = 2  try_wait.parity with suspendTimeHint OKC_BWHINT ns (default 0x989680 = 10 ms, CUTLASS ClusterBarrier style)
mbar_wait is the only wait primitive of the TMA rings: skinny compute warps (ring full, wsre), the WS helper warp (wsrf), and
wgs_wait (WGS consumers BW_F / BX_F, WGS producers BW_E / BX_E). Nothing else changes; the math is untouched, so outputs
must match c1b's (up to c1b's own float-atomic order).
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SRC = os.path.join(ROOT, "problems", "moe_w4a16", "unitready", "cand_push_c1b.py")
DST = os.path.join(HERE, "c1b_bw.py")
MD5 = "832a2eaefea0f102a92c17009a3010a7"

OLD = '''__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n}\\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#else'''
NEW = '''#ifndef OKC_BWAIT
#define OKC_BWAIT 0  // b_work: 0 = c1b; 1 = try_wait + __nanosleep 16..100 ns (x2, capped); 2 = try_wait + suspendTimeHint
#endif
#ifndef OKC_BWHINT
#define OKC_BWHINT 0x989680
#endif
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#if OKC_BWAIT == 1
  uint32_t ok, ns = 16;
  while (true) {
    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"
                 : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
    if (ok) break;
    __nanosleep(ns);
    ns = ns < 64 ? ns * 2 : 100;
  }
#elif OKC_BWAIT == 2
  asm volatile(
      "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\\n @!p bra WAIT_%=;\\n}\\n"
      ::"r"(smem_u32(bar)), "r"(parity), "r"(OKC_BWHINT) : "memory");
#else
  asm volatile(
      "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n}\\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
#else'''


def gen(default=None):
    raw = open(SRC, "rb").read()
    assert hashlib.md5(raw).hexdigest() == MD5, "c1b changed"
    text = raw.decode("utf-8")
    assert text.count(OLD) == 1, text.count(OLD)
    text = text.replace(OLD, NEW)
    head = "# b_work copy (dev/research/power_cap_2026-10-30/b_work/make_bw.py): c1b + OKC_BWAIT switch in mbar_wait. Not a candidate.\n"
    assert text.startswith("# okc: problem=muse_moe_w4a16\n")
    if default is None:  # the local study file (switch default 0)
        text = text.replace("# okc: problem=muse_moe_w4a16\n", "# (b_work copy, not a submission)\n" + head, 1)
        dst = DST
    else:  # box A/B files: the switch defaults to `default`, own load_inline prefix (no torch_ext cache sharing with c1b)
        head = head.replace("OKC_BWAIT switch", f"OKC_BWAIT default {default}")
        text = text.replace("# okc: problem=muse_moe_w4a16\n", "# okc: problem=muse_moe_w4a16\n" + head, 1)
        a = "#define OKC_BWAIT 0  // b_work"
        assert text.count(a) == 1
        text = text.replace(a, f"#define OKC_BWAIT {default}  // b_work")
        n0 = 'name=f"okc_moe_w4a16_c1b_{tag}_sm{arch}"'
        assert text.count(n0) == 1
        text = text.replace(n0, f'name=f"okc_moe_w4a16_c1bbw{default}_{{tag}}_sm{{arch}}"')
        dst = os.path.join(HERE, f"c1b_bw{default}.py")
    open(dst, "w", encoding="utf-8").write(text)
    print("wrote", dst, hashlib.md5(text.encode()).hexdigest())


def main():
    gen()
    gen(1)
    gen(2)


if __name__ == "__main__":
    main()
