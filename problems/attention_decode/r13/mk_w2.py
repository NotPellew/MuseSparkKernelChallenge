"""W2 (a): sliding verify B1, WV r4. A second kernel wv_kernel_ptf<DEFER, FUSE> issues the prologue
page-table loads before the FUSE q block. The original wv_kernel is not edited, so its SASS stays the
kernel the current route compiles. Host variant 19 = 3|16 launches wv_kernel_ptf<true, true> only
(one extra instantiation, in the existing WV / M1 module).

Memory model (why the hoist is legal):
- pte() is a global __ldg of p.pt. Its inputs are seq (already loaded), the block's tile range, and
  tid >> 2. None of those are written by the q prologue or by anything after fence.proxy.async.
- fence_async_smem() (fence.proxy.async.shared::cta, memory clobber) stays in the FUSE branch,
  immediately after the Q shared stores, before cp_commit and before issue_row. No shared load or
  store is moved across it. issue_row's cp.async is still the first K/V shared traffic, and it is
  still after that fence.
- The hoisted loads are __ldg, the same op as the original prologue. nvcc sinks a destination load
  past fence.proxy.async when the register would otherwise stay live through RMSNorm+RoPE, because
  that fence does not alias p.pt. A volatile prefetch.global.L2 of the same address has no
  destination, so the __ldg stays at the prefetch. The LDG is then in flight across the prologue
  and stalls only at issue_row. An empty asm volatile("" ::: "memory") after the loads is not a
  proxy fence and does not order shared memory.
- WV9's consumer fence (if (!NOFC) fence_async_smem()) lives in _WV9_CU and is not in this patch.

(b) f16 partials are not in this patch. TASK.md requires BF16 where SGLang keeps BF16 and only
allows queries down to E4M3; reference.py never allows an f16 attention partial. That is not a
clear permission, so (b) is skipped.

usage:
  python r13/mk_w2.py <base.py> <out.py>     # frozen-style file (route switched, no lab)
"""
import hashlib
import os
import re
import sys

# One extra wv_kernel in M1 and in the standalone WV build.
# Measured device-only nvcc -O3 delta of that copy (prefetch + __ldg), 2026-10-27:
#   sm_90a 1.14s -> 1.31s (+0.17s), sm_120 WV_EMU -DWV_STAGES=3 1.12s -> 1.27s (+0.15s).
# sim_prepare12.py's slow-node note is ~3s per instantiation (the 37s wv build includes the
# torch host compile, which this delta does not). 4.0s covers that on m1 and on wv.
BUILD_DELTA_S = 4.0

_SIG = (
    "template <bool DEFER, bool FUSE>\n"
    "__global__ void __launch_bounds__(256, 2) wv_kernel(const Params p) {\n"
)
_END = (
    "    if (t == 0) p.wsl[r] = l1 > 0.f ? m1 + __log2f(l1) - POFF : WNEG_INF;\n"
    "  }\n"
    "}\n"
)
_QTILE = (
    "  const int pmask = (1 << p.page_lg) - 1;\n"
    "\n"
    "  // ---- q tile: 512 chunks of 16 B (row r = j*8 + gh, chunk c: kv head c >> 2, dims 16 (c & 3) ..), zero rows j >= L\n"
)
_LOADS = (
    "  // all prologue page-table loads first (independent DRAM round trips in flight together), then the issues\n"
    "  int pt0[STAGES - 1];\n"
    "#pragma unroll\n"
    "  for (int k = 0; k < STAGES - 1; k++) pt0[k] = pte(k);\n"
    "  int pt_a = pte(STAGES - 1), pt_b = pte(STAGES);  // tiles STAGES-1 and STAGES (the loop's first two issues)\n"
)
_LOADS_PTF = (
    "  // prologue loads already issued above the q block (global __ldg only; registers ptf_pt0 / ptf_a / ptf_b)\n"
    "  int pt0[STAGES - 1];\n"
    "#pragma unroll\n"
    "  for (int k = 0; k < STAGES - 1; k++) pt0[k] = ptf_pt0[k];\n"
    "  int pt_a = ptf_a, pt_b = ptf_b;  // tiles 0..STAGES (the loop's first issues); later tiles still call pte()\n"
)
_EARLY = """  const int pmask = (1 << p.page_lg) - 1;

  // W2 (a): page-table prologue loads before the FUSE q block. Global __ldg of p.pt only.
  // Inputs are seq (loaded above), this CTA's tile range, and tid >> 2. Nothing the q prologue
  // writes, and nothing after fence.proxy.async, feeds them. The Q shared stores and
  // fence_async_smem() stay below in the FUSE branch. issue_row (cp.async into the K/V ring)
  // stays after that fence. prefetch.global.L2 is what keeps these __ldg from being sunk below
  // that fence (a destination-only ld.global is sunk; the prefetch has no destination). The empty
  // asm after them is not fence.proxy.async and it does not order shared memory.
  const int kr_e = tid >> 2;
  auto pte_e = [&](int k) -> int {
    const int i = lo + (t_lo + k) * 64 + kr_e;
    if (k >= nt_ || i >= (FUSE ? seq : ntot)) return -1;  // FUSE: new-token rows are zero-filled, patched after landing
    // nvcc sinks a plain __ldg (and even a volatile ld.global with a destination) across the Q
    // prologue to the first use, which is after fence.proxy.async: the page-table registers would
    // otherwise stay live through RMSNorm+RoPE. prefetch.global.L2 has no destination, so it cannot
    // be sunk to a use. The value load below is the same __ldg the original prologue uses.
    const int* a = ptr + (i >> p.page_lg);
    asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
    return __ldg(a);
  };
  int ptf_pt0[STAGES - 1];
#pragma unroll
  for (int k = 0; k < STAGES - 1; k++) ptf_pt0[k] = pte_e(k);
  int ptf_a = pte_e(STAGES - 1), ptf_b = pte_e(STAGES);
  asm volatile("" ::: "memory");

  // ---- q tile: 512 chunks of 16 B (row r = j*8 + gh, chunk c: kv head c >> 2, dims 16 (c & 3) ..), zero rows j >= L
"""
_FENCE = "    fence_async_smem();  // Q writes -> async proxy (ordered for the other threads by the first tile's barrier)\n"
_ATTR = (
    "  static bool attr[4] = {false, false, false, false};\n"
    "  const int vi = (int)(variant & 3);\n"
    "  if (!attr[vi]) {\n"
)
_ATTR_PTF = """  static bool attr[4] = {false, false, false, false};
  static bool attr_ptf = false;  // r13 W2: wv_kernel_ptf<true, true> (variant 19), same smem as <true, true>
  const int vi = (int)(variant & 3);
  if ((int)variant == 19) {
    if (!attr_ptf) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(wv::wv_kernel_ptf<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, WV_SMEM1));
      attr_ptf = true;
    }
  } else if (!attr[vi]) {
"""
_LAUNCH = (
    "  if (variant == 1)\n"
    "    wv::wv_kernel<true, false><<<grid, 256, WV_SMEM1, stream>>>(p);\n"
)
_LAUNCH_PTF = (
    "  if ((int)variant == 19)  // r13 W2: DEFER|FUSE, page-table loads before the FUSE q prologue\n"
    "    wv::wv_kernel_ptf<true, true><<<grid, 256, WV_SMEM1, stream>>>(p);\n"
    "  else if (variant == 1)\n"
    "    wv::wv_kernel<true, false><<<grid, 256, WV_SMEM1, stream>>>(p);\n"
)


def _once(s, old, new, what):
    n = s.count(old)
    if n != 1:
        raise SystemExit(f"W2 anchor {what!r} count {n}")
    return s.replace(old, new, 1)


def _kernel(cu):
    if cu.count(_SIG) != 1 or cu.count(_END) != 1:
        raise SystemExit(f"W2 kernel markers sig {cu.count(_SIG)} end {cu.count(_END)}")
    a = cu.index(_SIG)
    b = cu.index(_END) + len(_END)
    if not a < b:
        raise SystemExit("W2 kernel extent")
    return a, b, cu[a:b]


def w2(cu):
    """Return _WV_CU with wv_kernel unchanged and wv_kernel_ptf plus the variant-19 launch added."""
    a, b, fn = _kernel(cu)
    if "W2 (a)" in fn or "wv_kernel_ptf" in fn:
        raise SystemExit("W2: CU already patched")
    if fn.count(_FENCE) != 1 or fn.count(_QTILE) != 1 or fn.count(_LOADS) != 1:
        raise SystemExit("W2: q-tile / fence / loads markers missing in wv_kernel")
    # Original order: q tile, then the proxy fence, then the page-table loads.
    if not (fn.index(_QTILE) < fn.index(_FENCE) < fn.index(_LOADS)):
        raise SystemExit("W2: unexpected order in wv_kernel")
    ptf = fn.replace(
        "__global__ void __launch_bounds__(256, 2) wv_kernel(const Params p) {\n",
        "__global__ void __launch_bounds__(256, 2) wv_kernel_ptf(const Params p) {\n",
        1,
    )
    ptf = _once(ptf, _QTILE, _EARLY, "q tile")
    ptf = _once(ptf, _LOADS, _LOADS_PTF, "prologue loads")
    if ptf.count(_FENCE) != 1:
        raise SystemExit("W2: fence.proxy.async dropped or duplicated in wv_kernel_ptf")
    if not (ptf.index("W2 (a)") < ptf.index("// ---- q tile:") < ptf.index(_FENCE) < ptf.index("pt0[k] = ptf_pt0[k]")):
        raise SystemExit("W2: hoisted loads are not before the q block and the proxy fence")
    if "auto issue_row" not in ptf or ptf.index(_FENCE) > ptf.index("auto issue_row"):
        raise SystemExit("W2: issue_row moved above the proxy fence")
    # The copy is appended at the original function's end. Do not re-scan for _END: the copy
    # ends with the same bytes, so that marker now occurs twice. The prefix through `fn` stays
    # the original function (the host edits below are after it).
    cu = cu[:b] + "\n// r13 W2: same kernel, prologue page-table loads issued before the FUSE q block.\n" + ptf + cu[b:]
    if cu[a:b] != fn:
        raise SystemExit("W2: original wv_kernel bytes changed")
    cu = _once(cu, _ATTR, _ATTR_PTF, "attr")
    cu = _once(cu, _LAUNCH, _LAUNCH_PTF, "launch")
    if cu[a:b] != fn:
        raise SystemExit("W2: original wv_kernel bytes changed by the host edit")
    if cu.count(_SIG) != 1:
        raise SystemExit(f"W2: original signature count {cu.count(_SIG)}")
    if cu.count("void __launch_bounds__(256, 2) wv_kernel_ptf(") != 1:
        raise SystemExit("W2: ptf kernel count")
    if cu.count("if (!NOFC) fence_async_smem();") != 0:
        raise SystemExit("W2: WV9 consumer fence is inside _WV_CU")
    return cu


def apply_ptf(s, delta=None):
    """Patch a frozen candidate. Switches sliding verify B1 to variant 19. Does not add a lab."""
    delta = BUILD_DELTA_S if delta is None else delta
    nofc = "if (!NOFC) fence_async_smem();"
    if s.count(nofc) != 1:
        raise SystemExit(f"W2: WV9 consumer fence count {s.count(nofc)}")
    i = s.index("_WV_CU = r'''") + len("_WV_CU = r'''")
    j = s.index("'''", i)
    cu = w2(s[i:j])
    if "'''" in cu:
        raise SystemExit("W2: triple quote in patched CU")
    s = s[:i] + cu + s[j:]
    if s.count(nofc) != 1:
        raise SystemExit("W2: WV9 consumer fence changed")
    est = '_BUILD_EST = {"m1": 61.0, "c1": 46.0, "sl": 52.0, "wv": 38.0, "m2": 43.0, "wv8": 38.0, "wv9": 43.0}  # s, slow node'
    if s.count(est) != 1:
        raise SystemExit("W2: _BUILD_EST anchor missing")
    s = s.replace(
        est,
        '_BUILD_EST = {"m1": %.1f, "c1": 46.0, "sl": 52.0, "wv": %.1f, "m2": 43.0, "wv8": 38.0, "wv9": 43.0}  # s, slow node'
        % (61.0 + delta, 38.0 + delta),
        1,
    )
    tab = "entries (labs R12-2 c063e953, R12-3)\n"
    if s.count(tab) != 1:
        raise SystemExit("W2: table anchor missing")
    s = s.replace(
        tab,
        tab + "_TABLE.update({(True, 1, 8, 16, 2, 1): ('wv', (33, 19))})  # r13 --ptf: sliding verify B1, page-table loads before the FUSE q prologue (variant 3|16)\n",
        1,
    )
    head = "over cand_r11_frozen_b.py md5 bdb24acd)"
    if s.count(head) != 1:
        raise SystemExit("W2: header anchor missing")
    s = s.replace(head, "over cand_r11_frozen_b.py md5 bdb24acd; r13 --ptf)", 1)
    bits = (
        "# WV config: (splits per request, variant: bit 0 = PV deferred one tile with V^T double-buffered, bit 1 = fused\n"
        "# prologue: q norm/quantize and the new K/V rows in the kernel, no pre-kernel)\n"
    )
    if s.count(bits) != 1:
        raise SystemExit("W2: variant-comment anchor missing")
    s = s.replace(
        bits,
        bits + "# r13 --ptf: bit 4 (variant 19 = 3|16) is wv_kernel_ptf<true, true>, page-table loads before the FUSE q block.\n",
        1,
    )
    return s


if __name__ == "__main__":
    src = open(sys.argv[1]).read()
    out = apply_ptf(src)
    open(sys.argv[2], "w").write(out)
    print(f"wrote {sys.argv[2]}: md5 {hashlib.md5(out.encode()).hexdigest()} delta {BUILD_DELTA_S}")
