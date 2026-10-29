#!/usr/bin/env python3
"""MoE round 2 candidate C1 (Opus #1, design dev/research/moe_round2/design_opus1.md section 2): B-entry L2 prefetch in
the skinny WS builds (TINY / TINY2 / MID: bs <= 16, decode T <= 16).

At the A->B boundary a CTA's ring already holds its first OKC_NS B units, and its consumers spin on the job's doneA
readiness (MEASURED 0564: 2.5 / 3.8 / 3.1 us median at bs 1 / 8 / 16, DRAM mostly idle): the CTA's weight stream
idles. C1: when the WS helper warp finishes the epilogue of the CTA's last phase-A unit (right after it credits doneA;
the consumers are at their first B unit by then), its lane 0 issues ONE cp.async.bulk.prefetch.L2 for this CTA's next
OKC_BPFK B units beyond the ring (its B units [OKC_NS, OKC_NS + OKC_BPFK)). Those units are contiguous in memory as long
as they stay in one job and one TG segment (blk = jE[j] * 256 + rb), so the count is clamped there and to the CTA's
share. The later ring refills of those units (ws_issue, unchanged) hit L2. Once per launch. No smem, barrier, ring depth,
unit order, readiness protocol or output change: a prefetch is a hint. WGS / fallback builds compile none of it.

Placement (preflight + SASS, 2026-10-29): a readiness-gated prefetch inside the B loop and a call between the phases both
rescheduled the skinny hot loops (HMMA loop opcode ratio 0.49-0.83 vs c1b); a __noinline__ call cost +12..16 registers.
The helper placement with one contiguous prefetch adds 34-42 instructions and no register, but ptxas still reorders the
hot loops (ratio 0.89-1.0). Even ON vs OFF (only the constant K 3 vs 0) reorders them (0.82-1.0), so the hot-loop
schedule of these builds moves with ANY source edit. Hence the OFF control below.

Writes two files from c1b (problems/moe_w4a16/unitready/cand_push_c1b.py, md5 asserted; all edits asserted):
  cand_c1pf.py      OKC_BPFK default 3 (the candidate), extension prefix okc_moe_w4a16_c1pf_
  cand_c1pf_off.py  OKC_BPFK default 0: the SAME code with zero units prefetched at run time (K + p.zero, p.zero is the
                    kernel's opaque 0), so its codegen is a twin of the candidate's: the feature-OFF control that samples
                    the codegen perturbation (ON - OFF = the prefetch, OFF - c1b = the reschedule). Prefix c1pfo_
  python3 problems/moe_w4a16/round2/make_c1pf.py
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(ROOT, "problems", "moe_w4a16", "unitready", "cand_push_c1b.py")
C1B_MD5 = "832a2eaefea0f102a92c17009a3010a7"
FENCE_KEYS = ("NP_READ_PROXY_FENCE", "NP_WAR_FENCE(", "NP_GLOBAL_PROXY_FENCE(", "fence.proxy.async")
HELPER = "__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {"
BPF_DEF = """#if OKC_BPF && OKC_WS
// round 2 C1: ONE L2 prefetch of this CTA's phase-B units [k0, k0 + kn), clamped to its share, to the TG segment and to
// the job (so the units are contiguous: blk = jE[j] * RB_B + rb, ws_issue's map). A hint: no smem, mbarrier or wait
__device__ __forceinline__ void bpf_issue(const Params& p, const Smem& S, int k0, int kn) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
#if OKC_UR
  const int nB0 = S.wsr[5] - S.wsr[4];
  const int v = k0 < nB0 ? S.wsr[4] + k0 : S.wsr[6] + (k0 - nB0), ve = k0 < nB0 ? S.wsr[5] : S.wsr[7];
#else
  const int v = S.wsr[2] + k0, ve = S.wsr[3];
#endif
  const int rb = v & (RB_B - 1);
  const int n = min(min(kn, ve - v), RB_B - rb);
  if (n > 0) {
    const unsigned char* src = p.wBu + (((size_t)S.jE[S.njF + (v >> RB_B_LOG)] << RB_B_LOG) + (size_t)rb) * (size_t)UNIT_BYTES;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\\n" ::"l"(src), "r"(n * UNIT_BYTES) : "memory");
  }
#else
  (void)p; (void)S; (void)k0; (void)kn;
#endif
}
#endif
"""
CALL_OLD = "    } else {\n      const float gsc = p.gsB[ce] * TWO62;\n"
CALL_NEW = ("#if OKC_BPF\n"
            "      // round 2 C1: the CTA's last phase-A epilogue (doneA credited above): its consumers are at phase B, the ring\n"
            "      // holds its first OKC_NS B units: send the next OKC_BPFK to L2 (+ p.zero: OFF control = the same code, 0 units)\n"
            "      if (q == nA - 1 && lane == 0) bpf_issue(p, S, OKC_NS, OKC_BPFK + (int)p.zero);\n"
            "#endif\n" + CALL_OLD)


def rep(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:90])
    return t.replace(old, new)


def build(raw, on):
    pre = "c1pf" if on else "c1pfo"
    t = raw
    t = rep(t, 'name=f"okc_moe_w4a16_c1b_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_' + pre + '_{tag}_sm{arch}"')
    t = rep(t, "#ifndef OKC_WGSX\n",
            "#ifndef OKC_BPF\n#define OKC_BPF 1  // round 2 C1: L2 prefetch of the B units beyond the ring at phase-B entry (skinny WS)\n#endif\n"
            f"#ifndef OKC_BPFK\n#define OKC_BPFK {3 if on else 0}  // round 2 C1: B units prefetched beyond the ring"
            + ("" if on else " (0: feature-OFF control, same code)") + "\n#endif\n#ifndef OKC_WGSX\n")
    t = rep(t, HELPER, BPF_DEF + HELPER)
    i = t.index(HELPER)
    j = t.index("  __threadfence();\n  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier", i)
    t = t[:i] + rep(t[i:j], CALL_OLD, CALL_NEW) + t[j:]
    before = {k: raw.count(k) for k in FENCE_KEYS}
    after = {k: t.count(k) for k in FENCE_KEYS}
    assert before == after, (before, after)
    first, rest = t.split("\n", 1)
    assert first == "# okc: problem=muse_moe_w4a16", first
    t = (first + "\n# MoE round 2 C1 (problems/moe_w4a16/round2/make_c1pf.py, base c1b " + C1B_MD5[:8] + "): skinny B-entry L2 "
         f"prefetch from the WS helper, OKC_BPFK default {3 if on else 0}" + ("" if on else " (feature-OFF control)") + ".\n" + rest)
    assert len(t.encode()) < 1_000_000
    return t


def main():
    raw = open(SRC, "rb").read()
    assert hashlib.md5(raw).hexdigest() == C1B_MD5, "c1b changed"
    raw = raw.decode()
    for on, name in ((True, "cand_c1pf.py"), (False, "cand_c1pf_off.py")):
        t = build(raw, on)
        out = os.path.join(HERE, name)
        open(out, "w", encoding="utf-8").write(t)
        print(f"{os.path.relpath(out, ROOT)} md5 {hashlib.md5(t.encode()).hexdigest()} bytes {len(t.encode())}")


if __name__ == "__main__":
    main()
