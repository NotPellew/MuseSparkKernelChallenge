"""CPU proof for v2 fix B1 (empty-route WGS ranges): old (cand_trx_p.py) vs new (cand_trx_p2.py) helper bodies.

Extracts the REAL helper text (cost table, wgs_split, wgs_prefix/stage_at/range/ranges) from MOE_CUDA_SRC of both files (no
candidate import), compiles each with host g++ (UBSan, instrumented S.jC reads: reading an entry not written for the current nj
aborts with exit 7), runs nj in {0,1,2,31,32,33,64,88} x random job sizes x G in {1,7,64,132} x every CTA c, and compares.
Run:  python3 -I cpu_proof_empty_route.py      (build dir is a fresh mkdtemp outside the repo, removed at the end)
"""
import ast, os, re, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"old": "cand_trx_p.py", "new": "cand_trx_p2.py"}


def moe_src(path):
    t = ast.parse(open(path, encoding="utf-8").read())
    for n in t.body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "MOE_CUDA_SRC":
            return ast.literal_eval(n.value)
    raise SystemExit("MOE_CUDA_SRC not found")


def cut(src, a, b):
    i = src.index(a)
    j = src.index(b, i)
    return src[i:j]


def helpers(src):
    tab = cut(src, "#define OKC_WGSA", "#define OKC_WGSREORD")        # cost tables + wgs_cost
    reord = "#define OKC_WGSREORD 1\n"
    split = cut(src, "__device__ __forceinline__ int wgs_split", "__device__ void wgs_ranges(const Params& p, Smem& S);")
    rng = cut(src, "__device__ __forceinline__ void wgs_prefix", "// the CTA whose range holds stage s")
    return tab + reord + split + rng


HARNESS = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#define __device__
#define __forceinline__ inline
#define __noinline__
constexpr int JMAX = 88;
struct Params {};
struct Dim { int x; } blockIdx, gridDim;
static int g_written = 0;      // entries of S.jC written for the current nj
struct JC { int v[JMAX + 1];
  int operator[](int i) const { if (i < 0 || i >= g_written) { std::fprintf(stderr, "read of unwritten S.jC[%d] (written=%d)\n", i, g_written); std::exit(7); } return v[i]; } };
struct Smem { JC jC; int njF, njS; int wcp[JMAX + 1], wcpB[JMAX + 1]; uint32_t wtot, wtotB; int wgr[4]; };
HELPERS
// the consumer's phase loop control flow (wgs_phase), returns the number of stages it would process
static long phase_stages(Smem& S, int PB, int g0, int g1) {
  long n = 0;
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int s0 = gs & 15, s1 = std::min(16, s0 + (ge - gs));
    n += s1 - s0; gs += s1 - s0;
  }
  return n;
}
int main(int argc, char** argv) {
  const int nj = std::atoi(argv[1]), G = std::atoi(argv[2]), seed = std::atoi(argv[3]);
  if (nj < 0) {  // exhaustive wgs_split(pb, g0, g1), 0 <= g0 <= g1 <= 1200; g1 == 0 (old: signed shift of -1) only if G == 1
    for (int pb = 0; pb < 2; ++pb)
      for (int g0 = 0; g0 <= 1200; ++g0)
        for (int g1 = g0; g1 <= 1200; ++g1)
          if (g1 > 0 || G == 1) std::printf("%d %d %d %d\n", pb, g0, g1, wgs_split(pb, g0, g1));
    return 0;
  }
  std::srand(seed);
  Smem S;
  for (int i = 0; i <= JMAX; ++i) S.jC.v[i] = -12345;
  g_written = nj;
  for (int j = 0; j < nj; ++j) S.jC.v[j] = 1 + std::rand() % 64;
  S.njF = nj / 2; S.njS = nj - nj / 2;
  long covA = 0, covB = 0;
  int prevA = 0, prevB = 0;
  for (int c = 0; c < G; ++c) {
    blockIdx.x = c; gridDim.x = G;
    S.wgr[0] = S.wgr[1] = S.wgr[2] = S.wgr[3] = -777;
    S.wtot = S.wtotB = 0xdeadbeefu; S.wcp[0] = S.wcpB[0] = -999;
    Params p; wgs_ranges(p, S);
    long a = phase_stages(S, 0, S.wgr[0], S.wgr[1]), b = phase_stages(S, 1, S.wgr[2], S.wgr[3]);
    covA += a; covB += b;
    if (S.wgr[0] != prevA || S.wgr[2] != prevB) { std::printf("GAP c=%d\n", c); return 3; }
    prevA = S.wgr[1]; prevB = S.wgr[3];
    std::printf("c=%d A=[%d,%d) B=[%d,%d) split=%d,%d tot=%u,%u\n", c, S.wgr[0], S.wgr[1], S.wgr[2], S.wgr[3],
                wgs_split(0, S.wgr[0], S.wgr[1]), wgs_split(1, S.wgr[2], S.wgr[3]), S.wtot, S.wtotB);
  }
  if (covA != (long)nj << 9 || covB != (long)nj << 8 || prevA != (nj << 9) || prevB != (nj << 8)) { std::printf("COVER BAD %ld %ld\n", covA, covB); return 4; }
  std::printf("COVER OK A=%ld B=%ld\n", covA, covB);
  return 0;
}
'''


def build(tag, src, tmp):
    code = HARNESS.replace("HELPERS", helpers(src))
    cpp = os.path.join(tmp, tag + ".cpp")
    open(cpp, "w").write(code)
    exe = os.path.join(tmp, tag)
    r = subprocess.run(["g++", "-std=c++17", "-O0", "-g", "-fsanitize=undefined", "-fno-sanitize-recover=all", "-o", exe, cpp],
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[:3000]); raise SystemExit("compile " + tag)
    return exe


def run(exe, nj, G, seed):
    r = subprocess.run([exe, str(nj), str(G), str(seed)], capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr.strip().splitlines()[-1:] 


def main():
    tmp = tempfile.mkdtemp(prefix="trx_b1_")
    try:
        exes = {k: build(k, moe_src(os.path.join(HERE, f)), tmp) for k, f in FILES.items()}
        fails = 0
        nn = 0
        for nj in (1, 2, 31, 32, 33, 64, 88):
            for G in (1, 7, 64, 132):
                for seed in range(6):
                    ro, so, eo = run(exes["old"], nj, G, seed)
                    rn, sn, en = run(exes["new"], nj, G, seed)
                    nn += 1
                    # nj > 0: new must be identical to old whenever old is defined; old may hit the UB in wgs_split(0,0,0)
                    if rn != 0:
                        print("NEW FAIL", nj, G, seed, rn, en); fails += 1
                    elif ro == 0 and so != sn:
                        print("DIFF old/new", nj, G, seed); fails += 1
                    elif ro != 0:
                        print(f"  note nj={nj} G={G} seed={seed}: OLD aborted rc={ro} {eo} (new ok, covers all stages)")
        print(f"nj>0 : {nn} configurations, failures {fails}")
        ro, so, eo = run(exes["old"], -1, 0, 0)       # old, g1 >= 1 only
        rn, sn, en = run(exes["new"], -1, 0, 0)
        same = ro == 0 and rn == 0 and so == sn
        print(f"wgs_split exhaustive (pb, 0<=g0<=g1<=1200, g1>=1): {len(sn.splitlines())} cases, old==new: {same}")
        fails += 0 if same else 1
        ro, so, eo = run(exes["old"], -1, 1, 0)       # old with g1 == 0 included -> UBSan
        rn, sn, en = run(exes["new"], -1, 1, 0)
        okz = rn == 0 and all(l.split()[3] == l.split()[1] for l in sn.splitlines() if l.split()[2] == "0")
        print(f"wgs_split with g1 == 0: OLD rc={ro} {eo} | NEW rc={rn} returns g0: {okz}")
        fails += 0 if okz else 1
        # nj == 0 on both
        for G in (1, 7, 132):
            ro, so, eo = run(exes["old"], 0, G, 0)
            rn, sn, en = run(exes["new"], 0, G, 0)
            ok = rn == 0 and all(l.startswith("c=") and "A=[0,0) B=[0,0) split=0,0 tot=0,0" in l or l.startswith("COVER OK A=0 B=0") for l in sn.splitlines())
            print(f"nj=0 G={G}: OLD rc={ro} {eo}  |  NEW rc={rn} ranges/totals all zero={ok}")
            fails += 0 if ok else 1
        sys.exit(1 if fails else 0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
