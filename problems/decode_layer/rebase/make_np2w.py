"""Generate cand_vj_np2w.py = cand_vj_np2b.py (read only, md5-checked) + ONE correctness fix: the generic-read ->
TMA-refill WAR hazard in bf16_proj's skinny_tma_kernel (dev/research/WAR_TRIAGE_2026-10-28.md; the only real WAR site
in np2b, verified on the source by the orchestrator; 16 instantiations).

Before: every lane loads its NL 16-byte chunks of ring slot `slot` (ld.shared.v4 into wr[]), then __syncwarp() and lane 0
arrives on the slot's empty barrier; the producer TMA-refills the slot after that arrive, while a load can still be in
flight (wr[] is only consumed after the arrive). Fix, zero MEMBAR (stress round 2, job 0437: consume-before-arrive is
clean in 12/12 variants): one destination register of EVERY load is OR-ed into dep, redux.sync ORs dep over the warp
(it waits for every lane's loads, and it synchronizes the warp, replacing __syncwarp()), and the arrive's barrier
address carries dep & zmask. zmask = (uint32_t)M >> 31 is 0 at run time (M, the token count, is >= 0) but unknown to
ptxas, so the data dependency survives. Nothing else changes.
usage: python3 problems/decode_layer/rebase/make_np2w.py"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
NP2B_MD5 = "37a338910e963c3c0c5640f288f0051c"
OUT = HERE / "cand_vj_np2w.py"
s = (HERE / "cand_vj_np2b.py").read_text()
if hashlib.md5(s.encode()).hexdigest() != NP2B_MD5:
    sys.exit("cand_vj_np2b.py is not the np2b this generator was written for")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:110]!r}")
    s = s.replace(old, new)


sub("""  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    {
      const int need = (kw0 + (st + 1) * KS * 16 - 1) / kpart;""", """  const uint32_t zmask = (uint32_t)M >> 31;   // NotPellew np2w: 0 at run time (M >= 0), opaque to ptxas
  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    {
      const int need = (kw0 + (st + 1) * KS * 16 - 1) / kpart;""")
sub("""    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    if (dg == 3) {
""", """    {   // NotPellew np2w: hand the slot back only after every lane's loads landed (WAR vs the TMA refill; no fence:
        // the arrive's address depends on one destination register of every load, OR-ed over the warp by redux.sync)
      uint32_t dep = 0;
#pragma unroll
      for (int q = 0; q < NL; ++q) dep |= wr[q].x;
      dep = __reduce_or_sync(0xffffffffu, dep) & zmask;
      if (lane == 0) mbar_arrive(empty0 + 8 * slot + dep);
    }
    if (dg == 3) {
""")
sub("# Changes by team NotPellew (", "# Changes by team NotPellew (cand_vj_np2w = cand_vj_np2b + the skinny_tma_kernel WAR fix, rebase/make_np2w.py;\n# ", 1)
sub('name=f"np2b_dl_okc_bf16proj_v86y4_{arch}"', 'name=f"np2w_dl_okc_bf16proj_v86y4_{arch}"')
OUT.write_text(s)
print(f"wrote {OUT} {len(s.encode())} bytes md5 {hashlib.md5(s.encode()).hexdigest()}")
