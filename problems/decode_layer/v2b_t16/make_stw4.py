"""LAB ONLY (never submitted): stw4.py = np2rr_v2b/cand_v2bw4.py (7e60888d, read only, md5-checked) + %globaltimer phase
stamps in the FUSED pooler + router launch, to split v2bw4's T=16 pr remainder (19.5 vs 16.3 us) into its parts.
Stamps (one buffer, set by sk2_set_stw; per CTA 8 x u64 at [cta * 8 + k]; fused launches only):
  0 entry (tid 0)                      1 after the PDL wait (tid 0)
  2 router MMAs done (consumer warp 0)  3 router finalization done = pooler loop start (consumer warp 0)
  4 pooler loop done (consumer warp 0)  5 epilogue done (tid 0, = sk2's own end stamp)
  6 routing warp 0 after bar.sync 2 (verdict known)   7 routing warp 0 done (top CTA only: after its tokens)
The stamp writes are plain global stores by one lane at phase boundaries (no extra barriers).
Extension name stw4_ (bf16_proj only; MoE / attention builds shared with v2bw4).
usage: python3 problems/decode_layer/v2b_t16/make_stw4.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
BASE = HERE.parent / "np2rr_v2b" / "cand_v2bw4.py"
s = BASE.read_text()
if hashlib.md5(s.encode()).hexdigest() != "7e60888d543edc5393147394516746db":
    sys.exit("cand_v2bw4.py is not the base this generator was written for")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:120]!r}")
    s = s.replace(old, new)


sub("static int g_sk2_pdl = 0;", """__device__ unsigned long long* g_stw = nullptr;   // LAB stw4: phase stamps of the fused launch
void sk2_set_stw(int64_t p) {
  unsigned long long* v = reinterpret_cast<unsigned long long*>(p);
  cudaMemcpyToSymbol(g_stw, &v, sizeof(v));
}
__device__ __forceinline__ void stw_mark(int cta, int k) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  if (g_stw != nullptr) g_stw[cta * 8 + k] = t;
}
static int g_sk2_pdl = 0;""")
# 0 / 1: entry, after the wait
sub("""  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;""",
    """  if (FUSE && tid == 0) stw_mark(cta, 0);
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;""")
sub("""  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread: x and the outputs are ours from here""",
    """  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread: x and the outputs are ours from here
  if (FUSE && tid == 0) stw_mark(cta, 1);""")
# 6 / 7: routing warps
sub("""      if (np_rtop) np_rr_route_warp(outr, rr_bias, __ldg(rr_ls), M, warp - (NW + 1 + NESC), NP_RRW, rr_ids, rr_lids, rr_wts);""",
    """      if (warp == NW + 1 + NESC && lane == 0) stw_mark(cta, 6);
      if (np_rtop) np_rr_route_warp(outr, rr_bias, __ldg(rr_ls), M, warp - (NW + 1 + NESC), NP_RRW, rr_ids, rr_lids, rr_wts);
      if (np_rtop && warp == NW + 1 + NESC && lane == 0) stw_mark(cta, 7);""")
# 2: router MMAs done
sub("""    // k-warp reduction of the 8 x TOKS piece through a dedicated buffer (v2b: the ring holds pooler stages now)""",
    """    if (warp == 0 && lane == 0) stw_mark(cta, 2);
    // k-warp reduction of the 8 x TOKS piece through a dedicated buffer (v2b: the ring holds pooler stages now)""")
# 3: pooler loop start
sub("""  for (int st = FUSE ? NSTR : 0; st < nstt; ++st) {   // (v2b: logical stages; the pooler's when fused)""",
    """  if (FUSE && warp == 0 && lane == 0) stw_mark(cta, 3);
  for (int st = FUSE ? NSTR : 0; st < nstt; ++st) {   // (v2b: logical stages; the pooler's when fused)""")
# 4: pooler loop done
sub("""  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the next kernel may start its prologue""",
    """  if (FUSE && warp == 0 && lane == 0) stw_mark(cta, 4);
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the next kernel may start its prologue""")
# 5: epilogue done
sub("""  if ((dgv & 32) && dbg != nullptr && tid == 0) {   // every CTA: SM id, start and end time""",
    """  if (FUSE && tid == 0) stw_mark(cta, 5);
  if ((dgv & 32) && dbg != nullptr && tid == 0) {   // every CTA: SM id, start and end time""")
# host binding
sub("""int64_t sk2_rr_take();
\"\"\"""", """int64_t sk2_rr_take();
void sk2_set_stw(int64_t p);
\"\"\"""")
sub('''functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl", "sk2_set_rr", "sk2_rr_take"],''',
    '''functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl", "sk2_set_rr", "sk2_rr_take",
                       "sk2_set_stw"],''')
sub("""                'int64_t sk2_rr_take() { return 0; }')""", """                'int64_t sk2_rr_take() { return 0; }\\n'
                'void sk2_set_stw(int64_t) {}')""")
sub('name=f"np2rrw_dl_okc_bf16proj_v86y4_{arch}"', 'name=f"stw4_dl_okc_bf16proj_v86y4_{arch}"')
s = "# LAB ONLY: v2bw4 + fused-launch phase stamps (problems/decode_layer/v2b_t16/make_stw4.py); never submit\n" + s
out = HERE / "stw4.py"
out.write_text(s)
print(f"wrote {out} md5 {hashlib.md5(s.encode()).hexdigest()}")
