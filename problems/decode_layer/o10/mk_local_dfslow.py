"""Local DF sensitivity copies of an o10e file: MOE_DFSLOW (every 5th K1 CTA sleeps 40 us per task before its work, so
K2 really waits on the counters) and MOE_DFSLOW + MOE_DFNOPOLL (negative control: K2 does not wait -> the DF check
must report DF OFF and a layer forced to DF must fail). Hooks copied from problems/moe_w4a16/moe_cuda_src_r17.py.
usage: python mk_local_dfslow.py <cand_o10e.py> <out_slow.py> <out_nopoll.py> [<out_nopoll_forced.py>]"""
import sys

src, out_slow, out_np = sys.argv[1:4]
out_npf = sys.argv[4] if len(sys.argv) > 4 else None
s = open(src).read()


def rep(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:80])
    return s.replace(old, new)


s = rep(s, "DEV void wait_ready(const int* p, int need) {\n  if (ld_acquire_gpu(p) >= need) return;\n",
        "DEV void wait_ready(const int* p, int need) {\n#if defined(MOE_DFNOPOLL) && MOE_DFNOPOLL\n  return;\n#endif\n"
        "  if (ld_acquire_gpu(p) >= need) return;\n")
s = rep(s, "  for (int tl = 0; tl < my_nt; tl++) {\n    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, tl, G), NRBG);\n"
           "    const __nv_bfloat16* xpn[NT8];\n",
        "  for (int tl = 0; tl < my_nt; tl++) {\n    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, tl, G), NRBG);\n"
        "#if defined(MOE_DFSLOW) && MOE_DFSLOW\n    if (DF && GATED && a.dflow && (blockIdx.x % 5) == 2) __nanosleep(40000);\n#endif\n"
        "    const __nv_bfloat16* xpn[NT8];\n")
s = rep(s, '_ms_CUDA_SRC = r"""', '_ms_CUDA_SRC = r"""#define MOE_DFSLOW 1\n')
open(out_slow, "w").write(s)
s2 = rep(s, '_ms_CUDA_SRC = r"""#define MOE_DFSLOW 1\n', '_ms_CUDA_SRC = r"""#define MOE_DFSLOW 1\n#define MOE_DFNOPOLL 1\n')
open(out_np, "w").write(s2)
if out_npf:  # NOPOLL with the DF check disabled: the layer must then FAIL the reference checks (sensitivity)
    s3 = rep(s2, "        _ms_df_check(st)\n", "        pass  # local negative control: DF check disabled\n")
    open(out_npf, "w").write(s3)
print("wrote", out_slow, out_np, out_npf or "")
