from pathlib import Path

src = Path("problems/decode_layer/cand_o11a_frozen.py").read_text()
old = '_ms_CUDA_SRC = r"""\n#include <cuda_bf16.h>'
new = '_ms_CUDA_SRC = r"""#define MOE_DFSLOW 1\n#define MOE_DFNOPOLL 1\n\n#include <cuda_bf16.h>'
assert src.count(old) == 1
src = src.replace(old, new)
old = '''DEV void wait_ready(const int* p, int need) {
  if (ld_acquire_gpu(p) >= need) return;'''
new = '''DEV void wait_ready(const int* p, int need) {
#if defined(MOE_DFNOPOLL) && MOE_DFNOPOLL
  return;
#endif
  if (ld_acquire_gpu(p) >= need) return;'''
assert src.count(old) == 1
src = src.replace(old, new)
old = '''    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, tl, G), NRBG);
    const __nv_bfloat16* xpn[NT8];'''
new = '''    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, tl, G), NRBG);
#if defined(MOE_DFSLOW) && MOE_DFSLOW
    if (DF && GATED && a.dflow && (blockIdx.x % 5) == 2) __nanosleep(40000);
#endif
    const __nv_bfloat16* xpn[NT8];'''
assert src.count(old) == 1
src = src.replace(old, new)
out = Path("problems/decode_layer/o14/kimi_review/cand_o11a_nopoll.py")
out.write_text(src)
print(out)
