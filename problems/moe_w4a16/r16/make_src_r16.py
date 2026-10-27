"""moe_cuda_src_r16.py = r15 + DF (S3-lite PDL dataflow, DESIGN_r9 2.1), a runtime flag (a.dflow, bit 0):
K1 releases a per-local-expert counter after every task (red.release.gpu by thread 0 after a named barrier of the
ks == 0 warps that stored the task's inter rows; bit 1: by lane 0 of each ks == 0 warp after __syncwarp);
K2 does not execute griddepcontrol.wait: before the first inter load of each task (the x prologue for task 0, the
cross-task x prefetch for the next ones) every lane acquire-polls its expert's counter against the number of
releases K1's tiling gives that expert; the combine kernel (K3) zeroes the counters after its own PDL wait.
With dflow == 0 every kernel runs the r15 code path (one uniform branch per task).
usage: python r16/make_src_r16.py  (from problems/moe_w4a16)"""

import os
import re


def apply(src, hooks=True, dq=False):
    """r15 CUDA source text -> r16 (DF). hooks: keep the local-test-only MOE_DFDBG / MOE_DFSLOW code (compiled out
    unless defined)."""
    box = [src]

    def rep(old, new, count=1):
        n = box[0].count(old)
        if count == -1:   # optional anchor (module docstring of moe_cuda_src only)
            box[0] = box[0].replace(old, new)
            return
        assert n == count, (n, old[:120])
        box[0] = box[0].replace(old, new)

    here = os.path.dirname(os.path.abspath(__file__))
    exec(compile(open(os.path.join(here, "df_patches.py")).read(), "df_patches", "exec"), {"rep": rep})
    if dq:   # r16 DQ: K2 dynamic task queue on top of DF
        exec(compile(open(os.path.join(here, "dq_patches.py")).read(), "dq_patches", "exec"), {"rep": rep})
    s = box[0]
    if not hooks:
        s = re.sub(r"#if defined\(MOE_DF(DBG|SLOW|NOPOLL)\) && MOE_DF(DBG|SLOW|NOPOLL)\n.*?#endif\n", "", s, flags=re.S)
        assert "MOE_DF" not in s
    return s


if __name__ == "__main__":
    open("moe_cuda_src_r16.py", "w").write(apply(open("moe_cuda_src_r15.py").read()))
    open("moe_cuda_src_r16q.py", "w").write(apply(open("moe_cuda_src_r15.py").read(), dq=True))
    print("wrote moe_cuda_src_r16.py, moe_cuda_src_r16q.py")
