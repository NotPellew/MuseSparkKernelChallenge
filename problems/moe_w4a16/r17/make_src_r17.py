"""moe_cuda_src_r17.py = r16 (DF, df_patches) + r17 DFL (dfl_patches: lean DFz-only build, DF == 2).
usage: python r17/make_src_r17.py  (from problems/moe_w4a16)"""
import os
import re


def apply(src, hooks=True):
    box = [src]

    def rep(old, new, count=1):
        n = box[0].count(old)
        if count == -1:
            box[0] = box[0].replace(old, new)
            return
        assert n == count, (n, old[:120])
        box[0] = box[0].replace(old, new)

    here = os.path.dirname(os.path.abspath(__file__))
    for f in (os.path.join(here, "..", "r16", "df_patches.py"), os.path.join(here, "dfl_patches.py")):
        exec(compile(open(f).read(), os.path.basename(f), "exec"), {"rep": rep})
    s = box[0]
    if not hooks:
        s = re.sub(r"#if defined\(MOE_DF(DBG|SLOW|NOPOLL)\) && MOE_DF(DBG|SLOW|NOPOLL)\n.*?#endif\n", "", s, flags=re.S)
        assert "MOE_DF" not in s
    return s


if __name__ == "__main__":
    open("moe_cuda_src_r17.py", "w").write(apply(open("moe_cuda_src_r15.py").read()))
    print("wrote moe_cuda_src_r17.py")
