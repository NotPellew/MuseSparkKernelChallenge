"""moe_cuda_src_r18c.py = moe_cuda_src_r17x.py + r18/l13_patches.py (L == 1: L13 per variant, dss + 134217728)."""
src = open("moe_cuda_src_r17x.py").read()
def rep(old, new, count=1):
    global src
    assert src.count(old) == count, (src.count(old), old[:100])
    src = src.replace(old, new)
L = 1
exec(open("r18/l13_patches.py").read())
open("moe_cuda_src_r18c.py", "w").write(src)
print("wrote moe_cuda_src_r18c.py")
