"""moe_cuda_src_r18d.py = moe_cuda_src_r17x.py + r18/l13_patches.py with L == 2 (L13 layout in every variant)."""
src = open("moe_cuda_src_r17x.py").read()
def rep(old, new, count=1):
    global src
    assert src.count(old) == count, (src.count(old), old[:100])
    src = src.replace(old, new)
L = 2
exec(open("r18/l13_patches.py").read())
open("moe_cuda_src_r18d.py", "w").write(src)
print("wrote moe_cuda_src_r18d.py")
