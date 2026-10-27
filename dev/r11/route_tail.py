

# ======== appended: r11 routing (dev/r11/route_tail.py)
# ================================================================ r11: SGLang's own call wherever our route is not proven faster
# The tuned tables above (TUNED_V2 / TUNED_WS / lzk / lskc / lt) are measured at the buckets M_BUCKETS = 1, 8, 16, 32,
# 64, 128, 256, and kernel_fn used to round every other m UP to its bucket's entry. That is right while the entry is a
# skinny kernel whose cost does not depend on m, but it loses to F.linear (the baseline's call) where the entry is a
# different cuBLAS call or a kernel that is slow at the bottom of its bucket. H200 lab (check cd106b07778741e2: r10_d's
# route vs F.linear, graph replay, cold L2, every m 1..64, every 4th m 68..256; F.linear vs F.linear spread 0.99-1.01):
#   o 33..47          0.89-0.99  (the bucket-64 TMA kernel, 64-row tile)      qkv 68..112 0.90-0.98 (addmm entry)
#   pooler 76/116/192 0.91-0.95  (cublas_t at a non-tuned m; elsewhere it is 1.00-1.12)   plain `cublas` entries: 1.00 +-3%
# Rule: the six scored m per layer (SCORED_M) keep their tuned route unchanged; the router keeps its kernels at every m
# <= 256 (2-4x faster than SGLang's FP32 / hi-lo path; above 256 it is SGLang's own two-mm path already); every other
# (layer, m) runs F.linear on the weights as given (exactly baseline.py's call) unless R11_OURS lists it. R11_OURS holds the ranges
# where EVERY sampled m measured at least as fast as F.linear in that lab, and all but one (o m=20: 1.00) by >= 2% (every m was
# sampled up to m = 64; qkv 17..31 ties at 0.99-1.02, unpooler 33..63 / qkv 33..64 gain only 1-4%, o 33..47 loses). Nothing above
# m = 64 except the scored 128 / 256: sampled every 4th m only, and the winners there flip from m to m.
SCORED_M = (1, 8, 16, 32, 128, 256)
R11_OURS = __R11_OURS__

_kernel_fn_r10 = kernel_fn


def _r11_ours(layer, m):
    if m in SCORED_M:
        return True
    for lo, hi in R11_OURS.get(layer, ()):
        if lo <= m <= hi:
            return True
    return False


def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    layer = cfg["layer"]
    if layer == "router" or _r11_ours(layer, x.shape[0]):
        return _kernel_fn_r10(data, state)
    return F.linear(x, state[layer][: cfg["n"]])
