"""Local RTX 5070 Ti (sm_120) checks, pf2 -> pf3. The local copies (local_exact/local_e2e.py local_copy: OKC_SM90=0,
compute_89 -> sm_120) contain no warp-specialized kernels (Cfg::WS needs OKC_SM90), so pf3's barrier edit is not in
the local binaries; this run covers routing, the guard, the fallback and the shared native paths:
  part 1  the 14 q_len-1 judge tests + scored shapes: pf2, pf2 again (A/A), pf3 -> check_implementation, cache bytes,
          output bits (equal unless pf2 itself is not repeatable)
  part 2  W1 B128/q1 and W2 B256/q8 (Kimi's lengths) on pf3: fallback, no unwritten rows, no off requests
  part 3  local device-code identity: SASS of the local pf2 and pf3 extensions (cuobjdump, anonymous-namespace hash
          normalized)
Usage: python local_pf3.py <cand_hard3_pf2.py> <cand_hard3_pf3.py> <workdir>
"""
import os
import re
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pf2"))
sys.path.insert(0, os.path.join(HERE, "..", "local_exact"))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
import harness_ad as H  # noqa: E402
import reference  # noqa: E402
from local_e2e import local_copy  # noqa: E402
from local_pf2 import witness  # noqa: E402


def part1(m2, m3):
    shapes = [s for s in H.TESTS + H.SCORED if H.parse(s).get("q_len", 1) == 1]
    bad = 0
    for i, shape in enumerate(shapes):
        kw = H.parse(shape)
        res = {}
        for t, mod in (("pf2", m2), ("pf2_again", m2), ("pf3", m3)):
            data = reference.generate_input(seed=11000 + i, **kw)
            out = mod.kernel_fn(data)
            torch.cuda.synchronize()
            raw = reference.collect(data, out)
            ok, msg = reference.check_implementation(data, raw)
            n_out = out.numel() * 2
            res[t] = (ok, msg.split(" [")[0], raw[:n_out].clone(), raw[n_out:].clone())
            del data, out, raw
        cache_eq = torch.equal(res["pf2"][3], res["pf3"][3]) and torch.equal(res["pf2"][3], res["pf2_again"][3])
        aa = torch.equal(res["pf2"][2], res["pf2_again"][2])
        eq = torch.equal(res["pf2"][2], res["pf3"][2])
        good = all(r[0] for r in res.values()) and cache_eq
        bad += 0 if good else 1
        print(f"{'OK ' if good else 'BAD'} {shape}: pf2 {res['pf2'][1]} | pf3 {res['pf3'][1]} | cache bytes equal "
              f"{cache_eq} | output pf2==pf2 (A/A) {aa}, pf2==pf3 {eq}", flush=True)
        torch.cuda.empty_cache()
    print(f"PART1 {len(shapes) - bad}/{len(shapes)} q_len-1 shapes pass with equal cache bytes", flush=True)
    return bad


def local_sass(ext_dir):
    so = next(os.path.join(ext_dir, f) for f in os.listdir(ext_dir) if f.endswith(".so"))
    out = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-sass", so], capture_output=True, text=True).stdout
    return re.sub(r"_GLOBAL__N__[0-9a-f]+_[0-9]+_cuda_cu_[0-9a-f]+", "ANON", out)


def main():
    p2, p3, workdir = sys.argv[1:4]
    os.makedirs(workdir, exist_ok=True)
    m2 = H.load_module(local_copy(p2, workdir, "pf2"))
    m3 = H.load_module(local_copy(p3, workdir, "pf3"))
    bad = part1(m2, m3)
    w1 = [131072] * 64 + [16] * 64
    ok1, kv1, off1 = witness("W1 B128/q1 64x131072+64x16", m3, "pf3 fallback", w1, 1)
    w2 = [131072] * 128 + [16] * 128
    ok2, kv2, off2 = witness("W2 B256/q8 128x131072+128x16", m3, "pf3 fallback", w2, 8)
    clean = ok1 and kv1 == 0 and off1 == 0 and ok2 and kv2 == 0 and off2 == 0
    print(f"PART2 pf3 W1 clean {ok1 and kv1 == 0 and off1 == 0}; W2 clean {ok2 and kv2 == 0 and off2 == 0}", flush=True)
    bad += 0 if clean else 1
    ext = os.environ["TORCH_EXTENSIONS_DIR"]
    d2 = next(os.path.join(ext, d) for d in os.listdir(ext) if d.startswith("okc_attn_LOCALTEST_pf2_"))
    d3 = next(os.path.join(ext, d) for d in os.listdir(ext) if d.startswith("okc_attn_LOCALTEST_pf3_"))
    s2, s3 = local_sass(d2), local_sass(d3)
    print(f"PART3 local sm_120 SASS pf2 == pf3: {s2 == s3} ({len(s2.splitlines())} lines)", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
