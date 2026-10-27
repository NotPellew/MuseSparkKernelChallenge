import sys, torch
sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16")
import harness_local as H, reference
mod = H.load_module(sys.argv[1]); mod.TUNE = False; mod.VERBOSE = False
w = H.local_weights()
st = mod.prepare({k: v.clone() for k, v in w.items()})
ok_all = True
for bs in (1, 4, 16, 32, 257, 700):
    d = reference.generate_input(bs, "ep8", seed=99 + bs)
    ids = d["topk_ids"].clone()
    ids[0, 1] = ids[0, 0] = 3
    if bs > 2:
        ids[1, 2] = ids[1, 5] = ids[1, 7] = 5
        ids[2, :] = torch.arange(100, 108, device=ids.device, dtype=ids.dtype)
    d["topk_ids"] = ids.contiguous()
    out = mod.kernel_fn(d, st); torch.cuda.synchronize()
    ok, msg = reference.check_implementation(d, out, w)
    ok_all &= ok
    print(bs, ok, msg)
print("ALL OK" if ok_all else "FAIL")
