"""ProdEnv smoke on the local GPU against the REAL reference (weights, bad-scale injection, kv_of, ref_check accepts the reference output and rejects a perturbed one). No candidate."""
import sys, json
sys.path.insert(0, "problems/decode_layer/kperm3_portable/h200_pkg/v2")
import k3lib as K, runner as R
sys.path.insert(0, "problems/decode_layer")
import local_check as lc
C = {"params": {"scored": list(lc.SCORED), "tests": list(lc.TESTS), "nearby": list(lc.NEARBY), "change_shapes": ["batch 1, ctx 9000, layer sliding, page 1, dist soft"],
                "change_keys": ["attn_input", "stream"]}}
env = R.ProdEnv(C)
w = env.weights()
print("weights ok", w["w13_sf"].dtype, tuple(w["w13_sf"].shape))
info = env.set_bad_scales(w)
b = w["w13_sf"].view(env.torch.uint8)
print("bad scales", info, int(b[0].view(-1)[0]), int(b[1].view(-1)[0]), "outside PRMT range:", bool(((b < 8) | (b > 0x7E)).any()))
w2 = env.weights()
case = env.parse_case(lc.TESTS[0], 900)
data = env.make_data(case, w2)
import reference
hidden, stream, ids, k, v = reference.ref_kernel(data, w2)
slots = reference.new_slots(data)
hkv = reference.HKV, reference.HEAD_DIM
data["k_cache"].view(-1, *hkv)[slots] = k.reshape(-1, *hkv).to(data["k_cache"].dtype)
data["v_cache"].view(-1, *hkv)[slots] = v.reshape(-1, *hkv).to(data["v_cache"].dtype)
ok, msg = env.ref_check(data, (hidden, stream, ids), w2)
print("ref_check on the reference's own output:", ok, msg)
kk, vv = env.kv_of(data)
print("kv_of", tuple(kk.shape), tuple(vv.shape))
bad = (hidden * 1.5, stream, ids)
print("ref_check on perturbed output ->", env.ref_check(data, bad, w2)[0])
print("data keys for change:", [kk_ for kk_ in ("attn_input", "stream") if kk_ in data])
