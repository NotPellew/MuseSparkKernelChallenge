import importlib.util
import json
import os
import sys

import torch

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
CAND = os.path.join(ROOT, "problems/decode_layer/cand_o10f_cz_frozen.py")
OUT = os.path.join(ROOT, "dev/research/kimi_o10f_lossless_results.json")
sys.path.insert(0, os.path.join(ROOT, "problems/decode_layer"))
import reference

spec = importlib.util.spec_from_file_location("o10f_cz_lossless", CAND)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert mod._cz_build() is not None, mod._CZ["err"]
results = {"real": {}, "guards": {}, "device": torch.cuda.get_device_name(0)}


def bits(w):
    return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def exception_mask(original, q):
    exponent = (original >> 7) & 0xFF
    return (exponent < 2 * q) | (exponent >= 2 * q + 16)


def independent_decode(w, lc, bn, split):
    n, k = w.shape
    q = lc["q"]
    dev = w.device
    nb, nch = n // 16, k // 64
    rb = torch.arange(nb, device=dev).view(nb, 1, 1, 1, 1)
    chunk = torch.arange(nch, device=dev).view(1, nch, 1, 1, 1)
    i = torch.arange(4, device=dev).view(1, 1, 4, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 1, 1, 32, 1)
    a = torch.arange(8, device=dev).view(1, 1, 1, 1, 8)
    low = lc["planes"][rb, chunk, i // 2, lane, (i % 2) * 8 + a].to(torch.int32)
    packed = lc["planes"][rb, chunk, 2, lane, i * 4 + a % 4].to(torch.int32)
    code = (packed >> torch.where(a < 4, 0, 4)) & 15
    high = ((code & 8) << 4) | ((code & 7) + q)
    rows = 16 * rb + 8 * ((a // 2) % 2) + lane // 4
    cols = 64 * chunk + 16 * (lane % 4) + 4 * i + 2 * (a // 4) + a % 2
    original = bits(w)
    decoded = torch.empty_like(original)
    decoded[rows, cols] = ((high << 8) | low).to(torch.int32)
    exceptions = exception_mask(original, q)
    in_window_bad = int(((decoded != original) & ~exceptions).sum())
    placeholder_bad = int((decoded[exceptions] != (q << 8)).sum())
    record = mod._cz_exc(lc, bn, split)
    assert record is not None, (bn, split, "cap")
    ent, off, cap = record
    assert ent.dtype == torch.int32 and off.dtype == torch.int32
    assert bool((off[:, 0] == 0).all()) and bool((off[:, 1:] >= off[:, :-1]).all())
    assert bool((off[:, -1] <= cap).all())
    groups = ent.shape[0]
    assert int((off[:, 1:] - off[:, :-1]).sum()) == lc["nexc"]
    if cap:
        index = torch.arange(cap, device=dev).view(1, 1, cap)
        valid = (index >= off[:, :-1].unsqueeze(-1)) & (index < off[:, 1:].unsqueeze(-1))
        group = torch.arange(groups, device=dev).view(groups, 1, 1)
        local_row = torch.arange(bn, device=dev).view(1, bn, 1)
        rr = ((group // split) * bn + local_row).expand(groups, bn, cap)[valid]
        ent64 = ent.to(torch.int64)
        cc = ((ent64 >> 16) & 0xFFFF).view(groups, 1, cap).expand(groups, bn, cap)[valid]
        vv = (ent64 & 0xFFFF).view(groups, 1, cap).expand(groups, bn, cap)[valid].to(torch.int32)
        decoded[rr, cc] = vv
        positions = torch.sort(rr * k + cc).values
    else:
        positions = torch.empty(0, dtype=torch.int64, device=dev)
    expected_positions = torch.sort(exceptions.flatten().nonzero().flatten()).values
    exact_records = bool(torch.equal(positions, expected_positions))
    mismatch = decoded != original
    bad = int(mismatch.sum())
    assert bad == 0 and in_window_bad == 0 and placeholder_bad == 0 and exact_records, (
        bn, split, bad, in_window_bad, placeholder_bad, exact_records)
    return {"geometry": [bn, split], "elements": n * k, "cap": cap, "mismatches": bad,
            "in_window_mismatches": in_window_bad, "placeholder_mismatches": placeholder_bad,
            "records": int(positions.numel()), "record_coordinate_set_exact": exact_records}


def identity_sweep(w, lc, cfg, m=16):
    n, k = w.shape
    original = bits(w)
    in_window = ~exception_mask(original, lc["q"])
    total_bad = numeric_bad = in_window_bad = exception_bad = zero_only = 0
    for c0 in range(0, k, m):
        cols = torch.arange(c0, min(c0 + m, k), device=w.device)
        x = torch.zeros((len(cols), k), dtype=torch.bfloat16, device=w.device)
        x[torch.arange(len(cols), device=w.device), cols] = 8.0
        out = mod._cz_run(cfg, x, lc, n, 0)
        want = (8.0 * w[:, cols].float().T).to(torch.bfloat16)
        mismatch = bits(out) != bits(want)
        numeric = out.float() != want.float()
        original_piece = original[:, cols].T
        in_window_piece = in_window[:, cols].T
        total_bad += int(mismatch.sum())
        numeric_bad += int(numeric.sum())
        in_window_bad += int((mismatch & in_window_piece).sum())
        exception_bad += int((mismatch & ~in_window_piece).sum())
        zero_only += int((mismatch & ~numeric & (out.float() == 0) & (want.float() == 0)).sum())
    torch.cuda.synchronize()
    assert numeric_bad == 0 and in_window_bad == 0 and total_bad == zero_only, (cfg, total_bad, numeric_bad, in_window_bad)
    return {"config": cfg, "m": m, "weights_probed": n * k, "bit_mismatches": total_bad,
            "numeric_mismatches": numeric_bad, "in_window_bit_mismatches": in_window_bad,
            "exception_bit_mismatches": exception_bad, "signed_zero_only": zero_only}


weights = reference.generate_weights(reference.WEIGHTS_SEED)
keep = {"qkv_gate", "o", "pooler", "unpooler"}
for key in list(weights):
    if key not in keep:
        del weights[key]
torch.cuda.empty_cache()
configs = {
    "qkv_gate": [(132, 3, 0, 0, 0), (138, 4, 0, 0, 0)],
    "pooler": [(132, 2, 1, 0, 0), (102, 2, 1, 0, 0), (138, 2, 1, 0, 0)],
    "unpooler": [(104, 1, 1, 0, 0)],
    "o": [(108, 2, 0, 0, 0)],
}
for layer in ("qkv_gate", "pooler", "unpooler", "o"):
    w = weights[layer]
    lc, why = mod._cz_pack(w)
    assert lc is not None, (layer, why)
    original = bits(w)
    exceptions = exception_mask(original, lc["q"])
    rr, cc = exceptions.nonzero(as_tuple=True)
    assert bool(torch.equal(rr, lc["rows"])) and bool(torch.equal(cc, lc["cols"]))
    assert bool(torch.equal(bits(lc["vals"]), original[rr, cc]))
    assert lc["planes"].dtype == torch.uint8 and lc["vals"].dtype == torch.bfloat16
    geometries = sorted({(mod.CZ_LSKC_VARS[c[0]][1] * 16, c[1]) for c in configs[layer]})
    decodes = [independent_decode(w, lc, bn, split) for bn, split in geometries]
    probes = [identity_sweep(w, lc, cfg) for cfg in configs[layer]]
    record_bytes = 0
    for bn, split in geometries:
        ent, off, cap = mod._cz_exc(lc, bn, split)
        record_bytes += ent.numel() * ent.element_size() + off.numel() * off.element_size()
    source_bytes = sum(lc[x].numel() * lc[x].element_size() for x in ("rows", "cols", "vals"))
    final_bytes = lc["planes"].numel() + record_bytes
    conservative_bytes = final_bytes + source_bytes
    results["real"][layer] = {"q": lc["q"], "exceptions": lc["nexc"], "decodes": decodes, "probes": probes,
                              "original_bytes": 2 * w.numel(), "final_compressed_bytes": final_bytes,
                              "conservative_bytes_with_setup_indices": conservative_bytes,
                              "final_ratio": final_bytes / (2 * w.numel()),
                              "conservative_ratio": conservative_bytes / (2 * w.numel())}
    assert conservative_bytes < 2 * w.numel()
    print("REAL", layer, json.dumps(results["real"][layer]), flush=True)
    del lc, original, exceptions, rr, cc
    torch.cuda.empty_cache()


def make_in_window(n, k, q=54):
    gen = torch.Generator(device="cuda").manual_seed(101026)
    exponent = torch.randint(2 * q, 2 * q + 16, (n, k), device="cuda", generator=gen)
    b = (torch.randint(0, 2, (n, k), device="cuda", generator=gen) << 15) | (exponent << 7)
    b |= torch.randint(0, 128, (n, k), device="cuda", generator=gen)
    return b.to(torch.int16).view(torch.bfloat16)


base = make_in_window(512, 1024)
for name, value in (("inf", float("inf")), ("nan", float("nan"))):
    w = base.clone()
    w[3, 7] = value
    packed, reason = mod._cz_pack(w)
    assert packed is None and reason == "non-finite"
    results["guards"][name] = reason
w = base.clone()
w.view(torch.int16).flatten()[:525] = 0
packed, reason = mod._cz_pack(w)
assert packed is None and reason.startswith("exceptions")
results["guards"]["too_many_exceptions"] = reason

for name, elo in (("window_low", 16), ("window_high", 128)):
    exponent = torch.arange(elo, elo + 16, device="cuda", dtype=torch.int32).repeat_interleave(64)
    b = (exponent << 7).repeat(16).to(torch.int16).view(torch.bfloat16).reshape(16, 1024)
    packed, reason = mod._cz_pack(b)
    expected_q = elo // 2
    assert packed is None and reason == f"window 2Q-127={2 * expected_q - 127}", (name, reason)
    results["guards"][name] = reason

w = base.clone()
w.view(torch.int16)[:4, :64] = 0
lc256, why = mod._cz_pack(w)
assert lc256 is not None, why
ent, off, cap = mod._cz_exc(lc256, 16, 1)
assert cap == 256
probe256 = identity_sweep(w, lc256, (132, 1, 0, 0, 0))
results["guards"]["cap_256"] = probe256
w257 = w.clone()
w257.view(torch.int16)[4, 0] = 0
lc257, why = mod._cz_pack(w257)
assert lc257 is not None, why
assert mod._cz_exc(lc257, 16, 1) is None
results["guards"]["cap_257"] = "plain geometry fallback"

original_mirror = mod._cz_decode_mirror
try:
    mod._cz_decode_mirror = lambda planes, q, n, k: torch.zeros(
        (n // 16, k // 64, 4, 32, 8), dtype=torch.int32, device=planes.device)
    packed, reason = mod._cz_pack(base)
finally:
    mod._cz_decode_mirror = original_mirror
assert packed is None and reason == "decode mirror mismatch"
results["guards"]["decode_mirror_fault"] = reason

w = weights["qkv_gate"]
x = torch.randn((16, w.shape[1]), device="cuda").to(torch.bfloat16)
choice = ("lskc", (138, 4, 0, 0, 0), ("cublas",))
out = mod._gemm(x, w, choice, {"cz": None}, False)
assert bool(torch.equal(out, torch.nn.functional.linear(x, w)))
results["guards"]["missing_compressed_state_plain_gemm"] = True
print("GUARDS", json.dumps(results["guards"]), flush=True)
results["summary"] = {
    "real_elements": sum(d["decodes"][0]["elements"] for d in results["real"].values()),
    "real_decode_mismatches": sum(g["mismatches"] for d in results["real"].values() for g in d["decodes"]),
    "real_numeric_probe_mismatches": sum(p["numeric_mismatches"] for d in results["real"].values() for p in d["probes"]),
    "all_guards_passed": True,
}
with open(OUT, "w") as f:
    json.dump(results, f, indent=2)
print("SUMMARY", json.dumps(results["summary"]), flush=True)
print("LOSSLESS_OK", OUT, flush=True)
