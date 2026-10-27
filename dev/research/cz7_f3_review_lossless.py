import hashlib
import importlib.util
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CANDIDATE = os.path.join(ROOT, "dev/cz7/cand_cz7_f3.py")
RESULTS = os.path.join(ROOT, "dev/research/cz7_f3_lossless_results.json")
sys.path.insert(0, ROOT)
import reference

spec = importlib.util.spec_from_file_location("cand_cz7_f3_review", CANDIDATE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._set_smem_caps()
mod.LSK_ONE_PER_SM = mod.WS_ONE_PER_SM
assert mod._lsk_build() is not None, mod._LSK_ERR

results = {
    "candidate": CANDIDATE,
    "sha256": hashlib.sha256(open(CANDIDATE, "rb").read()).hexdigest(),
    "device": torch.cuda.get_device_name(0),
    "real": {},
    "guards": {},
}


def bf16_bits(w):
    return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def expected_exception_mask(original, q):
    exponent = (original >> 7) & 0xFF
    return (exponent < 2 * q) | (exponent >= 2 * q + 16)


def independent_decode(w, lc, bn, split):
    n, k = w.shape
    planes = lc["planes"]
    q = lc["q"]
    dev = planes.device
    nb, nch = n // 16, k // 64
    rb = torch.arange(nb, device=dev).view(nb, 1, 1, 1, 1)
    chunk = torch.arange(nch, device=dev).view(1, nch, 1, 1, 1)
    i = torch.arange(4, device=dev).view(1, 1, 4, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 1, 1, 32, 1)
    a = torch.arange(8, device=dev).view(1, 1, 1, 1, 8)

    low = planes[rb, chunk, i // 2, lane, (i % 2) * 8 + a].to(torch.int32)
    packed_code = planes[rb, chunk, 2, lane, i * 4 + (a % 4)].to(torch.int32)
    code = (packed_code >> torch.where(a < 4, 0, 4)) & 15
    high = ((code & 8) << 4) | ((code & 7) + q)
    packed_bits = ((high << 8) | low).to(torch.int32)

    rows = rb * 16 + ((a // 2) % 2) * 8 + lane // 4
    cols = chunk * 64 + (lane % 4) * 16 + i * 4 + (a // 4) * 2 + a % 2
    original = bf16_bits(w)
    logical = torch.empty_like(original)
    logical[rows, cols] = packed_bits

    exceptions = expected_exception_mask(original, q)
    in_window_bad = int(((logical != original) & ~exceptions).sum())
    placeholder_bad = int((logical[exceptions] != (q << 8)).sum())

    record = mod._lskc_exc(lc, bn, split)
    assert record is not None, (bn, split, "exception cap")
    ent, off, cap = record
    assert ent.dtype == torch.int32 and off.dtype == torch.int32
    assert bool((off[:, 0] == 0).all())
    assert bool((off[:, 1:] >= off[:, :-1]).all())
    assert bool((off[:, -1] <= cap).all())
    groups = ent.shape[0]
    counts = off[:, 1:] - off[:, :-1]
    assert int(counts.sum()) == lc["nexc"]
    if cap:
        entry_index = torch.arange(cap, device=dev).view(1, 1, cap)
        valid = (entry_index >= off[:, :-1].unsqueeze(-1)) & (entry_index < off[:, 1:].unsqueeze(-1))
        group = torch.arange(groups, device=dev).view(groups, 1, 1)
        local_row = torch.arange(bn, device=dev).view(1, bn, 1)
        record_rows = ((group // split) * bn + local_row).expand(groups, bn, cap)[valid]
        ent64 = ent.to(torch.int64)
        record_cols = ((ent64 >> 16) & 0xFFFF).view(groups, 1, cap).expand(groups, bn, cap)[valid]
        record_bits = (ent64 & 0xFFFF).view(groups, 1, cap).expand(groups, bn, cap)[valid].to(torch.int32)
        logical[record_rows, record_cols] = record_bits
        record_positions = torch.sort(record_rows * k + record_cols).values
    else:
        record_positions = torch.empty(0, dtype=torch.int64, device=dev)
    expected_positions = torch.sort(exceptions.view(-1).nonzero().flatten()).values
    records_exact = bool(torch.equal(record_positions, expected_positions))
    mismatch = logical != original
    bad = int(mismatch.sum())
    first = []
    if bad:
        where = mismatch.nonzero()[:8].cpu()
        for r, c in where.tolist():
            first.append({"row": r, "col": c, "got": int(logical[r, c]), "want": int(original[r, c])})
    return {
        "geometry": [bn, split],
        "cap": cap,
        "elements": n * k,
        "mismatches": bad,
        "in_window_mismatches_before_records": in_window_bad,
        "placeholder_mismatches": placeholder_bad,
        "records": int(record_positions.numel()),
        "expected_records": int(expected_positions.numel()),
        "record_coordinate_set_exact": records_exact,
        "first": first,
    }


def storage_summary(w, lc, geometries):
    record_bytes = 0
    geometry_stats = []
    for bn, split in geometries:
        ent, off, cap = mod._lskc_exc(lc, bn, split)
        nbytes = ent.numel() * ent.element_size() + off.numel() * off.element_size()
        record_bytes += nbytes
        geometry_stats.append({"geometry": [bn, split], "cap": cap, "bytes": nbytes})
    source_bytes = sum(lc[name].numel() * lc[name].element_size() for name in ("rows", "cols", "vals"))
    total = lc["planes"].numel() + source_bytes + record_bytes
    original = w.numel() * 2
    return {
        "original_bytes": original,
        "plane_bytes": lc["planes"].numel(),
        "exception_source_bytes_including_indices": source_bytes,
        "geometry_record_bytes": record_bytes,
        "total_retained_compressed_bytes": total,
        "ratio": total / original,
        "geometries": geometry_stats,
        "dtypes": {
            "planes": str(lc["planes"].dtype),
            "vals": str(lc["vals"].dtype),
            "rows": str(lc["rows"].dtype),
            "cols": str(lc["cols"].dtype),
        },
    }


def identity_sweep(w, lc, cfg, m):
    n, k = w.shape
    layer = "review"
    state = {layer: w, "lc": {layer: lc}}
    original = bf16_bits(w)
    q = lc["q"]
    in_window = ~expected_exception_mask(original, q)
    total_bad = in_window_bad = exception_bad = numeric_bad = signed_zero_bad = 0
    examples = []
    for c0 in range(0, k, m):
        cols = torch.arange(c0, min(c0 + m, k), device=w.device)
        x = torch.zeros((len(cols), k), device=w.device, dtype=torch.bfloat16)
        x[torch.arange(len(cols), device=w.device), cols] = 8.0
        out = mod._run(cfg, layer, x, n, state)
        want = (8.0 * w[:, cols].float().T).to(torch.bfloat16)
        out_bits = bf16_bits(out)
        want_bits = bf16_bits(want)
        mismatch = out_bits != want_bits
        original_piece = original[:, cols].T
        in_window_piece = in_window[:, cols].T
        numeric_mismatch = out.float() != want.float()
        signed_zero = mismatch & ~numeric_mismatch & (out.float() == 0) & (want.float() == 0)
        count = int(mismatch.sum())
        total_bad += count
        in_window_bad += int((mismatch & in_window_piece).sum())
        exception_bad += int((mismatch & ~in_window_piece).sum())
        numeric_bad += int(numeric_mismatch.sum())
        signed_zero_bad += int(signed_zero.sum())
        if count and len(examples) < 12:
            for token, row in mismatch.nonzero()[: 12 - len(examples)].cpu().tolist():
                examples.append({
                    "weight_row": row,
                    "weight_col": int(cols[token]),
                    "original_bits": f"0x{int(original_piece[token, row]):04x}",
                    "got_bits": f"0x{int(out_bits[token, row]):04x}",
                    "want_bits": f"0x{int(want_bits[token, row]):04x}",
                    "numerically_equal": not bool(numeric_mismatch[token, row]),
                })
    torch.cuda.synchronize()
    return {
        "config": cfg,
        "m": m,
        "weights_probed": n * k,
        "bit_mismatches": total_bad,
        "in_window_bit_mismatches": in_window_bad,
        "exception_bit_mismatches": exception_bad,
        "numeric_mismatches": numeric_bad,
        "signed_zero_only_mismatches": signed_zero_bad,
        "examples": examples,
    }


real_weights = reference.generate_weights(reference.WEIGHTS_SEED)
real_configs = {
    "qkv_gate": (("lskc", (138, 4, 0, 0)), 16),
    "o": (("lskc", (108, 2, 0, 0)), 32),
    "pooler": (("lskc", (108, 2, 0, 0)), 32),
    "unpooler": (("lskc", (104, 1, 1, 0)), 16),
}
for layer in mod.LSKC_LAYERS:
    w = real_weights[layer]
    lc, why = mod._lskc_pack(w)
    assert lc is not None, (layer, why)
    original = bf16_bits(w)
    exceptions = expected_exception_mask(original, lc["q"])
    source_rows, source_cols = exceptions.nonzero(as_tuple=True)
    assert bool(torch.equal(source_rows, lc["rows"]))
    assert bool(torch.equal(source_cols, lc["cols"]))
    assert bool(torch.equal(bf16_bits(lc["vals"]), original[lc["rows"], lc["cols"]]))
    assert lc["planes"].dtype == torch.uint8 and lc["vals"].dtype == torch.bfloat16

    frozen_geometries = sorted({
        (mod.LSKC_VARS[c[1][0]][1] * 16, c[1][1])
        for (l, _), c in mod.LSKC_TABLE.items() if l == layer and c[0] == "lskc"
    })
    decode_geometries = frozen_geometries or [(32, 2)]
    decodes = [independent_decode(w, lc, bn, split) for bn, split in decode_geometries]
    storage = storage_summary(w, lc, decode_geometries)
    cfg, m = real_configs[layer]
    bn = mod.LSKC_VARS[cfg[1][0]][1] * 16
    split = cfg[1][1]
    if (bn, split) not in decode_geometries:
        decodes.append(independent_decode(w, lc, bn, split))
    probe = identity_sweep(w, lc, cfg, m)
    results["real"][layer] = {
        "q": lc["q"],
        "exceptions": lc["nexc"],
        "exception_fraction": lc["nexc"] / w.numel(),
        "decodes": decodes,
        "storage": storage,
        "identity": probe,
    }
    print("REAL", layer, json.dumps(results["real"][layer]), flush=True)
    assert all(d["mismatches"] == 0 and d["in_window_mismatches_before_records"] == 0
               and d["placeholder_mismatches"] == 0 and d["record_coordinate_set_exact"] for d in decodes)
    assert storage["ratio"] < 0.75 + 0.01
    assert probe["bit_mismatches"] == 0, (layer, probe)


def make_in_window(n, k, q=54):
    gen = torch.Generator(device="cuda").manual_seed(7301)
    exponent = torch.randint(2 * q, 2 * q + 16, (n, k), device="cuda", generator=gen)
    bits = (torch.randint(0, 2, (n, k), device="cuda", generator=gen) << 15) | (exponent << 7)
    bits |= torch.randint(0, 128, (n, k), device="cuda", generator=gen)
    return bits.to(torch.int16).view(torch.bfloat16)


base = make_in_window(512, 1024)
for name, value in (("inf", float("inf")), ("nan", float("nan"))):
    w = base.clone()
    w[3, 7] = value
    packed, reason = mod._lskc_pack(w)
    results["guards"][name] = {"fallback": packed is None, "reason": reason}
    assert packed is None and reason == "non-finite"

w = base.clone()
w.view(torch.int16).view(-1)[:525] = 0
packed, reason = mod._lskc_pack(w)
results["guards"]["too_many_exceptions"] = {"fallback": packed is None, "reason": reason}
assert packed is None and reason.startswith("exceptions")

w = base.clone()
w.view(torch.int16)[:4, :64] = 0
w.view(torch.int16)[4, 0] = 0
lc257, why = mod._lskc_pack(w)
assert lc257 is not None, why
rejected = mod._lskc_exc(lc257, 16, 1) is None
state257 = {"review": w, "lc": {"review": lc257}}
geom_rejected = not mod._lskc_geom_ok("review", 1, 512, (100, 1, 0, 0), state257)
results["guards"]["cap_257"] = {"record_fallback": rejected, "geometry_fallback": geom_rejected}
assert rejected and geom_rejected

w = base.clone()
w.view(torch.int16)[:4, :64] = 0
lc256, why = mod._lskc_pack(w)
assert lc256 is not None, why
ent, off, cap = mod._lskc_exc(lc256, 16, 1)
assert cap == 256
probe256 = identity_sweep(w, lc256, ("lskc", (100, 1, 0, 0)), 16)
results["guards"]["cap_256"] = {"cap": cap, "identity": probe256}
assert probe256["bit_mismatches"] == 0

original_mirror = mod._lskc_decode_mirror
try:
    mod._lskc_decode_mirror = lambda planes, q, n, k: torch.zeros(
        (n // 16, k // 64, 4, 32, 8), dtype=torch.int32, device=planes.device)
    packed, reason = mod._lskc_pack(base)
finally:
    mod._lskc_decode_mirror = original_mirror
results["guards"]["fault_injected_decode_mismatch"] = {"fallback": packed is None, "reason": reason}
assert packed is None and reason == "decode mirror mismatch"
print("GUARDS", json.dumps(results["guards"]), flush=True)

n = k = 2048
q = 54
gen = torch.Generator().manual_seed(20261024)
all_bits = torch.arange(1 << 16, dtype=torch.int32)
exponents = (all_bits >> 7) & 0xFF
in_window_patterns = all_bits[(exponents >= 2 * q) & (exponents < 2 * q + 16)]
exception_patterns = all_bits[((exponents < 2 * q) | (exponents >= 2 * q + 16)) & (exponents != 0xFF)]
flat = in_window_patterns[torch.randint(0, len(in_window_patterns), (n * k,), generator=gen)]
permutation = torch.randperm(n * k, generator=gen)
exception_positions = permutation[: len(exception_patterns)]
in_window_positions = permutation[len(exception_patterns): len(exception_patterns) + len(in_window_patterns)]
flat[exception_positions] = exception_patterns
flat[in_window_positions] = in_window_patterns
adversarial = flat.to(torch.int16).view(torch.bfloat16).reshape(n, k).cuda()
del flat, permutation, exception_positions, in_window_positions, all_bits
old_limit = mod.LSKC_EXC_MAX
try:
    mod.LSKC_EXC_MAX = 0.02
    lc_adv, why = mod._lskc_pack(adversarial)
finally:
    mod.LSKC_EXC_MAX = old_limit
assert lc_adv is not None, why
assert lc_adv["q"] == q
adv_decode = independent_decode(adversarial, lc_adv, 32, 8)
adv_identity = identity_sweep(adversarial, lc_adv, ("lskc", (108, 8, 0, 0)), 32)
results["adversarial"] = {
    "shape": [n, k],
    "q": q,
    "all_4096_in_window_patterns_present": True,
    "all_61184_finite_out_of_window_patterns_present": True,
    "exceptions": lc_adv["nexc"],
    "decode": adv_decode,
    "identity": adv_identity,
}
print("ADVERSARIAL", json.dumps(results["adversarial"]), flush=True)
assert adv_decode["mismatches"] == 0 and adv_decode["record_coordinate_set_exact"]
assert adv_identity["in_window_bit_mismatches"] == 0
assert adv_identity["numeric_mismatches"] == 0

results["summary"] = {
    "all_real_layers_bit_exact_decode": all(
        d["mismatches"] == 0 for layer in results["real"].values() for d in layer["decodes"]),
    "all_real_kernel_probes_bit_exact": all(layer["identity"]["bit_mismatches"] == 0 for layer in results["real"].values()),
    "adversarial_storage_bit_exact": adv_decode["mismatches"] == 0,
    "adversarial_in_window_kernel_probes_bit_exact": adv_identity["in_window_bit_mismatches"] == 0,
    "adversarial_all_kernel_probes_bit_exact_including_zero_sign": adv_identity["bit_mismatches"] == 0,
    "adversarial_kernel_probes_numerically_exact": adv_identity["numeric_mismatches"] == 0,
    "compressed_storage_smaller": all(layer["storage"]["ratio"] < 0.76 for layer in results["real"].values()),
}
with open(RESULTS, "w") as f:
    json.dump(results, f, indent=2)
print("SUMMARY", json.dumps(results["summary"]), flush=True)
print("WROTE", RESULTS, flush=True)
