import importlib.util
import json
import os
import sys
import time

import torch

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
WORK = os.path.join(ROOT, "dev/research/r10d_review_work")
sys.path.insert(0, ROOT)
import reference


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = load("r10d_lossless", os.path.join(ROOT, "dev/r10/cand_r10_d.py"))
old = load("r10c_lossless_table", os.path.join(ROOT, "dev/r10/cand_r10_c.py"))
results = {"real": [], "finite": [], "table_entries": []}
failures = []
total_decodes = 0


def original_bits(w):
    return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def decode_plane_storage(storage, q, n, k):
    """Independent logical-coordinate decoder; no candidate mirror, fragment, or CUDA decode helper."""
    dev = storage.device
    p = storage.contiguous().view(torch.uint8).view(n // 16, k // 64, 3, 32, 16).to(torch.int32)
    lane = torch.arange(32, device=dev)
    g, t = lane >> 2, lane & 3
    rb = torch.arange(n // 16, device=dev)[:, None, None]
    ck = torch.arange(k // 64, device=dev)[None, :, None]
    out = torch.full((n, k), -1, dtype=torch.int32, device=dev)
    for i in range(4):
        low = p[:, :, i // 2, :, (i & 1) * 8:(i & 1) * 8 + 8]
        cb = p[:, :, 2, :, 4 * i:4 * i + 4]
        code = torch.cat((cb & 15, cb >> 4), dim=-1)
        high = ((code & 8) << 4) | ((code & 7) + q)
        decoded = (high << 8) | low
        for a in range(8):
            reg, half = a // 2, a & 1
            rows = rb * 16 + 8 * (reg & 1) + g[None, None, :]
            cols = ck * 64 + 16 * t[None, None, :] + 4 * i + 2 * (reg // 2) + half
            out[rows, cols] = decoded[..., a]
    return out


def window_masks(orig, q):
    hi7 = (orig >> 8) & 0x7F
    return (hi7 >= q) & (hi7 < q + 8)


def decode_lskc(w, lc, bn, splits):
    n, k = w.shape
    orig = original_bits(w)
    q = lc["q"]
    inw = window_masks(orig, q)
    planes = decode_plane_storage(lc["planes"], q, n, k)
    ex = mod._lskc_exc(lc, bn, splits)
    if ex is None:
        return {"geometry_rejected": 1}, {"elements": w.numel(), "q": q}
    ent, off, cap = ex
    groups = (n // bn) * splits
    off = off.long()
    cnt = off[:, -1]
    slots = torch.arange(ent.shape[1], device=w.device)[None, :]
    valid = slots < cnt[:, None]
    local_rows = (slots[:, :, None] >= off[:, None, 1:]).sum(-1)
    group = torch.arange(groups, device=w.device)[:, None]
    rows = (group // splits) * bn + local_rows
    cols = (ent.long() >> 16) & 0xFFFF
    rank = group % splits
    nch = k // 64
    clo = rank * nch // splits
    chi = (rank + 1) * nch // splits
    chunk = cols // 64
    by_chunk = (~inw).view(n // bn, bn, nch, 64)
    expected_row_counts = torch.empty((groups, bn), dtype=torch.int64, device=w.device)
    for r in range(splits):
        lo, hi = r * nch // splits, (r + 1) * nch // splits
        expected_row_counts[r::splits] = by_chunk[:, :, lo:hi, :].sum((2, 3))
    value_bits = ent & 0xFFFF
    nexc = int((~inw).sum())
    problems = {
        "holes": int((planes < 0).sum()),
        "csr_start": int((off[:, 0] != 0).sum()),
        "csr_nonmonotone": int((off[:, 1:] < off[:, :-1]).sum()),
        "csr_count_mismatch": int((off[:, 1:] != expected_row_counts.cumsum(1)).sum()),
        "cap_violation": int(cap > mod.LSKC_CAP_MAX),
        "record_count": abs(int(cnt.sum()) - nexc),
        "wrong_split": int((valid & ((chunk < clo) | (chunk >= chi))).sum()),
        "record_points_in_window": int(inw[rows[valid], cols[valid]].sum()) if nexc else 0,
        "record_not_placeholder": int((planes[rows[valid], cols[valid]] != (q << 8)).sum()) if nexc else 0,
        "plane_in_window_mismatch": int((planes[inw] != orig[inw]).sum()),
        "plane_placeholder_mismatch": int((planes[~inw] != (q << 8)).sum()),
        "exception_source_not_bf16": int(lc["vals"].dtype != torch.bfloat16),
    }
    decoded = planes.clone()
    decoded[rows[valid], cols[valid]] = value_bits[valid]
    problems["final_mismatch"] = int((decoded != orig).sum())
    bits = (lc["planes"].numel() + ent.numel() * 4 + off.numel() * 4) * 8 / w.numel()
    problems["storage_not_smaller_than_bf16"] = int(bits >= 16)
    return problems, {
        "elements": w.numel(), "q": q, "placeholder_exponent": 2 * q - 127,
        "exceptions": nexc, "geometry": [bn, splits], "geometry_cap": cap,
        "storage_bits_per_weight": bits,
    }


def record(kind, label, problems, info, entries):
    global total_decodes
    bad = {k: v for k, v in problems.items() if v}
    row = {"kind": kind, "label": label, **info,
           "entries": [str(key) for key in entries], "newly_reachable_entries": [str(key) for key in entries if key not in old.LSKC_TABLE],
           "problems": bad}
    results[kind].append(row)
    total_decodes += info["elements"]
    print(json.dumps(row), flush=True)
    if bad:
        failures.append(row)


entries_by_layer_geometry = {}
for key, choice in mod.LSKC_TABLE.items():
    layer, m = key
    var, splits, ev, mins = choice[1]
    bn = mod.LSKC_VARS[var][1] * 16
    entries_by_layer_geometry.setdefault(layer, {}).setdefault((bn, splits), []).append(key)
    results["table_entries"].append({"key": str(key), "choice": repr(choice), "geometry": [bn, splits],
                                     "newly_reachable": key not in old.LSKC_TABLE})
assert len(results["table_entries"]) == 8
assert sum(row["newly_reachable"] for row in results["table_entries"]) == 7

t0 = time.time()
for seed in (5151, 1234):
    weights = reference.generate_weights(seed)
    for layer, geometries in sorted(entries_by_layer_geometry.items()):
        w = weights[layer]
        lc, why = mod._lskc_pack(w)
        assert lc is not None, (seed, layer, why)
        for (bn, splits), entries in sorted(geometries.items()):
            problems, info = decode_lskc(w, lc, bn, splits)
            record("real", f"seed{seed}/{layer}/bn{bn}/s{splits}", problems, info, entries)
        del lc
        torch.cuda.empty_cache()
    del weights
    torch.cuda.empty_cache()


def finite_matrix():
    q = 54
    n, k = 16384, 4096
    all_bits = torch.arange(65536, dtype=torch.int32, device="cuda")
    finite = all_bits[((all_bits >> 7) & 0xFF) != 0xFF]
    in_patterns = finite[((finite >> 8) & 0x7F) >= q]
    in_patterns = in_patterns[((in_patterns >> 8) & 0x7F) < q + 8]
    out_patterns = finite[((finite >> 8) & 0x7F) < q]
    out_patterns = torch.cat((out_patterns, finite[((finite >> 8) & 0x7F) >= q + 8]))
    assert finite.numel() == 65280 and in_patterns.numel() == 4096 and out_patterns.numel() == 61184
    bits = in_patterns.repeat((n * k + in_patterns.numel() - 1) // in_patterns.numel())[:n * k].view(n, k)
    idx = torch.arange(61184, device="cuda").view(956, 64)
    rb = torch.arange(956, device="cuda")[:, None]
    slot = torch.arange(64, device="cuda")[None, :]
    rows = rb * 16 + slot // 4
    cols = (slot % 4) * 1024 + slot // 4
    bits[rows, cols] = out_patterns[idx]
    w = bits.to(torch.int16).view(torch.bfloat16)
    seen = torch.zeros(65536, dtype=torch.bool, device="cuda")
    seen[bits.flatten()] = True
    assert int(seen[finite].sum()) == 65280
    return w


w = finite_matrix()
lc, why = mod._lskc_pack(w)
assert lc is not None, why
all_geometries = {}
for layer, geometries in entries_by_layer_geometry.items():
    for geometry, entries in geometries.items():
        all_geometries.setdefault(geometry, []).extend(entries)
for (bn, splits), entries in sorted(all_geometries.items()):
    problems, info = decode_lskc(w, lc, bn, splits)
    info["finite_patterns_present"] = 65280
    record("finite", f"all-65280/bn{bn}/s{splits}", problems, info, entries)

results["seconds"] = time.time() - t0
results["total_decodes"] = total_decodes
results["failure_count"] = len(failures)
results["failures"] = failures
with open(os.path.join(WORK, "lskc_lossless_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"LSKC_LOSSLESS {'ALL OK' if not failures else str(len(failures)) + ' FAILURES'} "
      f"real_cases={len(results['real'])} finite_cases={len(results['finite'])} decodes={total_decodes} seconds={time.time() - t0:.1f}", flush=True)
sys.exit(1 if failures else 0)
