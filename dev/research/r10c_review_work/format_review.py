import importlib.util
import json
import os
import sys
import time

import torch

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
sys.path.insert(0, ROOT)
import reference

CAND = os.path.join(ROOT, "dev/r10/cand_r10_c.py")
spec = importlib.util.spec_from_file_location("r10c_format_review", CAND)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

results = {"real": [], "finite": [], "guards": []}
failures = []


def original_bits(w):
    return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def decode_plane_storage(storage, q, n, k):
    """Independent logical-coordinate decoder; does not call candidate decode or packing helpers."""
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


def decode_lzk(w, enc):
    n, k = w.shape
    orig = original_bits(w)
    q = enc["q"]
    inw = window_masks(orig, q)
    planes = decode_plane_storage(enc["wz"], q, n, k)
    rec = enc["rec"]
    starts = rec[:, 128:145].long()
    count = starts[:, 16]
    slots = torch.arange(64, device=w.device)[None, :]
    valid = slots < count[:, None]
    packed_rc = rec[:, :64].long()
    local_rows = (packed_rc >> 16) & 0xFFFF
    cols = packed_rc & 0xFFFF
    csr_rows = (slots[:, :, None] >= starts[:, None, 1:17]).sum(-1)
    rows = torch.arange(n // 16, device=w.device)[:, None] * 16 + local_rows
    value_slots = rec[:, 64:128]
    problems = {
        "holes": int((planes < 0).sum()),
        "csr_start": int((starts[:, 0] != 0).sum()),
        "csr_nonmonotone": int((starts[:, 1:] < starts[:, :-1]).sum()),
        "csr_row_disagreement": int((valid & (local_rows != csr_rows)).sum()),
        "cap_violation": int((count > 64).sum()),
        "wide_exception_values": int((value_slots >> 16).ne(0).sum()),
        "record_count": abs(int(count.sum()) - int((~inw).sum())),
        "record_points_in_window": int(inw[rows[valid], cols[valid]].sum()) if enc["nexc"] else 0,
        "record_not_placeholder": int((planes[rows[valid], cols[valid]] != (q << 8)).sum()) if enc["nexc"] else 0,
        "plane_in_window_mismatch": int((planes[inw] != orig[inw]).sum()),
        "plane_placeholder_mismatch": int((planes[~inw] != (q << 8)).sum()),
    }
    decoded = planes.clone()
    decoded[rows[valid], cols[valid]] = value_slots[valid] & 0xFFFF
    problems["final_mismatch"] = int((decoded != orig).sum())
    return problems, {
        "elements": w.numel(), "q": q, "placeholder_exponent": 2 * q - 127,
        "exceptions": int((~inw).sum()), "max_exceptions_per_block": int(count.max()),
        "storage_bits_per_weight": (enc["wz"].numel() * 4 + rec.numel() * 4) * 8 / w.numel(),
    }


def decode_lskc(w, lc, bn=32, splits=4):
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
        "cap_violation": int(cap > 256),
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
    return problems, {
        "elements": w.numel(), "q": q, "placeholder_exponent": 2 * q - 127,
        "exceptions": nexc, "geometry": [bn, splits], "geometry_cap": cap,
        "storage_bits_per_weight": (lc["planes"].numel() + ent.numel() * 4 + off.numel() * 4) * 8 / w.numel(),
    }


def record(kind, label, problems, info):
    bad = {k: v for k, v in problems.items() if v}
    row = {"kind": kind, "label": label, **info, "problems": bad}
    results[kind].append(row)
    print(json.dumps(row), flush=True)
    if bad:
        failures.append(row)


def run_real(seed):
    weights = reference.generate_weights(seed)
    for layer in ("qkv_gate", "o", "pooler", "unpooler"):
        w = weights[layer]
        enc, why = mod._lzk_encode(w)
        if enc is None:
            record("real", f"seed{seed}/{layer}/lzk", {"encoder_rejected": 1, "reason": why}, {"elements": w.numel()})
        else:
            problems, info = decode_lzk(w, enc)
            record("real", f"seed{seed}/{layer}/lzk", problems, info)
            del enc
        lc, why = mod._lskc_pack(w)
        if lc is None:
            record("real", f"seed{seed}/{layer}/lskc", {"encoder_rejected": 1, "reason": why}, {"elements": w.numel()})
        else:
            problems, info = decode_lskc(w, lc)
            record("real", f"seed{seed}/{layer}/lskc", problems, info)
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


def run_finite():
    w = finite_matrix()
    enc, why = mod._lzk_encode(w)
    if enc is None:
        record("finite", "all-65280/lzk", {"encoder_rejected": 1, "reason": why}, {"elements": w.numel()})
    else:
        problems, info = decode_lzk(w, enc)
        info["finite_patterns_present"] = 65280
        record("finite", "all-65280/lzk", problems, info)
        del enc
    torch.cuda.empty_cache()
    lc, why = mod._lskc_pack(w)
    if lc is None:
        record("finite", "all-65280/lskc", {"encoder_rejected": 1, "reason": why}, {"elements": w.numel()})
    else:
        problems, info = decode_lskc(w, lc)
        info["finite_patterns_present"] = 65280
        record("finite", "all-65280/lskc", problems, info)
        del lc
    del w
    torch.cuda.empty_cache()


def forced_window(q):
    bits = torch.full((256, 1024), ((q + 7) << 8) | 0x55, dtype=torch.int32, device="cuda")
    return bits.to(torch.int16).view(torch.bfloat16)


def run_guards():
    for q in (1, 13, 14, 63, 64, 119):
        w = forced_window(q)
        enc, whyz = mod._lzk_encode(w)
        lc, whyc = mod._lskc_pack(w)
        expected = -100 <= 2 * q - 127 <= 0
        for name, packed, why in (("lzk", enc, whyz), ("lskc", lc, whyc)):
            problems = {}
            if expected and packed is None:
                problems["unexpected_plain"] = 1
            if not expected and packed is not None:
                problems["unexpected_pack"] = 1
            if packed is not None and packed["q"] != q:
                problems["wrong_q"] = int(packed["q"])
            record("guards", f"window/q{q}/{name}", problems,
                   {"expected_pack": expected, "packed": packed is not None, "reason": why})
        del w, enc, lc
    base = forced_window(54)
    for name, value in (("inf", float("inf")), ("-inf", float("-inf")), ("nan", float("nan"))):
        w = base.clone()
        w[7, 11] = value
        enc, whyz = mod._lzk_encode(w)
        lc, whyc = mod._lskc_pack(w)
        for fmt, packed, why in (("lzk", enc, whyz), ("lskc", lc, whyc)):
            record("guards", f"{name}/{fmt}", {} if packed is None and "non-finite" in why else {"bad_guard": 1},
                   {"packed": packed is not None, "reason": why})
        del w, enc, lc
    print("GUARDS_DONE", flush=True)


t0 = time.time()
for seed in (5151, 1234):
    print(f"REAL_SEED {seed}", flush=True)
    run_real(seed)
print("FINITE_BEGIN", flush=True)
run_finite()
print("GUARDS_BEGIN", flush=True)
run_guards()
results["seconds"] = time.time() - t0
results["failures"] = len(failures)
out = os.path.join(os.path.dirname(__file__), "format_results.json")
with open(out, "w") as f:
    json.dump(results, f, indent=2)
print(f"FORMAT_REVIEW {'ALL OK' if not failures else str(len(failures)) + ' FAILURES'} seconds={time.time() - t0:.1f}", flush=True)
sys.exit(1 if failures else 0)
