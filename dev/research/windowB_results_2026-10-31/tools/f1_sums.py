#!/usr/bin/env python3
"""F1 boundary roll-up from f1_per_kernel.json. Valid only where the role positions are unambiguous (pre-pooler sum < 30 us = o + boundary1 only);
other shapes (T=32: more attn-role kernels / a separate router kernel) are marked 'roll-up not valid, see f1_per_kernel.md'."""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[1]
res = json.load(open(R / "f1_per_kernel.json"))
by = {}
for r in res:
    by.setdefault(r["shape"], {})[r["tag"]] = r
L = ["| shape | variant | span | o + boundary1 (pre-pooler) | post-MoE (unpooler [+ boundary2]) | fill node before qkv | moe | pooler |", "|---|---|---|---|---|---|---|---|"]
for shape, d in by.items():
    lab = shape.split(", ctx")[0].replace("batch ", "b") + (" sliding" if "sliding" in shape else " full") + (" verify(q8)" if "q_len 8" in shape else " decode")
    ok = True
    rows = []
    for tag in ["f2_np2c", "f2_np2d", "f2_np2f", "f2_np2cb"]:
        ks = d[tag]["kernels"]
        try:
            ia = max(i for i, k in enumerate(ks) if k["role"] == "attn"); ip = min(i for i, k in enumerate(ks) if k["role"] == "pooler")
            im = min(i for i, k in enumerate(ks) if k["role"] == "moe")
        except ValueError:
            ok = False; break
        pre = sum(k["dur_med_us"] for k in ks[ia + 1:ip]); post = sum(k["dur_med_us"] for k in ks[im + 1:])
        if pre >= 30 or ip > im:
            ok = False; break
        oth = sum(k["dur_med_us"] for k in ks[:ia] if k["role"] != "qkv")
        rows.append(f"| {lab} | {tag[3:]} | {d[tag]['span_med_us']:.1f} | {pre:.2f} | {post:.2f} | {oth:.2f} | {ks[im]['dur_med_us']:.2f} | {ks[ip]['dur_med_us']:.2f} |")
    L += rows if ok else [f"| {lab} | (all) | | roll-up not valid for this shape (role positions ambiguous), see f1_per_kernel.md | | | | |"]
(R / "f1_boundary_sums.md").write_text("# F1 boundary roll-up (MEASURED; plain node durations, script tools/f1_sums.py from f1_per_kernel.json)\n\n"
    "pre-pooler = kernels between the last attn-role kernel and the pooler (o + boundary1; np2f's fold absorbs boundary1 into o); post-MoE = every kernel after the MoE "
    "(unpooler [+ boundary2]); fill = np2f's `vectorized_elementwise` node before qkv. Durations are NOT rule A/B (PDL overlap unresolved). The 'unmapped' role the table shows "
    "for the np2d/np2f post-MoE kernel is the folded unpooler (sk2 key differs from np2c: positional inference, CLAIMED).\n\n" + "\n".join(L) + "\n")
print("\n".join(L))
