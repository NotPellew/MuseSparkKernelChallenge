"""Generate cand_hard3_pf2.py from cand_hard3_pf.py: routing-only correctness fix (team NotPellew, 2026-11-02).

B1 (Kimi REVIEW2_kimi.md, inherited from hard3/vjeux): the flat kernel attn_kernel<L, true, 0> (full layers with
more than one request) builds a per-CTA segment list capped at MAXSEG = 64 entries (CUDA :775) and silently drops
the rest: lost keys and lost new-cache writes for B > 64. A CTA's list holds at most one segment per request, so
B <= MAXSEG makes every list complete for every input; B = 65 can truncate (pf2/flat_partition_model.py). pf2
sends full layers with B > 64 to the existing PyTorch _fallback (same SGLang BF16 boundaries, F7). G2 adds a
shape-only int32 key-space bound to _fits. The CUDA source is unchanged except its load_inline name, so every shape
with B <= 64 (all scored and test shapes) launches the same kernels with the same plans as pf.
Run:  python3 -I problems/attention_decode/finalpush_20261102/make_hard3_pf2.py
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "cand_hard3_pf.py")
BASE_MD5 = "65c461b3e9946a845ab79a3afce69fc8"
OUT = os.path.join(HERE, "cand_hard3_pf2.py")

HDR_ANCHOR = "#   load_inline name okc_attn_v298h3pf.\n"
HDR = HDR_ANCHOR + '''# ---- hard3_pf2 (make_hard3_pf2.py from hard3_pf md5 65c461b3): routing-only correctness fix, CUDA unchanged:
#   B1 full layers with more than MAXSEG = 64 requests take the PyTorch _fallback: the flat kernel's per-CTA segment
#      list holds 64 entries and silently dropped keys and new-cache writes beyond (inherited from vjeux / hard3).
#   G2 _fits also bounds the int32 key space the kernels index (flat prefix sums, per-request split ranges).
#   Every shape with batch <= 64 (all scored and test shapes) runs the same kernels and plans as hard3_pf.
#   load_inline name okc_attn_v298h3pf2.
'''

EDITS = [
    (HDR_ANCHOR, HDR),
    ('        name=f"okc_attn_v298h3pf{tag}_{arch}",\n',
     '        name=f"okc_attn_v298h3pf2{tag}_{arch}",\n'),
    # B1 bound, tied to the CUDA constant
    ("_TUNED = {\n",
     "# NotPellew pf2 B1: the flat kernel (full layers, more than one request) gives each CTA a segment list of at most\n"
     "# MAXSEG entries (CUDA constant above), one per request its key range touches, and silently dropped the rest\n"
     "# (lost keys and new-cache writes). Lists are complete for every input iff batch <= MAXSEG; larger full-layer\n"
     "# batches take the PyTorch _fallback (shape-only routing, no input-value branch).\n"
     "_MAXSEG = 64\n"
     "assert CUDA_SRC.count(f\"constexpr int MAXSEG = {_MAXSEG};\") == 1, \"_MAXSEG must equal the CUDA MAXSEG\"\n"
     "\n"
     "\n"
     "def _flat_complete(cfg):\n"
     "    \"\"\"False when the plan would pick the flat kernel with more requests than its segment lists hold.\"\"\"\n"
     "    return bool(cfg[\"window\"]) or cfg[\"batch\"] <= _MAXSEG\n"
     "\n"
     "\n"
     "_TUNED = {\n"),
    # G2 int32 key space
    ("    return (data[\"qkv\"].numel() < (1 << 31) and data[\"page_table\"].numel() < (1 << 31) and out_elems < (1 << 31))\n",
     "    # NotPellew pf2 G2: the kernels index keys in int32 (flat prefix sums over all requests plus (B - 1) * SEGK\n"
     "    # virtual keys, SEGK <= 600; per-request seq + L and split * chunk). Bound the keys the page table can describe.\n"
     "    keys = cfg[\"batch\"] * (data[\"page_table\"].shape[1] * cfg[\"page_size\"] + cfg[\"q_len\"]) + (cfg[\"batch\"] - 1) * 600\n"
     "    return (data[\"qkv\"].numel() < (1 << 31) and data[\"page_table\"].numel() < (1 << 31) and out_elems < (1 << 31)\n"
     "            and keys < (1 << 31))\n"),
    # routing
    ("    if not _supported(data[\"config\"]) or not _fits(data):\n        return _fallback(data)\n",
     "    if not _supported(data[\"config\"]) or not _fits(data) or not _flat_complete(data[\"config\"]):   # (pf2 B1)\n"
     "        return _fallback(data)\n"),
]


def main():
    src = open(BASE, encoding="utf-8").read()
    md5 = hashlib.md5(src.encode("utf-8")).hexdigest()
    if md5 != BASE_MD5:
        sys.exit(f"base md5 {md5} != {BASE_MD5}")
    for old, new in EDITS:
        n = src.count(old)
        if n != 1:
            sys.exit(f"anchor count {n} != 1: {old[:80]!r}")
        src = src.replace(old, new, 1)
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists; refusing to overwrite")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(src)
    print("wrote", OUT, hashlib.md5(src.encode("utf-8")).hexdigest())


if __name__ == "__main__":
    main()
