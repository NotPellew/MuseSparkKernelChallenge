#!/usr/bin/env python3
"""stack10 = stack9 (stack9/cand_stack9.py 79af7d41, md5-checked) + V1z (Rethinking Opus, dev/research/moe_ideas_2026-10-29/
Opus.md section 6; edits opus_scratch/v1z/edit{1,2,3}*.txt, applied verbatim).

V1z: the WS tiny MoE builds reserve only the skinny ring as dynamic shared memory (OKC_SKSM), so the carveout drops
228 -> 164 KB and L1 grows 28 -> 92 KB (their MEASURED probe: 214,912 -> 147,328 B for TINY2 / MID).
- Applied to MOE_TINY2_DEFINES (T 5..8) and MOE_MID_DEFINES (T 9..16) only. TINY (T <= 4) is unchanged, so its
  cached build stays byte-identical.
- Device code is untouched (the define only changes the host's okc_smem_bytes), but the module names gain
  okc_sksm1, so TINY2 / MID rebuild.
- Safety (DERIVED from source, my check): in the WS tiny builds every shared-memory access stays inside
  base + OKC_NS * UNIT_BYTES (= xa at SKT == 8). The fat path traps (nF > 0 -> __trap); the second x region
  (x1s = xbuf + OKC_NS * UNIT_BYTES) is used only when OKC_SKT > 8, and WS requires SKT == 8; the WS helper and the
  FAST1 pre-issue (<= OKC_FAST1 = 2 slots) write ring slots < OKC_NS.
bfp / attention / TINY builds = stack9's. The MoE module names over 190 characters get a hashed tail (CPython's 200-character
PyInit lookup; the okc_sksm1 names are 202 characters and failed to import). usage: python3 problems/decode_layer/stack/stack10/make_stack10.py
"""
import hashlib
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
BASE = HERE.parent / "stack9" / "cand_stack9.py"
BASE_MD5 = "79af7d41074e2750aeb8953ae4823312"
OUT = HERE / "cand_stack10.py"
V1Z = HERE.parents[3] / "dev/research/moe_ideas_2026-10-29/opus_scratch/v1z"

EDITS = {"edit1_cuda_macro.txt": "85073cb4", "edit2_okc_smem_bytes.txt": "c01f94ae", "edit3_python_defines.txt": "f8f6636b"}
for _f, _m in EDITS.items():   # the forwarded edits, pinned
    assert hashlib.md5((V1Z / _f).read_bytes()).hexdigest().startswith(_m), f"{_f} changed"
E1 = (V1Z / "edit1_cuda_macro.txt").read_text()
E2 = (V1Z / "edit2_okc_smem_bytes.txt").read_text()
E3 = (V1Z / "edit3_python_defines.txt").read_text()

PATCHES = [
    # edit 1: the OKC_SKSM define block after the WS / SKT static_assert (cand_stack9.py:5684)
    ('static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");\n',
     'static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");\n' + E1),
    # edit 2: okc_smem_bytes returns base + xa for the WS tiny builds (before cand_stack9.py:9053)
    ("  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;\n"
     "  return base + (xa > xb ? xa : xb);\n",
     "  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;\n" + E2 +
     "  return base + (xa > xb ? xa : xb);\n"),
    # edit 3: TINY2 / MID defines (after cand_stack9.py:9208)
    ("MOE_MID_MAX_M = 16\n", E3 + "MOE_MID_MAX_M = 16\n"),
    # stack10 fix (MEASURED in the judge image): the okc_sksm1 tag makes the MID / TINY2 module names 202 characters;
    # CPython looks up "PyInit_" + the name cut to 200 characters ("%.20s_%.200s"), so the import fails ("dynamic module
    # does not define module export function"). Names over 190 characters get a hashed tail; all shorter names (TINY,
    # main, attention, bfp) are unchanged, so their cached builds stay.
    ("        _MA_EXTS[defines] = load_inline(\n"
     "            name=f\"np2rrw_dl_okc_moe_w4a16_v216x_ur_s8b_{tag}_sm{arch}\",   # NotPellew h1 K4\n",
     "        _nm = f\"np2rrw_dl_okc_moe_w4a16_v216x_ur_s8b_{tag}_sm{arch}\"\n"
     "        if len(_nm) > 190:   # stack10: CPython's PyInit lookup cuts module names at 200 characters\n"
     "            _nm = _nm[:170] + \"_\" + hashlib.sha256(_nm.encode()).hexdigest()[:12]\n"
     "        _MA_EXTS[defines] = load_inline(\n"
     "            name=_nm,   # NotPellew h1 K4 (stack10: length-guarded)\n"),
]


def main():
    s = BASE.read_text()
    assert hashlib.md5(s.encode()).hexdigest() == BASE_MD5, "stack9/cand_stack9.py is not the expected base"
    head, rest = s.split("\n", 1)
    assert head.startswith("# okc: problem=muse_decode_layer")
    s = head + "\n# stack10 = stack9 + V1z (WS tiny MoE builds TINY2 / MID: skinny-only dynamic smem) (stack/stack10/make_stack10.py)\n" + rest
    for old, new in PATCHES:
        n = s.count(old)
        assert n == 1, (n, old[:90])
        s = s.replace(old, new)
    OUT.write_text(s)
    print(f"wrote {OUT} ({len(PATCHES)} patches) md5 {hashlib.md5(s.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
