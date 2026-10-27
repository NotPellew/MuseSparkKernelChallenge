"""o10i (decode round 13) = o10h with the layer's MoE block (r17_fe kernels) replaced by the MoE track's r18_fb kernels
(o13/make_r18ms.py: cand_r18_fb.py md5 4b2445a9, pinned o13/ms_snapshot_r18fb.py; exact-file check e5a844c557104e52
1.900x vs r17_fe's 1.779x; Opus + Kimi pre-submit CLEAN) with everything else untouched:
  * L13 code layout (lossless, bit-identical fragments, 9 integer ops per q-word instead of 11) for every MS kernel;
  * a2 (adaptive 16-token tiles) K1 + K2 at buckets 32 / 128; bucket 8 = K1 with 2 k-slices; new bucket 4 = r17's bucket 8;
  * the layer keeps its own tables: per-T plans (DEFAULT_PLANS / O9H_PLANS / O10F_PLANS), the DF self-check, the rdy
    counters, DF only between two DFL builds, the BF16 post-expert norm weight, the prepare-budget admission;
  * the LAB13 winner of round 10 is re-applied to the new table: bucket 16 keeps DF off (pdl field 1, same DFL kernels)
    unless --b16-dfl; further per-bucket winners of the o13 lab come in as flags (see FLAGS below).
Build estimate: the MS build has 14 variants instead of 13 (K1: bs1 / bs4+16 / bs8 / a2 (bs32+128) / a4 (bs256) = 5,
K2: bs1 / bs4+8 / bs16 / a2 / bs256 = 5, + 4 fallback variants; r17: 5 + 4 + 4 = 13): PREP_EST_S["ms"] scaled by the
measured cold sm_90a compile-time ratio (o13/time_builds_o13.log) + the DF check's extra bucket 4.
usage: python o13/make_o10i.py <cand_o10h_frozen.py | cand_o10h_cz_frozen.py> <out.py> [--b16-dfl] [--est-ms S]"""
import hashlib
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASES = {"ef6539b6e0df77ad46238034eaaaa366": "cz", "f504dd350b0113c909500b45e8fd987f": "plain"}
EST_MS = 59.0  # PREP_EST_S["ms"] (o10h: 55.0 for 13 variants, judge slow node 51.8 s measured); see the docstring


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:160])
    return s.replace(old, new)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    base_path, out_path = args[:2]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    est = EST_MS
    for i, a in enumerate(sys.argv):
        if a == "--est-ms":
            est = float(sys.argv[i + 1])
    kind = BASES.get(hashlib.md5(open(base_path, "rb").read()).hexdigest())
    assert kind, "base is not cand_o10h_cz_frozen.py / cand_o10h_frozen.py"
    tmp = tempfile.mktemp(suffix=".py")
    subprocess.run([sys.executable, os.path.join(HERE, "o13", "make_r18ms.py"), base_path, tmp], check=True)
    src = open(tmp).read()
    os.unlink(tmp)

    # ---- round-10 LAB13 winner re-applied: DF off at bucket 16 (same DFL kernels, pdl field 1)
    if "--b16-dfl" not in flags:
        src = rep(src, "    16: ((8, 4, 2, 1, 67110913, 0, 2), 2, (8, 2, 2, 1, 67127809, 0, 2), 2, 163),\n",
                  "    16: ((8, 4, 2, 1, 67110913, 0, 2), 2, (8, 2, 2, 1, 67127809, 0, 2), 2, 1),  # o10f: DF off (LAB13 R11-1)\n")

    # ---- prepare-budget estimate for the 14-variant MS build
    src = rep(src, '''    "ms": 55.0, "lsk"''', f'''    "ms": {est}, "lsk"''')

    src = rep(src, '''Frozen: TUNE = False uses the plans of check 992e125e98454438's in-prepare sweep (DEFAULT_PLANS below).
''', '''Round o10i (o13/make_o10i.py): o10h with the MoE track's r18_fb kernels in place of r17_fe (cand_r18_fb.py, check
e5a844c557104e52 1.900x vs 1.779x): the NVFP4 code bits re-placed within each 32-bit word (lossless, bit-identical
fragments, 9 integer ops per q-word instead of 11), adaptive 16-token tiles at buckets 32 / 128, a K1 with 2 k-slices at
bucket 8, a new bucket 4. The layer's own plans, DF self-check and prepare-budget admission are unchanged.

Frozen: TUNE = False uses the plans of check 992e125e98454438's in-prepare sweep (DEFAULT_PLANS below).
''')
    open(out_path, "w").write(src)
    print("wrote", out_path, kind, hashlib.md5(src.encode()).hexdigest())


main()
