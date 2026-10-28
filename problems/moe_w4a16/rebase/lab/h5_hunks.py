#!/usr/bin/env python3
"""Per-hunk A/B of MoE hard5's remaining np1b items against the unmodified base.

Labs only. Does not edit cand_vj_hard5.py, does not exact-check, does not freeze.
K1 (non-aligned barrier.sync WS_JOIN) stays in every copy. The cp.async x-stage
fence stays. The read-only consumer macro stays: on CUDA 13.0 that macro is still
asm volatile("" ::: "memory"), so a residual loss after these hunks is that asm plus K1.

Hunks (B), A = cand_vj_base.py. Ratio B/A < 1 means the stripped file is faster than base.
  nok6    delete the four NP_GLOBAL_PROXY_FENCE() calls. On CUDA 13.0 the macro is
          do {} while (0), not fence.proxy.async.global. The 13.4 cubin's
          FENCE.VIEW.ASYNC.G count is the other branch, not this judge binary.
  nok7    delete the nj==0 early return in wgs_range.
  nocoop  g_okc_coop default 0 and okc_set_coop(0). Launch code stays.
  nosync  delete the one __syncwarp base does not have (WGS last load group, after
          the read fence). The 13.4 TINY +20 IMAD.MOV / +8 WARPSYNC.COLLECTIVE have
          no separate source line; this hunk does not invent one.

usage (repo root, on the H200): python3 problems/moe_w4a16/rebase/lab/h5_hunks.py [nok6 nok7 ...]
--generate-only writes the lab copies and does not run vj_ab.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HARD5 = ROOT / "problems" / "moe_w4a16" / "rebase" / "cand_vj_hard5.py"
LAB = ROOT / "problems" / "moe_w4a16" / "rebase" / "lab" / "h5hunks"
OUT = ROOT / "problems" / "moe_w4a16" / "rebase" / "ab_hard5" / "hunks"
CP_ASYNC = 'asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");  // cp.async x writes'
K1_ASM = 'asm volatile("barrier.sync 2, %0;\\n" ::"n"(NTL) : "memory")'
K7 = "  if (nj == 0) { g0 = g1 = 0; return; }   // NotPellew np1b K7: an empty chunk has no stages (S.jC[0] is unset)\n"
K6_LINES = (
    "      NP_GLOBAL_PROXY_FENCE();  // NotPellew np1b K6: after the acquire of xready / doneAs, before the TMA read\n",
    "  NP_GLOBAL_PROXY_FENCE();  // NotPellew np1b K6: this thread's xA stores -> the x-producer's TMA reads\n",
    "  if (!PB) NP_GLOBAL_PROXY_FENCE();  // NotPellew np1b K6: this thread's xB stores -> phase B's TMA reads\n",
    "    NP_GLOBAL_PROXY_FENCE();  // NotPellew np1b K6: this thread's xB stores -> phase B's TMA reads\n",
)
SYNC_OLD = (
    "      } else {   // NotPellew h1 K2: every lane fences its code / scale loads, then lane 0 releases the slot\n"
    "        NP_READ_PROXY_FENCE();\n"
    "        __syncwarp();\n"
    "        if (lane == 0) mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free\n"
)
SYNC_NEW = (
    "      } else {   // NotPellew h1 K2: every lane fences its code / scale loads, then lane 0 releases the slot\n"
    "        NP_READ_PROXY_FENCE();\n"
    "        if (lane == 0) mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free\n"
)
ANCHOR = "okc_moe_w4a16_v216h5_"
NAMES = {
    "nok6": "okc_moe_w4a16_v216h5k6_",
    "nok7": "okc_moe_w4a16_v216h5k7_",
    "nocoop": "okc_moe_w4a16_v216h5nc_",
    "nosync": "okc_moe_w4a16_v216h5ns_",
}
BLURBS = {
    "nok6": "LAB. Four NP_GLOBAL_PROXY_FENCE() calls removed. On CUDA 13.0 those calls are do {} while (0). K1 stays.",
    "nok7": "LAB. wgs_range nj==0 early return removed. K1 stays. K6 calls stay.",
    "nocoop": "LAB. g_okc_coop and okc_set_coop forced to 0. Launch code stays. K1 stays.",
    "nosync": "LAB. The WGS __syncwarp base does not have is removed. TINY IMAD/WARPSYNC extras have no separate source line. K1 stays.",
}


def once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected 1 occurrence, found {n}")
    return text.replace(old, new, 1)


def banner(name: str, text: str) -> str:
    line = "# okc: problem=muse_moe_w4a16\n"
    if not text.startswith(line):
        raise SystemExit(f"{name}: missing okc header")
    note = (
        f"# {BLURBS[name]} Not a submit file. Not frozen. No exact check.\n"
        "# Attribution copy of cand_vj_hard5.py. The cp.async x fence stays.\n"
    )
    text = line + note + text[len(line):]
    return once(text, ANCHOR, NAMES[name], f"{name} anchor")


def build(src: str) -> dict[str, str]:
    if src.count(K1_ASM) != 1:
        raise SystemExit("hard5 K1 barrier.sync asm count is not 1; refusing to copy")
    if src.count(CP_ASYNC) != 1:
        raise SystemExit("hard5 cp.async x fence count is not 1")
    if src.count("NP_READ_PROXY_FENCE();") != 6:
        raise SystemExit(f"hard5 read-fence calls {src.count('NP_READ_PROXY_FENCE();')} != 6")
    syncs = src.count("__syncwarp();")
    out = {}

    nok6 = src
    for line in K6_LINES:
        nok6 = once(nok6, line, "", "nok6 " + line.strip()[:40])
    if "NP_GLOBAL_PROXY_FENCE();" in nok6:
        raise SystemExit("nok6 still has a global-fence call")
    if "NP_GLOBAL_PROXY_FENCE()" not in nok6:
        raise SystemExit("nok6 deleted the macro define")
    out["nok6"] = banner("nok6", nok6)

    out["nok7"] = banner("nok7", once(src, K7, "", "nok7"))

    nc = once(src, "static int g_okc_coop = 1;\n", "static int g_okc_coop = 0;\n", "nocoop default")
    nc = once(nc, "_EXTS[defines].okc_set_coop(1)", "_EXTS[defines].okc_set_coop(0)", "nocoop call")
    if "g_okc_coop" not in nc or "if (g_okc_coop)" not in nc:
        raise SystemExit("nocoop removed the launch branch")
    out["nocoop"] = banner("nocoop", nc)

    ns = once(src, SYNC_OLD, SYNC_NEW, "nosync")
    if ns.count("__syncwarp();") != syncs - 1:
        raise SystemExit(f"nosync syncwarp count {ns.count('__syncwarp();')} != {syncs - 1}")
    out["nosync"] = banner("nosync", ns)

    for name, text in out.items():
        if not text.startswith("# okc: problem=muse_moe_w4a16\n"):
            raise SystemExit(f"{name}: okc header moved")
        if text.count(CP_ASYNC) != 1:
            raise SystemExit(f"{name}: cp.async x fence count changed")
        if text.count(K1_ASM) != 1:
            raise SystemExit(f"{name}: K1 changed")
        if "bar.sync 2," in text:
            raise SystemExit(f"{name}: K1 reverted to bar.sync")
        if text.count("NP_READ_PROXY_FENCE();") != 6:
            raise SystemExit(f"{name}: read-fence call count changed")
        if f'name=f"{NAMES[name]}{{tag}}_sm{{arch}}"' not in text:
            raise SystemExit(f"{name}: extension rename failed")
        if ANCHOR + "{tag}" in text:
            raise SystemExit(f"{name}: still uses the hard5 extension name")
    return out


def write_labs(variants: dict[str, str]) -> dict[str, Path]:
    LAB.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, text in variants.items():
        path = LAB / f"{name}.py"
        if path.resolve() == HARD5.resolve():
            raise SystemExit("refusing to write onto hard5")
        path.write_text(text, encoding="utf-8")
        digest = hashlib.md5(text.encode()).hexdigest()
        print(f"HUNK_WROTE {path} md5 {digest} bytes {path.stat().st_size}", flush=True)
        paths[name] = path
    return paths


def main(argv: list[str]) -> int:
    generate_only = "--generate-only" in argv
    names = [a for a in argv if a != "--generate-only"]
    if not names:
        names = ["nok6", "nok7", "nocoop", "nosync"]
    unknown = [n for n in names if n not in NAMES]
    if unknown:
        raise SystemExit(f"unknown hunk {unknown}; choices {list(NAMES)}")
    src = HARD5.read_text(encoding="utf-8")
    variants = build(src)
    paths = write_labs(variants)
    if generate_only:
        print("HUNK_GENERATE_ONLY", flush=True)
        return 0
    os.chdir(ROOT)
    cmd = [
        sys.executable, "-u", "dev/tools/vj_ab.py", "hunks", "moe",
        "--blocks", "5", "--reps", "24",
        "--outdir", str(OUT),
    ]
    for name in names:
        cmd += ["--hunk", f"{name}={paths[name]}"]
    print("HUNK_AB " + " ".join(cmd), flush=True)
    print("HUNK_READ ratio B/A < 1 means the stripped file is faster than base. Labs only. No exact check.", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
