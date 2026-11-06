#!/usr/bin/env python3
"""Seal the M0e v3 packet (stdlib only), from the repo root, ONLY after every test has run on the final bytes:

  python3 -I serving/m0e_20261105_v3/tools/seal_v3.py

Refuses unless: patch.diff is byte-identical to v2's and has md5 6afbe2f6...; stage 3's files (probe, scorer, manifests,
finalizer) are byte-identical to v2's; the v1 and v2 packets still match their own seals; the five tiny_muse tools still
have the bytes stage 2b was written and tested against; no __pycache__ exists here. Then writes PINS_m0e.md5 (every input
the launcher reads, repo-relative) and MD5SUMS_m0e (every file here except REPORT.md, STAGES.log, MD5SUMS_m0e and
tests/out/), verifies both, and prints the three seal md5s.
"""
import hashlib
import sys
from pathlib import Path

V3 = Path(__file__).resolve().parents[1]
REPO = V3.parents[1]
V2 = REPO / "serving/m0e_20261105_v2"
V1 = REPO / "serving/m0e_20261105"
REL = V3.relative_to(REPO)
PATCH_MD5 = "6afbe2f6bdd6579f4c71f4873abf3877"
SAME_AS_V2 = ["patch.diff", "box/m0e_probe.py", "box/m0e_score.py", "manifest/items.json", "manifest/fetch_plan.json",
              "manifest/tree_m0e.md5", "tools/finalize_bounds.py", "offline/qualify_offline.py", "DESIGN_m0e_selftest.md",
              "PR_DESCRIPTION.md"]
SEALS = {V1: {"PREREG_m0e.md": "58936cc66a758e6f051b2ee80c6f1ba8", "PINS_m0e.md5": "cdc3159e00e2ab93dca8d39631b91776",
              "MD5SUMS_m0e": "2cbaffd84b4c8784012c7602b84cf660"},
         V2: {"PREREG_m0e.md": "18c20788499d38620b383c73be8a4644", "PINS_m0e.md5": "596fb3efb60efb00c2abf73d7f95b5e4",
              "MD5SUMS_m0e": "a9cf4c0fdc7e7835b068e760c5a572e3"}}
TINY = {"serving/tools/tiny_muse/make_tiny.py": "a7bb80bd4f40d614bdb6f389384008be",
        "serving/tools/tiny_muse/st_io.py": "539a6f4bce55e4dce42498f91f6804c2",
        "serving/tools/tiny_muse/verify_tiny.py": "e816f34500faa1a023224ac586c635cd",
        "serving/tools/tiny_muse/launch_tiny.sh": "44852ff750c95e98c2c07e9dc50a9d77",
        "serving/tools/tiny_muse/client.py": "9d00f2b16c7a908e235ef6e8e4b593c2"}
REUSED = {"serving/m0_20261104_realprobe/box/realprobe.py": "29f0846e1981e24db25d4bfebb650044",
          "serving/m0_20261104_realprobe/box/rp_lib.sh": "229f9acb3c148d20e43a1de9ca89ea99",
          "serving/m0_20261104_realprobe/box/hfrange.py": "d6706adb16f4887b787fdba8154285ee",
          "serving/m0_20261104_realprobe/manifest/PINNED_MANIFEST.json": "657f5e2600cbbe3b0e8a7415843cbb17",
          "serving/m0_20261104_realprobe/manifest/tensor_map.json": "b1cd25ebb82868d3bd67919d941a0e88",
          "serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5": "bfbed17ce1f660494cc807be8ff92017",
          "serving/m0_20261104_realprobe/manifest/official/config.json": "961e27a14f54d7b350f56d8f9fec5512",
          "serving/m0_20261104_realprobe/manifest/official/hf_quant_config.json": "dd082323bf378986a402243f3e3e96a0",
          "serving/m0_20261104_gate/box/gate_lib.py": "610a74c0301c2bfc4a8379bdb484892e"}
OWN = ["PREREG_m0e.md", "patch.diff", "box/run_m0e.sh", "box/flow.sh", "box/detached.sh", "box/m0e_probe.py", "box/m0e_score.py",
       "box/stage2b_arm.py", "box/make_overlay_m0e.py", "box/stage2b_score.py", "box/stage2b_handoff.py", "box/verdicts.py",
       "box/idle_guard.sh",
       "box/operator/session.py", "box/operator/stop_plan.py", "tools/finalize_bounds.py", "manifest/items.json",
       "manifest/fetch_plan.json", "manifest/tree_m0e.md5", "manifest/a55ab7d5_files.txt", "manifest/a55ab7d5_symlinks.tsv",
       "manifest/base_a55ab7d5.md5", "manifest/base_a55ab7d5/python/sglang/srt/environ.py",
       "manifest/base_a55ab7d5/python/sglang/srt/layers/muse_spark_fp4_moe.py",
       "manifest/base_a55ab7d5/python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py"]


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def refuse(msg: str):
    raise SystemExit(f"REFUSED: {msg}")


def main() -> int:
    if md5(V3 / "patch.diff") != PATCH_MD5:
        refuse("patch.diff md5 is not 6afbe2f6...: a byte change restarts stage 1")
    for f in SAME_AS_V2:
        if (V3 / f).read_bytes() != (V2 / f).read_bytes():
            refuse(f"{f} differs from v2's (stage 3 must stay byte-identical)")
    for pkt, seals in SEALS.items():
        for name, want in seals.items():
            if md5(pkt / name) != want:
                refuse(f"{pkt.name}/{name} changed")
        for line in (pkt / "MD5SUMS_m0e").read_text().splitlines():
            h, f = line.split("  ", 1)
            if md5(pkt / f) != h:
                refuse(f"{pkt.name}/{f} changed")
    for f, want in TINY.items():
        if md5(REPO / f) != want:
            refuse(f"{f} is not the bytes stage 2b was tested against ({want})")
    for f, want in REUSED.items():
        if md5(REPO / f) != want:
            refuse(f"reused pin {f} changed")
    for line in (V3 / "manifest/base_a55ab7d5.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        if md5(V3 / "manifest/base_a55ab7d5" / f) != h:
            refuse(f"base original {f} differs from base_a55ab7d5.md5")
    if any(V3.rglob("__pycache__")):
        refuse("a __pycache__ directory exists in the packet")
    pins = ("".join(f"{md5(V3 / f)}  {REL / f}\n" for f in OWN) + "".join(f"{h}  {f}\n" for f, h in TINY.items())
            + "".join(f"{h}  {f}\n" for f, h in REUSED.items()))
    (V3 / "PINS_m0e.md5").write_text(pins)
    skip = {"REPORT.md", "MD5SUMS_m0e", "STAGES.log"}
    rows = sorted(str(p.relative_to(V3)) for p in V3.rglob("*") if p.is_file() and str(p.relative_to(V3)) not in skip
                  and not str(p.relative_to(V3)).startswith("tests/out/"))
    (V3 / "MD5SUMS_m0e").write_text("".join(f"{md5(V3 / r)}  ./{r}\n" for r in rows))
    for line in (V3 / "PINS_m0e.md5").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(REPO / f) == h, f
    for line in (V3 / "MD5SUMS_m0e").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert md5(V3 / f) == h, f
    print(f"patch {PATCH_MD5} (= v2's bytes); PINS {len(OWN) + len(TINY) + len(REUSED)} lines; MD5SUMS {len(rows)} files")
    for n in ("PREREG_m0e.md", "PINS_m0e.md5", "MD5SUMS_m0e"):
        print(f"{md5(V3 / n)}  {REL / n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
