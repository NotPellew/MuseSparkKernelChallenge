#!/usr/bin/env python3
"""Generate one hard5 copy per per-shape config variant.

Reads problems/moe_w4a16/rebase/cand_vj_hard5.py. Does not write that file.
Each copy changes one build's compile defines. The load_inline prefix stays
v216h5, so unchanged modules keep the hard5 cache key and the changed module
gets a new tag from its defines.
"""
import hashlib
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parents[1] / "rebase" / "cand_vj_hard5.py"
EXPECT = "b5569bc70a0da5ef1d3fef82457d7996"

MID = (
    "MID_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_SPLIT=1', '-DOKC_CPF=0', "
    "'-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', "
    "'-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2', '-DOKC_FINPF=1')"
)
TINY2 = (
    "TINY2_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', "
    "'-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', "
    "'-DOKC_WSBL=2', '-DOKC_WSBLK=1', '-DOKC_FINPF=1')"
)
MAIN = 'MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")'

FENCE_TOKENS = ("NP_READ_PROXY_FENCE", "NP_GLOBAL_PROXY_FENCE", "fence.proxy.async")

# Live on the shape's build. Dead or already-measured knobs are listed in HANDOFF.md.
VARIANTS = [
    {
        "name": "mid_ns2",
        "file": "cand_sw_mid_ns2.py",
        "bucket": "bs16",
        "build": "MID",
        "knob": "OKC_NS=2",
        "why": "Host forces NS=3. NS 4 and 5 were slower at every T<=16 shape (M-RINGNS). NS=2 is the untried shallower ring on the wait-led MID build.",
        "old": MID,
        "new": MID[:-1] + ", '-DOKC_NS=2')",
    },
    {
        "name": "mid_blk1",
        "file": "cand_sw_mid_blk1.py",
        "bucket": "bs16",
        "build": "MID",
        "knob": "OKC_WSBLK=1",
        "why": "bs8's TINY2 build won with WSBLK=1. MID copied bs1's WSBLK=2. Split jobs are at most 8 tokens, so the bs8 tail width is the untried cross.",
        "old": MID,
        "new": MID.replace("'-DOKC_WSBLK=2'", "'-DOKC_WSBLK=1'", 1),
    },
    {
        "name": "t2_ns2",
        "file": "cand_sw_t2_ns2.py",
        "bucket": "bs8",
        "build": "TINY2",
        "knob": "OKC_NS=2",
        "why": "Same untried shallower ring as mid_ns2, on the TINY2 build bs8 actually runs (WSBLK=1, CPF=0).",
        "old": TINY2,
        "new": TINY2[:-1] + ", '-DOKC_NS=2')",
    },
    {
        "name": "t2_f1",
        "file": "cand_sw_t2_f1.py",
        "bucket": "bs8",
        "build": "TINY2",
        "knob": "OKC_FAST1=1",
        "why": "FAST1=3 is a measured REAL LOSS (constant lane). FAST1=2 is current. FAST1=1 is the untried smaller preissue, and it still satisfies the WS requirement that FAST1 be on.",
        "old": TINY2,
        "new": TINY2.replace("'-DOKC_FAST1=2'", "'-DOKC_FAST1=1'", 1),
    },
    {
        "name": "wgs_gs1",
        "file": "cand_sw_wgs_gs1.py",
        "bucket": "bs32",
        "build": "WGS",
        "knob": "OKC_WGSGS=1",
        "why": "Commit group 4 serializes the N=16..32 wgmma variants at 96 registers (C7512). Group 2 shipped. Group 1 is the untried side and shrinks the af[] pipeline, so it should not spill.",
        "old": MAIN,
        "new": MAIN[:-1] + ', "-DOKC_WGSGS=1")',
    },
    {
        "name": "wgs_gb16",
        "file": "cand_sw_wgs_gb16.py",
        "bucket": "bs32",
        "build": "WGS",
        "knob": "OKC_GATHB=16",
        "why": "x gather sits on the bs32 first-weight wait. One row at a time was slower. 16 covers jobs above the average 8 tokens, which are the heavy ones. Drop if preflight spills or loses the CTA.",
        "old": MAIN,
        "new": MAIN[:-1] + ', "-DOKC_GATHB=16")',
    },
    {
        "name": "wgs_nx2",
        "file": "cand_sw_wgs_nx2.py",
        "bucket": "bs32",
        "build": "WGS",
        "knob": "OKC_WGSNX=2",
        "why": "x-ring depth is 3. A fourth slot does not fit (32 KB each, about 1 KB free under the smem cap). Depth 2 is the untried shallower x ring.",
        "old": MAIN,
        "new": MAIN[:-1] + ', "-DOKC_WGSNX=2")',
    },
    {
        "name": "wgs_re0",
        "file": "cand_sw_wgs_re0.py",
        "bucket": "bs32",
        "build": "WGS",
        "knob": "OKC_WGSREORD=0",
        "why": "Phase A currently starts on the trailing partial unit (OKC_WGSREORD=1, no cited measurement). Off is the untried order. The commit-group, gather-batch, and x-ring alternatives moved the WAR count, so this is the bs32 knob aimed at the tail without touching the arrive window.",
        "old": MAIN,
        "new": MAIN[:-1] + ', "-DOKC_WGSREORD=0")',
    },
]


def once(src, old, new, name):
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"{name}: anchor found {n} times")
    if old == new:
        raise SystemExit(f"{name}: replacement is a no-op")
    return src.replace(old, new, 1)


def main():
    raw = SRC.read_bytes()
    digest = hashlib.md5(raw).hexdigest()
    if digest != EXPECT:
        raise SystemExit(f"hard5 md5 {digest} != {EXPECT}")
    base = raw.decode()
    counts = {tok: base.count(tok) for tok in FENCE_TOKENS}
    if base.count("okc_moe_w4a16_v216h5_") != 1:
        raise SystemExit("extension prefix is not unique in hard5")
    manifest = []
    for spec in VARIANTS:
        out = once(base, spec["old"], spec["new"], spec["name"])
        header = (
            "# okc: problem=muse_moe_w4a16\n"
            f"# push-sweep {spec['name']}: {spec['build']} {spec['knob']} "
            f"for {spec['bucket']}. Generated copy of cand_vj_hard5.py. Not a submit file.\n"
        )
        if not out.startswith("# okc: problem=muse_moe_w4a16\n"):
            raise SystemExit(f"{spec['name']}: missing header")
        out = header + out.split("\n", 1)[1]
        for tok, n in counts.items():
            if out.count(tok) != n:
                raise SystemExit(f"{spec['name']}: {tok} count {out.count(tok)} != {n}")
        if out.count("okc_moe_w4a16_v216h5_") != 1:
            raise SystemExit(f"{spec['name']}: extension prefix changed")
        if spec["new"] not in out:
            raise SystemExit(f"{spec['name']}: new defines missing")
        dest = HERE / spec["file"]
        dest.write_text(out)
        rec = {
            "name": spec["name"],
            "file": spec["file"],
            "bucket": spec["bucket"],
            "build": spec["build"],
            "knob": spec["knob"],
            "why": spec["why"],
            "md5": hashlib.md5(out.encode()).hexdigest(),
            "screen": True,
        }
        manifest.append(rec)
        print(f"wrote {dest.name} md5={rec['md5']}")
    (HERE / "MANIFEST.json").write_text(json.dumps({"base": str(SRC), "base_md5": digest, "variants": manifest}, indent=2) + "\n")
    after = hashlib.md5(SRC.read_bytes()).hexdigest()
    if after != EXPECT:
        raise SystemExit("hard5 changed during generation")
    print(f"MANIFEST {len(manifest)} variants, hard5 unchanged {after}")


if __name__ == "__main__":
    main()
