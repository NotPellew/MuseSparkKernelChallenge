"""sm_90a SASS audit of the o11a mkw kernels. Compiles, does not launch a timed kernel.

W128 S=8 (NCW=2, RW=1, NTMAX=128): XB=16384, STB=21504. Each mkw_gemm must show the wfirst
prologue (weight LDGSTS, then ACQBULK, then inter LDGSTS) and an ACQBULK before an EXIT
(the pdlx exit wait). mkw_split must not contain ACQBULK.

usage (under dev/gpurun; torch may init CUDA): python o14/dump_sass.py [cand_o11a_lab.py]
"""
from __future__ import annotations

import glob
import os
import re
import subprocess
import sys

os.environ["MOE_ARCH"] = "9.0"
os.environ["O11_SKIP_LAB"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(LAYER))
sys.path.insert(0, LAYER)

import local_check as lc  # noqa: E402

CAND = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "cand_o11a_lab.py")
AUDITOR = os.path.join(REPO, "problems", "moe_w4a16", "r19", "rev", "sass_mkw.py")
CUOBJ = os.environ.get("CUDA_HOME", "/usr/local/cuda-13.4") + "/bin/cuobjdump"
XB, STB = 16384, 21504


def kind(text):
    m = re.search(r"LDGSTS\S*\s+\[(R\d+)(?:\+(0x[0-9a-f]+))?\]", text)
    if not m:
        return None
    off = int(m.group(2), 16) if m.group(2) else 0
    return "W" if (off % STB) >= XB else "x"


def instructions(text):
    ins = []
    for line in text.splitlines():
        m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s*(.*?);", line)
        if m:
            ins.append((int(m.group(1), 16), m.group(2).strip()))
    return ins


def split_functions(sass):
    parts = re.split(r"\n(?=[ \t]*Function : )", sass)
    out = []
    for part in parts:
        m = re.search(r"Function : (\S+)", part)
        if m:
            out.append((m.group(1), part))
    return out


def main():
    mod = lc.load_module(CAND)
    ext = mod._mkw_build()
    bdir = mod._MKW["bdir"]
    sos = glob.glob(os.path.join(bdir, "*.so"))
    if not sos:
        print(f"FAIL no .so in {bdir}", flush=True)
        sys.exit(1)
    so = sos[0]
    print(f"[sass] {so} arch {mod._MKW.get('arch')} variants {len(mod._MKW_VARIANTS)}", flush=True)
    if mod._MKW.get("arch") != "90a":
        print(f"FAIL expected sm_90a, got {mod._MKW.get('arch')}", flush=True)
        sys.exit(1)
    if tuple(mod._MKW_VARIANTS[0][:4]) != (2, 1, 128, 8):
        print(f"FAIL expected W128 S=8, got {mod._MKW_VARIANTS}", flush=True)
        sys.exit(1)
    sass = subprocess.run([CUOBJ, "-sass", so], capture_output=True, text=True, check=True).stdout
    out_path = "/tmp/o11a_mkw_sm90a.sass"
    open(out_path, "w").write(sass)
    fns = split_functions(sass)
    gems = [(n, t) for n, t in fns if "mkw_gemm" in n]
    splits = [(n, t) for n, t in fns if "mkw_split" in n]
    print(f"[sass] functions {len(fns)} mkw_gemm {len(gems)} mkw_split {len(splits)} bytes {len(sass)}", flush=True)
    if len(gems) < 2 or len(splits) != 1:
        print("FAIL expected 2 mkw_gemm and 1 mkw_split", flush=True)
        sys.exit(1)
    bad = False
    for name, text in gems:
        path = f"/tmp/o11a_{abs(hash(name)) & 0xfffffff:07x}.sass"
        open(path, "w").write(text if text.endswith("\n") else text + "\n")
        print(f"\n[sass] auditor {name}", flush=True)
        proc = subprocess.run([sys.executable, AUDITOR, path, str(XB), str(STB)], text=True)
        ins = instructions(text)
        acq = [i for i, (_, t) in enumerate(ins) if "ACQBULK" in t]
        exits = [i for i, (_, t) in enumerate(ins) if re.search(r"\bEXIT\b", t)]
        wfirst = 0
        for i in acq:
            before = [kind(t) for _, t in ins[max(0, i - 80):i] if kind(t)]
            after = [kind(t) for _, t in ins[i + 1:i + 80] if kind(t)]
            if before and after and before[-1] == "W" and after[0] == "x":
                wfirst += 1
        exit_wait = False
        for i in exits:
            window = " ; ".join(t for _, t in ins[max(0, i - 6):i])
            if "ACQBULK" in window:
                exit_wait = True
        print(
            f"[sass] {name[-80:]} ins {len(ins)} ACQBULK {len(acq)} EXIT {len(exits)} "
            f"wfirst {wfirst} exit_wait {exit_wait}",
            flush=True,
        )
        if proc.returncode != 0 or len(acq) < 1 or len(exits) < 1 or wfirst < 4 or not exit_wait:
            bad = True
            print(f"FAIL {name}", flush=True)
    split_name, split_text = splits[0]
    split_ins = instructions(split_text)
    split_acq = sum(1 for _, t in split_ins if "ACQBULK" in t or "launch_dependents" in t)
    print(f"[sass] split ins {len(split_ins)} acq {split_acq}", flush=True)
    if split_acq != 0:
        bad = True
        print("FAIL mkw_split contains a griddep wait", flush=True)
    del ext
    print("SASS FAIL" if bad else "SASS OK", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
