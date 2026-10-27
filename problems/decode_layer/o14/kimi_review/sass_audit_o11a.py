import os
import re
import subprocess
import sys
from pathlib import Path

os.environ["MOE_ARCH"] = "9.0"
os.environ["O11_SKIP_LAB"] = "1"

ROOT = Path(__file__).resolve().parents[4]
LAYER = ROOT / "problems" / "decode_layer"
OUT = LAYER / "o14" / "kimi_review"
sys.path.insert(0, str(LAYER))
import local_check as lc

CUOBJ = "/usr/local/cuda-13.4/bin/cuobjdump"


def dump(ext, path):
    sass = subprocess.run([CUOBJ, "-sass", ext.__file__], check=True, capture_output=True, text=True).stdout
    path.write_text(sass)
    return sass


def functions(sass, needle):
    out = {}
    for part in re.split(r"\n(?=\s*Function : )", sass):
        m = re.search(r"Function : (\S+)", part)
        if not m or needle not in m.group(1):
            continue
        ins = [(int(a, 16), t.strip()) for a, t in re.findall(r"/\*([0-9a-f]{4,})\*/\s+([^;]*);", part)]
        out[m.group(1)] = ins
    return out


def compare_maps(old, new, label):
    assert old and new, (label, len(old), len(new))
    assert set(old) == set(new), (label, set(old) ^ set(new))
    bad = [n for n in old if old[n] != new[n]]
    print(f"{label}: {len(old)} functions, instruction-identical={not bad}")
    if bad:
        for n in bad[:3]:
            a, b = old[n], new[n]
            i = next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), min(len(a), len(b)))
            print("MISMATCH", n, "index", i, "old", a[i:i+1], "new", b[i:i+1], "lengths", len(a), len(b))
    assert not bad, label


def run_audit(script, sass, path_sensitive_k2=True):
    p = subprocess.run([sys.executable, str(script), str(sass)], check=True, capture_output=True, text=True)
    print(p.stdout, end="")
    assert "UNORDERED" not in p.stdout, script
    if path_sensitive_k2:
        assert "NOT ORDERED" not in p.stdout, script


def main():
    old = lc.load_module(str(LAYER / "cand_o10k_frozen.py"))
    new = lc.load_module(str(LAYER / "cand_o11a_frozen.py"))

    old_ms = dump(old._ms_build_ext(), OUT / "ms_o10k_sm90.sass")
    new_ms = dump(new._ms_build_ext(), OUT / "ms_o11a_sm90.sass")
    compare_maps(functions(old_ms, "moe_gemm"), functions(new_ms, "moe_gemm"), "MS board/cold kernels o10k vs o11a")
    run_audit(ROOT / "problems" / "moe_w4a16" / "r18" / "rev" / "sass_audit.py", OUT / "ms_o11a_sm90.sass",
              path_sensitive_k2=False)
    run_audit(LAYER / "o13" / "sass_audit_k2.py", OUT / "ms_o11a_sm90.sass")
    run_audit(LAYER / "o13" / "sass_prewait.py", OUT / "ms_o11a_sm90.sass")

    old_swv = dump(old._swv_module(), OUT / "swv_o10k_sm90a.sass")
    new_swv = dump(new._swv_module(), OUT / "swv_o11a_sm90a.sass")
    of = functions(old_swv, "wv9_kernel")
    nf = functions(new_swv, "wv9_kernel")
    board = [(64, 6, 2, 1, 0), (128, 4, 2, 0, 0), (128, 4, 2, 1, 32)]
    om, nm = {}, {}
    for cfg in board:
        pat = "wv9_kernelILi" + "ELi".join(str(x) for x in cfg) + "E"
        o = {n: v for n, v in of.items() if pat in n}
        n = {n: v for n, v in nf.items() if pat in n}
        assert len(o) == len(n) == 1, (cfg, o.keys(), n.keys())
        om[o.keys().__iter__().__next__()] = o.values().__iter__().__next__()
        nm[n.keys().__iter__().__next__()] = n.values().__iter__().__next__()
    compare_maps(om, nm, "WV9 board configs o10k vs o11a")
    for cfg in [(128, 4, 2, 1, 15136), (64, 6, 2, 1, 14848)]:
        pat = "wv9_kernelILi" + "ELi".join(str(x) for x in cfg) + "E"
        found = [(n, v) for n, v in nf.items() if pat in n]
        assert len(found) == 1, (cfg, len(found))
        name, ins = found[0]
        fences = [(hex(a), t) for a, t in ins if "FENCE" in t and "ASYNC" in t]
        print(f"WV9 new {cfg}: instructions={len(ins)} async-fences={fences}")
        assert fences, cfg
    print("SASS_AUDIT_OK", flush=True)


if __name__ == "__main__":
    main()
