"""Compare everything the build compiles between two patched trees (v3 and v4), without compiling.

usage: python3 -I -B prove_compiled_input.py <tree A> <tree B> <out.json>

For each tree, each tree's own build.py gives:
- cuda_source() and cpp_source(): the CUDA and C++ texts load_inline compiles, after the strip at "// clang-format off";
- the sha256 and the sha1 tag of the CUDA text (the tag is part of every extension name);
- per scale format (LUT, PRMT, SC6): kernel_defines, extension_name, and _cuda_cflags for sm_90a;
- the exact load_inline call _ext would make (name, cpp_sources, cuda_sources, functions, extra_cuda_cflags);
- the g++ -E -P token streams of both texts under each format's defines (#include lines dropped on both sides).
Every item must be equal between the trees. Exit 0 if all are equal, else 1.
"""

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def load(tree, tag):
    path = Path(tree) / "python/sglang/srt/layers/moe/muse_spark_wgs/build.py"
    spec = importlib.util.spec_from_file_location(f"wgs_build_{tag}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tokens(text, defines):
    body = "".join(ln for ln in text.splitlines(True) if not ln.lstrip().startswith("#include"))
    with tempfile.NamedTemporaryFile("w", suffix=".cu", delete=False) as fh:
        fh.write(body)
    r = subprocess.run(["g++", "-E", "-P", "-x", "c++", *defines, fh.name], capture_output=True, text=True)
    Path(fh.name).unlink()
    return r.returncode, r.stdout.split()


def describe(b):
    cu, cpp = b.cuda_source(), b.cpp_source()
    out = {
        "cuda_sha256": hashlib.sha256(cu.encode()).hexdigest(),
        "cuda_sha1_tag": hashlib.sha1(cu.encode()).hexdigest()[:8],
        "cpp_sha256": hashlib.sha256(cpp.encode()).hexdigest(),
        "functions": list(b._FUNCTIONS),
        "formats": {},
    }
    for fmt, prmt, sc6 in (("LUT", False, False), ("PRMT", True, False), ("SC6", True, True)):
        d = b.kernel_defines(prmt=prmt, sc6=sc6)
        name = b.extension_name(d, cu, "90a")
        call = {"name": name, "cpp_sources": cpp, "cuda_sources": cu, "functions": list(b._FUNCTIONS),
                "extra_cuda_cflags": b._cuda_cflags(d, "90a")}
        rc_cu, tok_cu = tokens(cu, d)
        rc_cpp, tok_cpp = tokens(cpp, d)
        out["formats"][fmt] = {
            "defines": list(d), "extension_name": name, "cflags": call["extra_cuda_cflags"],
            "load_inline_call_sha256": hashlib.sha256(json.dumps(call, sort_keys=True).encode()).hexdigest(),
            "cuda_tokens": len(tok_cu), "cuda_tokens_sha256": hashlib.sha256(" ".join(tok_cu).encode()).hexdigest(),
            "cpp_tokens": len(tok_cpp), "cpp_tokens_sha256": hashlib.sha256(" ".join(tok_cpp).encode()).hexdigest(),
            "gpp_rc": [rc_cu, rc_cpp],
        }
    return out


def main() -> int:
    a, b, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    da, db = describe(load(a, "a")), describe(load(b, "b"))
    equal = da == db
    rep = {"tree_a": a, "tree_b": b, "equal": equal, "a": da, "b": db}
    out.write_text(json.dumps(rep, indent=1) + "\n")
    print(f"cuda sha256 {da['cuda_sha256']} vs {db['cuda_sha256']}; tag {da['cuda_sha1_tag']} vs {db['cuda_sha1_tag']}")
    print(f"cpp sha256 {da['cpp_sha256']} vs {db['cpp_sha256']}")
    for fmt in da["formats"]:
        x, y = da["formats"][fmt], db["formats"][fmt]
        print(f"{fmt}: name {y['extension_name']}; load_inline call equal {x['load_inline_call_sha256'] == y['load_inline_call_sha256']}; "
              f"cuda tokens {x['cuda_tokens']} equal {x['cuda_tokens_sha256'] == y['cuda_tokens_sha256']}; "
              f"cpp tokens {x['cpp_tokens']} equal {x['cpp_tokens_sha256'] == y['cpp_tokens_sha256']}; g++ rc {y['gpp_rc']}")
    print("COMPILED INPUT IDENTICAL" if equal else "COMPILED INPUT DIFFERS")
    return 0 if equal else 1


if __name__ == "__main__":
    sys.exit(main())
