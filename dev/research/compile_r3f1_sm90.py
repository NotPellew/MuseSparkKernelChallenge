import importlib.util
import json
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

ROOT = Path("/home/yannic/Documents/Repos/MuseSparkKernelChallenge")
CANDIDATE = ROOT / "dev/r5/cand_r3f1_frozen.py"
OUT = ROOT / "dev/research/r3f1_review_artifacts"

spec = importlib.util.spec_from_file_location("cand_r3f1_sm90_compile", CANDIDATE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

configs = (
    ("m32", 32, 64, 128, 4, 5, True),
    ("m64", 64, 64, 64, 4, 4, False),
    ("m128", 128, 64, 64, 4, 4, False),
    ("m256", 128, 64, 64, 4, 4, False),
)
records = []
for label, bm, bn, bk, nw, ns, swap in configs:
    signature = {
        "x_desc": f"tensordesc<bf16[{bm}, {bk}]>",
        "w_desc": f"tensordesc<bf16[{bn}, {bk}]>",
        "w2_desc": f"tensordesc<bf16[{bn}, {bk}]>",
        "out_ptr": "*fp32",
        "M": "i32",
        "nkb": "i32",
        "split": "i32",
        "stride_om": "i32",
        "BM": "constexpr",
        "BN": "constexpr",
        "BK": "constexpr",
        "SWAP": "constexpr",
    }
    constexprs = {"BM": bm, "BN": bn, "BK": bk, "SWAP": swap}
    src = ASTSource(module._tmap_kernel, signature, constexprs)
    compiled = triton.compile(
        src,
        target=GPUTarget("cuda", 90, 32),
        options={"num_warps": nw, "num_stages": ns, "launch_pdl": True},
    )
    stem = OUT / f"tmap_sm90_{label}"
    stem.with_suffix(".ptx").write_text(compiled.asm["ptx"])
    stem.with_suffix(".cubin").write_bytes(compiled.asm["cubin"])
    metadata = repr(compiled.metadata)
    stem.with_suffix(".key.txt").write_text(metadata + "\n")
    records.append({"label": label, "metadata": metadata, "ptx": str(stem.with_suffix(".ptx"))})
    print(f"SM90 {label} shared={compiled.metadata.shared} launch_pdl={compiled.metadata.launch_pdl} hash={compiled.metadata.hash}", flush=True)
(OUT / "sm90_compile_summary.json").write_text(json.dumps(records, indent=2) + "\n")
