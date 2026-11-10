#!/usr/bin/env python3
"""verify_tiny.py must FAIL on each planted defect and PASS on an untouched copy.

    python3 -I serving/tools/tiny_muse_297e54fd/test_verify_tiny.py /path/to/tiny-muse

Copies a built tiny model's JSON files and the safetensors headers into temporary directories
(data sections as sparse files, so nothing large is written), plants one defect per copy and runs
verify_tiny.py on each. Exit 0 only if the control passes and every defect fails.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
VERIFY = os.path.join(HERE, "verify_tiny.py")
X = "model.language_model.layers.1.mlp.experts"


def read_st(path):
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        return json.loads(fh.read(n))


def write_st(path, header, data_bytes=None):
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * ((-len(blob)) % 8)
    if data_bytes is None:
        data_bytes = max((m["data_offsets"][1] for k, m in header.items() if k != "__metadata__"), default=0)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
    os.truncate(path, 8 + len(blob) + data_bytes)  # sparse: no data written


def drop(header, name):
    """Remove a tensor and close the gap, so only the coverage check can see it."""
    b, e = header[name]["data_offsets"]
    del header[name]
    for m in header.values():
        if isinstance(m, dict) and "data_offsets" in m and m["data_offsets"][0] >= e:
            m["data_offsets"] = [m["data_offsets"][0] - (e - b), m["data_offsets"][1] - (e - b)]


def mutations():
    def cfg(f):
        return ("config.json", f)

    yield "control", None
    yield "old architecture name", cfg(lambda c: c.update(architectures=["MuseSpark1xForCausalLM"]))
    yield "text-only model_type", cfg(lambda c: c.update(model_type="muse_spark_text"))
    yield "layer 0 experts excluded", cfg(lambda c: c["quantization_config"]["modules_to_not_convert"].append(
        "model.language_model.layers.0.mlp.experts"))
    yield "64 experts (not the patch's per-rank shape)", cfg(lambda c: c["text_config"].update(num_local_experts=64))
    yield "vision out_hidden_size mismatch", cfg(lambda c: c.update(out_hidden_size=96))
    yield "audio out_hidden_size != text hidden", cfg(lambda c: c["audio_config"].update(out_hidden_size=4096))
    yield "image_token_id not <|patch|>", cfg(lambda c: c.update(image_token_id=91))
    yield "tokenizer lacks <|vid_start|>", ("tokenizer.json", lambda t: t["model"]["vocab"].update(
        {"<|tiny_vid_start|>": t["model"]["vocab"].pop("<|vid_start|>")}))
    yield "missing vision tensor", ("model.safetensors", lambda h: drop(h, "model.vision_tower.layers.0.attn.k_proj.bias"))
    yield "missing audio tensor", ("model.safetensors", lambda h: drop(h, "model.audio_tower.post_proj_norm.weight"))
    yield "missing expert scale", ("model.safetensors", lambda h: drop(h, f"{X}.down_proj_weight_scale_2"))
    def extra(h):
        end = max(m["data_offsets"][1] for k, m in h.items() if k != "__metadata__")
        h["model.vision_tower.class_embedding"] = {"dtype": "BF16", "shape": [32], "data_offsets": [end, end + 64]}

    yield "extra tensor", ("model.safetensors", extra)
    yield "router in BF16", ("model.safetensors", lambda h: h["model.language_model.layers.0.mlp.gate.weight"].update(dtype="BF16"))
    yield "truncated data section", ("model.safetensors", "truncate")
    yield "drafter missing a tensor", ("draft/model.safetensors", lambda h: drop(h, "layers.0.self_attn.k_norm.weight"))
    yield "drafter hidden != target", ("draft/config.json", lambda d: d.update(hidden_size=4096))


def build_copy(src, dst):
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        for f in files:
            s, d = os.path.join(root, f), os.path.join(dst, rel, f)
            if f.endswith(".safetensors"):
                h = read_st(s)
                with open(s, "rb") as fh:
                    (n,) = struct.unpack("<Q", fh.read(8))
                write_st(d, h, os.path.getsize(s) - 8 - n)
            else:
                shutil.copyfile(s, d)


def main(argv) -> int:
    src = argv[1]
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, (label, mut) in enumerate(mutations()):
            d = os.path.join(tmp, f"m{i}")
            build_copy(src, d)
            if mut is not None:
                rel, f = mut
                p = os.path.join(d, rel)
                if rel.endswith(".safetensors"):
                    h = read_st(p)
                    with open(p, "rb") as fh:
                        (n,) = struct.unpack("<Q", fh.read(8))
                    data = os.path.getsize(p) - 8 - n
                    if f == "truncate":
                        write_st(p, h, data - 1)
                    else:
                        f(h)
                        write_st(p, h)
                else:
                    obj = json.load(open(p))
                    f(obj)
                    json.dump(obj, open(p, "w"))
            r = subprocess.run([sys.executable, "-I", VERIFY, d], capture_output=True, text=True)
            last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
            want_pass = mut is None
            ok = (r.returncode == 0) == want_pass and ("PASS" in last) == want_pass
            failures += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {label:45s} exit {r.returncode}  {last}")
    print(f"\ntest_verify_tiny: {'PASS' if failures == 0 else f'{failures} FAILED'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
