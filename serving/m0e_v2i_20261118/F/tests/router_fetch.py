"""Read public FP32 gate tensors by pinned HTTP Range into dev-job scratch."""
import hashlib
import json
import math
import os
import sys
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    repo = Path(__file__).resolve().parents[4]
    root = repo / "serving/m0_20261104_realprobe"
    sys.path.insert(0, str(root / "box"))
    from hfrange import Budget, Client, load_pins

    def read_manifest(name, expected):
        data = (root / "manifest" / name).read_bytes()
        assert hashlib.md5(data).hexdigest() == expected, name
        return json.loads(data)

    pins = read_manifest("PINNED_MANIFEST.json", "657f5e2600cbbe3b0e8a7415843cbb17")
    tensor_map = read_manifest("tensor_map.json", "b1cd25ebb82868d3bd67919d941a0e88")
    mirror = pins["box_mirror"]
    client = Client(mirror["repo"], mirror["rev"], load_pins(pins), Budget(64 << 20))
    out = Path(os.environ["DEV_JOB_SCRATCH"]) / "e-router-weights"
    out.mkdir(exist_ok=True)
    manifest_path = out / "slices.json"
    slices = {}
    old = json.loads(manifest_path.read_text())["slices"] if manifest_path.exists() else {}
    for layer in (0, 30, 59):
        for suffix, shape in (("weight", [256, 8192]), ("e_score_correction_bias", [256])):
            name = f"model.language_model.layers.{layer}.mlp.gate.{suffix}"
            tensor = tensor_map["tensors"][name]
            length = tensor["end"] - tensor["start"]
            assert tensor["dtype"] == "F32" and tensor["shape"] == shape and length == 4 * math.prod(shape)
            path = out / f"L{layer}.{suffix}.bin"
            if name in old and path.exists():
                data = path.read_bytes()
                assert {k: old[name][k] for k in tensor} == tensor
                assert old[name]["sha256"] == digest(data)
            else:
                data = client.read_bytes(tensor["file"], tensor["start"], length, item=name)
                path.write_bytes(data)
            assert len(data) == length
            slices[name] = {**tensor, "sha256": digest(data), "basename": path.name}
    receipt = {"official": pins["official"], "mirror": mirror, "slices": slices}
    manifest_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print("PINNED_ROUTER_SLICES", len(slices), "fetch_body_bytes", client.budget.used)


if __name__ == "__main__":
    main()
