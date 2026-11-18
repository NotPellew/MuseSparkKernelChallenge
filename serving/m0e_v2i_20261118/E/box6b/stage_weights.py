"""Pinned source identity and six-layer model metadata."""
import hashlib
import json
from pathlib import Path

BOX = Path(__file__).resolve().parent
INDEX = "model.safetensors.index.json"
REPO = "unsloth/Muse-Spark-Open-816B-A42B-NVFP4"
REV = "fc6908f53c6882d4ec48fca5ba144e41d21e1f92"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def serialized(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def digest(path, git=False):
    size = path.stat().st_size
    h = hashlib.sha1(f"blob {size}\0".encode()) if git else hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_source(path, meta):
    require(path.stat().st_size == meta["bytes"], f"source size {path.name}")
    require(digest(path, git=not meta["sha256"]) == (meta["sha256"] or meta["git"]), path.name)


def trim_config(source):
    cfg = json.loads(source)
    t = cfg["text_config"]
    require(t["num_hidden_layers"] == 62 and cfg["architectures"] == ["MuseSparkForConditionalGeneration"], "source architecture")
    for key in ("layer_rope_theta", "layer_types", "mlp_layer_types"):
        require(len(t[key]) == 62, key)
        t[key] = t[key][:6]
    t["num_hidden_layers"] = 6
    return serialized(cfg)
