"""Build a byte-preserving six-layer checkpoint on CPU storage before GPU billing."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile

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


def repack(src, target, tensors):
    """Validate dtype, shape and original physical offsets before streaming each range."""
    with src.open("rb") as inp, target.open("xb") as out:
        length, = struct.unpack("<Q", inp.read(8))
        require(0 < length < 100_000_000, "source header length")
        hdr = json.loads(inp.read(length))
        out_hdr = {"__metadata__": {"format": "pt"}}
        spans = []
        cursor = 0
        for name, meta in sorted(tensors.items(), key=lambda p: p[1]["start"]):
            orig = hdr[name]
            a, b = orig["data_offsets"]
            start = 8 + length + a
            size = b - a
            require((orig["dtype"], orig["shape"], start, start + size) ==
                    (meta["dtype"], meta["shape"], meta["start"], meta["end"]), name)
            require(size > 0 and b + 8 + length <= src.stat().st_size, name)
            out_hdr[name] = dict(orig, data_offsets=[cursor, cursor + size])
            spans.append((start, size))
            cursor += size
        buf = json.dumps(out_hdr, separators=(",", ":")).encode()
        buf += b" " * (-len(buf) % 8)
        out.write(struct.pack("<Q", len(buf)) + buf)
        for offset, size in spans:
            inp.seek(offset)
            while size:
                block = inp.read(min(size, 8 << 20))
                require(block, "short source tensor")
                out.write(block)
                size -= len(block)


def build(output, plan, source=None):
    require(not output.exists(), "output already exists")
    def obtain(name):
        if source is not None:
            path = source / name
        else:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(REPO, name, revision=REV, token=False))
        check_source(path, plan["files"][name])
        return path

    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "ready"
        target = root / "target"
        target.mkdir(parents=True)
        index = {}
        for name in sorted(plan["files"]):
            src = obtain(name)
            if name == INDEX:
                full_map = json.loads(src.read_bytes())["weight_map"]
                require(all(full_map[k] == m["file"] for k, m in plan["tensors"].items()), "source index")
            elif name.endswith(".safetensors"):
                selected = {k: m for k, m in plan["tensors"].items() if m["file"] == name}
                require(selected, name)
                dest = "six-" + name
                repack(src, target / dest, selected)
                index.update(dict.fromkeys(selected, dest))
            elif name == "config.json":
                (target / name).write_bytes(trim_config(src.read_bytes()))
            else:
                shutil.copyfile(src, target / name)
        require(set(index) == set(plan["tensors"]), "tensor inventory")
        size = sum(m["end"] - m["start"] for m in plan["tensors"].values())
        (target / INDEX).write_bytes(serialized({"metadata": {"total_size": size}, "weight_map": index}))
        manifest = {p.name: digest(p) for p in sorted(target.iterdir())}
        (root / "stage.json").write_bytes(serialized(manifest))
        seal = digest(root / "stage.json")
        root.rename(output)
    return seal


def verify(root, seal, plan):
    require(digest(root / "stage.json") == seal, "CPU stage receipt fingerprint")
    manifest = json.loads((root / "stage.json").read_bytes())
    expect = {("six-" if n.endswith(".safetensors") else "") + n for n in plan["files"]}
    require(set(manifest) == {p.name for p in (root / "target").iterdir()} == expect, "staged inventory")
    for name, sha in manifest.items():
        require(digest(root / "target" / name) == sha, f"staged digest {name}")
    return seal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("directory", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--source", type=Path, help="already downloaded pinned source directory")
    group.add_argument("--verify", metavar="STAGE_SHA256", help="rehash staged bytes against the operator's CPU receipt")
    args = parser.parse_args()
    plan = json.loads((BOX / "checkpoint.json").read_bytes())
    result = verify(args.directory, args.verify, plan) if args.verify else build(args.directory, plan, args.source)
    print("STAGE_SHA256", result, flush=True)

