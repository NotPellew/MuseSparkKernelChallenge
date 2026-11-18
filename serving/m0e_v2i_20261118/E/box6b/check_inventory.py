"""Reconstruct the selected names and source pins from the team's original official inventory."""
import json
import re
from pathlib import Path
from fetch import BOX, INDEX, REPO, REV, inventory, read
from stage_weights import check_source


def main():
    repo = BOX.parents[3]
    source = repo / "serving/m0_20261104_realprobe/manifest"
    pins = json.loads((source / "PINNED_MANIFEST.json").read_bytes())
    tensor_map = json.loads((source / "tensor_map.json").read_bytes())
    assert pins["box_mirror"] == {"repo": REPO, "rev": REV}
    extra = {"lm_head.weight", "model.language_model.embed_tokens.weight", "model.language_model.norm.weight"}
    selected = {name: data for name, data in tensor_map["tensors"].items()
                if name in extra or re.match(r"^model\.language_model\.layers\.[0-5]\.",name)}
    plan = read("checkpoint.json")
    assert selected == plan["tensors"]
    shards = {meta["file"] for meta in selected.values()}
    objects = {}
    for row in pins["files"]:
        name = row["path"]
        if name in shards:
            h = tensor_map["files"][name]
            objects[name] = dict(header_len=h["header_len"], all_tensors=h["tensors"],
                                 size=row["size"], lfs_oid=row["lfs_oid"], xet_hash=row["xet_hash"])
    assert read("objects.json") == objects
    stored = {p.name for p in (BOX/"support").iterdir()}
    assert stored == set(plan["files"]) - shards
    for name in stored:
        check_source(BOX/"support"/name, plan["files"][name])
    weight_map = json.loads((BOX/"support"/INDEX).read_bytes())["weight_map"]
    assert all(weight_map[name] == meta["file"] for name,meta in selected.items())
    assert len(shards) == 19 and len(selected) == 141
    ranges = inventory(plan, objects)
    print("verified shards, tensors, selected bytes, transfer bytes, full shards, partial spans, partial pinned bytes")
    print(len(shards), len(selected), sum(m["end"]-m["start"] for m in selected.values()),
          sum(b-a for _,runs,_ in ranges.values() for a,b in runs),sum(whole for _,_,whole in ranges.values()),
          sum(len(runs) for _,runs,whole in ranges.values() if not whole),
          sum(b-a for _,runs,whole in ranges.values() if not whole for a,b in runs))


if __name__=="__main__":
    main()

