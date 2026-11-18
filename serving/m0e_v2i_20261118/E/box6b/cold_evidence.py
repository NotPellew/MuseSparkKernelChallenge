"""Validate receipts from the cold node against the pinned checkpoint, image and release."""
import json
import subprocess

from fetch import inventory, read
from setup import require

IMAGE = "lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f"
IMAGE_ID = "sha256:f3a303d4028dc4597e312c96ada28fa19509f46559601a94e89dc630ac1ef152"


IMAGE_IDS = {IMAGE_ID, IMAGE.split("@")[1]}


def installed_image():
    # Docker's classic store returns the config ID; its containerd store can return the manifest ID.
    fmt = '{{json .RepoDigests}}|{{.Id}}|{{.Os}}|{{.Architecture}}'
    line = subprocess.check_output(["docker", "image", "inspect", "--format", fmt, IMAGE], text=True)
    repos, ident, system, arch = line.strip().split("|")
    require(IMAGE in json.loads(repos) and ident in IMAGE_IDS and (system, arch) == ("linux", "amd64"),
            "judge image digest, ID or platform differs")
    return ident


def expected_bytes():
    plans = inventory(read("checkpoint.json"), read("objects.json"))
    return sum(end - start for _, ranges, _ in plans.values() for start, end in ranges)


def validate(data, release):
    require(data["image"] == IMAGE and data["image_id"] in IMAGE_IDS, "wrong cold image")
    require(data["packet_md5"] == release["packet_md5"], "cold packet differs from release")
    require(type(data["fetched_bytes"]) is int and data["fetched_bytes"] == expected_bytes(),
            "cold selected transfer inventory")
    require(data["cache_sha256"] == read("cache-inventory.json")["archive_sha256"], "cold cache identity")
    phases = data["phases"]
    require(set(phases) == {"image", "weights", "cache"}, "incomplete cold initialization")
    for name, pair in phases.items():
        require(isinstance(pair, list) and len(pair) == 2 and all(type(t) is int for t in pair)
                and release["start_request_epoch"] <= pair[0] <= pair[1] <= release["body_end_epoch"],
                "cold phase outside the authorized body: " + name)
    return max(pair[1] for pair in phases.values())



if __name__ == "__main__":
    print(installed_image())
