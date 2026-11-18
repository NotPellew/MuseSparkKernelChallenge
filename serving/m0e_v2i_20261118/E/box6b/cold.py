"""Run cold preparation on the fresh guest. The enclosing timeout owns the entire process group."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from threading import Event

from cold_evidence import IMAGE, installed_image, validate
from fetch import read, record
from setup import box, require
from stage_weights import serialized


def main(models, out):
    cache = models.parent / "compile"
    cache.mkdir()  # refuse reuse
    require(not models.exists(), "cold node requires a new checkpoint destination")
    release = json.loads((out / "release.json").read_bytes())
    archive = box / "cache.tar.gz"
    inventory = read("cache-inventory.json")
    phases = {}
    cancelled = Event()

    def image():
        began = int((models.parent / "image-start.epoch").read_text())
        done = models.parent / "image-finish"
        while not done.exists() and time.time() < release["body_end_epoch"]:
            if cancelled.wait(0.5):
                raise RuntimeError("cold preparation cancelled")
        rc, end = map(int, done.read_text().split())
        early_log = models.parent / "image-early.log"
        if early_log.exists():
            with early_log.open("rb") as src:
                shutil.copyfileobj(src, logs["image"])
        require(rc == 0, "early judge image pull failed")
        installed_image()
        return [began, end]

    def weights():
        require(fetch_proc.wait() == 0, "weight fetch failed; see cold-weights.log")
        require(json.loads((models / "stage.json").read_bytes()) == record(), "incomplete weights")
        shutil.copyfile(models / "network.json", out / "fetch-network.json")
        return [fetch_start, int(time.time())]

    def install_cache():
        with archive.open("rb") as fp:
            sha = hashlib.sha256()
            for block in iter(lambda: fp.read(8 << 20), b""):
                sha.update(block)
        require(sha.hexdigest() == inventory["archive_sha256"], "prebuild cache archive")
        subprocess.run(["tar", "--no-same-owner", "-xzf", archive, "-C", cache], check=True,
                       stdout=logs["cache"], stderr=subprocess.STDOUT)
        for name in ("extensions", "jit", "triton"):
            require((cache / name).is_dir(), "missing compiled cache directory " + name)

    def timed(name, task):
        start = int(time.time())
        pair = task() or [start, int(time.time())]
        (out / ("cold-" + name + ".json")).write_bytes(serialized(pair))
        return name, pair

    tasks = {"image": image, "weights": weights, "cache": install_cache}
    with ExitStack() as stack:
        logs = {k: stack.enter_context((out / ("cold-" + k + ".log")).open("xb")) for k in tasks}
        fetch_start = int(time.time())
        fetch_proc = stack.enter_context(subprocess.Popen(
            [sys.executable, "-Bu", box / "fetch.py", models], stdout=logs["weights"], stderr=subprocess.STDOUT
        ))
        with ThreadPoolExecutor(len(tasks)) as pool:
            try:
                futures = [pool.submit(timed, name, task) for name, task in tasks.items()]
                for fut in as_completed(futures):
                    key, pair = fut.result()
                    phases[key] = pair
            finally:
                cancelled.set()
                if fetch_proc.poll() is None:
                    fetch_proc.terminate()
                    try:
                        fetch_proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        fetch_proc.kill()
    data = dict(image=IMAGE, image_id=installed_image(), packet_md5=release["packet_md5"], phases=phases,
                cache_sha256=inventory["archive_sha256"], fetched_bytes=json.loads((out / "fetch-network.json").read_bytes())["body_bytes"])
    validate(data, release)
    (out / "cold.json").write_bytes(serialized(data))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

