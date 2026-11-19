#!/usr/bin/python3 -B
"""Carry the dev-job's scheduling priority across the Docker daemon boundary."""
import os
import subprocess
import sys
from pathlib import Path

args = sys.argv[1:]
if args and args[0] == "run":
    subprocess.run(["dev-job", "slots"], stdout=sys.stderr, check=True)
    subprocess.run(["free", "-g"], stdout=sys.stderr, check=True)
    available = next(line for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    if int(available.split()[1]) < 10 * 1024 * 1024:
        sys.exit("Less than 10 GiB available before starting the test container")
    image = next(i for i, arg in enumerate(args) if arg.startswith("lmsysorg/sglang@sha256:"))
    flags, command = list(args[1:image]), args[image+1:]
    for i, value in enumerate(flags):
        if value in ("--memory=10g", "--memory-swap=10g"):
            flags[i] = value.replace("10g", "8g")
    entrypoint = "/opt/nvidia/nvidia_entrypoint.sh"
    if "--entrypoint" in flags:
        i = flags.index("--entrypoint")
        entrypoint = flags[i+1]
        del flags[i:i+2]
    if not any(f.startswith("--memory=") for f in flags):
        flags.extend(["--memory=8g", "--memory-swap=8g"])
    flags.extend(["--cpuset-cpus=6,7,14,15", "--cpu-shares=2", "-e", "MAX_JOBS=1",
                  "-e", "CMAKE_BUILD_PARALLEL_LEVEL=1", "--entrypoint", "/bin/sh"])
    command = ["-c", 'exec ionice -c 3 nice -n 19 "$@"', "dev-job", entrypoint, *command]
    args = ["run", *flags, args[image], *command]
os.execv("/usr/bin/docker", ["docker", *args])
