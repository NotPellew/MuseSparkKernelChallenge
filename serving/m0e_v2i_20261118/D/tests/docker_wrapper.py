#!/usr/bin/python3 -B
"""Carry the dev-job's scheduling priority across the Docker daemon boundary."""
import os
import sys

args = sys.argv[1:]
if args and args[0] == "run":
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
    flags.extend(["--cpuset-cpus=6,7,14,15", "--cpu-shares=2", "--entrypoint", "/bin/sh"])
    command = ["-c", 'exec ionice -c 3 nice -n 19 "$@"', "dev-job", entrypoint, *command]
    args = ["run", *flags, args[image], *command]
os.execv("/usr/bin/docker", ["docker", *args])
