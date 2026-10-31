#!/usr/bin/env python3
"""Run a command with a 100 ms nvidia-smi log around it (the logger is a child of this wrapper, so the launcher's containment owns both).
  python3 xp1v2_logged.py SMI_CSV NVIDIA_SMI -- cmd args...
Starts the logger, waits 0.7 s, runs cmd, waits 0.7 s, stops the logger. Exit = cmd's rc, or 4 if the logger died while the command ran."""
import subprocess
import sys
import time

csv, smi = sys.argv[1], sys.argv[2]
cmd = sys.argv[sys.argv.index("--") + 1:]
log = open(csv, "wb")
lg = subprocess.Popen([smi, "--query-gpu=timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,power.draw,utilization.gpu",
                       "--format=csv,noheader", "-lms", "100"], stdout=log, stderr=subprocess.STDOUT)
time.sleep(0.7)
rc = subprocess.call(cmd)
time.sleep(0.7)
alive = lg.poll() is None
lg.terminate()
try:
    lg.wait(timeout=5)
except subprocess.TimeoutExpired:
    lg.kill()
log.close()
if not alive:
    print("XP1V2 LOGGER DIED during the command", flush=True)
    sys.exit(4)
sys.exit(rc)
