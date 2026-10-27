"""P0: environment probes that need the GPU (setup.sh already wrote env_host/env_container.json + env.json)."""
from common import shell

EXPERIMENTS = [
    shell("env", "selftest_stats", ["{py}", "{h200}/selftest_stats.py"], phase="P0", priority=1, est_s=10, needs=(),
          decides="the replica's statistics reproduce every okc JSON in the repo on this box's Python (sanity)"),
    shell("env", "probe_gpu", ["{py}", "{h200}/probe_gpu.py", "--out", "{results}/probe_gpu.json"], phase="P0",
          priority=2, est_s=60,
          decides="box vs judge at the microbenchmark level: graph replay overhead (judge 4.06 us), 512 MB flush "
                  "(126 us), copy BW (4.33 TB/s), SM clock under load (1980 MHz); big gaps => distrust absolute times"),
    shell("env", "triton_smoke", ["{py}", "{h200}/smoke_triton.py"], phase="P0", priority=3, est_s=30,
          decides="Triton JIT works in this environment (every candidate needs it)"),
    # setup.sh smokes ncu before any timing when ncu is present; if it had to install ncu (background apt, CPU/net
    # only), the GPU smoke happens here, first in P3, so it never overlaps calibration timing.
    shell("env", "ncu_smoke", ["{py}", "{h200}/env_probe.py", "--ncu-late", "{results}"], phase="P3", priority=0,
          est_s=60, timeout_s=420,
          decides="ncu counters readable (else every P3 ncu experiment is skipped; RUNBOOK: --privileged)"),
    # nsys: if setup.sh had to install it (background apt; the judge image ships ncu but probably not nsys), the
    # container smoke ran too early. Listed right before the first nsys item in the order files.
    shell("env", "nsys_smoke", ["{py}", "{h200}/env_probe.py", "--nsys-late", "{results}"], phase="P3", priority=1,
          est_s=20, timeout_s=360,
          decides="nsys works (else every nsys experiment is skipped: decode rule 13 then has only its ncu half)"),
]
