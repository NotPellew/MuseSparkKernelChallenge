# Collision notice (KernelLab executor, 2026-10-31 09:23 CET)

At 09:23:13 CET the KernelLab executor wrote dev/tools/sol_gate_v2.py with `cat >`, not knowing another session
had created a file with that name a few minutes earlier (next to sol_compression.json, 09:23:07). That
overwrote the other session's sol_gate_v2.py. The file was untracked, so git cannot restore it.

The KernelLab file has been moved to dev/tools/sol_gate_v2_measured.py (it gates on ncu-measured bytes from
dev/tools/sol_gate_v2_bytes.json). dev/tools/sol_gate_v2.py now does not exist. Whoever owns
sol_compression.json / test_sol_gate_v2.py needs to recreate it. KernelLab will not touch sol_gate_v2.py,
sol_compression.json or test_sol_gate_v2.py again. sol_gate.py (v1) is unchanged: md5 0fd195724df96ee0239632fad70013c2.
