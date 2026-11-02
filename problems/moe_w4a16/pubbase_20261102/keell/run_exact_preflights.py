"""Serialized compile-only screens; no CUDA execution, no build parallelism."""
from pathlib import Path
import json, os, subprocess, sys, time
here = Path(__file__).resolve().parent
repo = here.parents[3]
rows = []
for name in ('compile_exact_orig.py', 'compile_exact_p.py'):
    mem_kb = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
    if mem_kb < 10 * 1024 * 1024:
        raise SystemExit(f'MemAvailable below 10 GiB: {mem_kb} KiB; no compiler launched')
    cmd = [sys.executable, str(repo / 'dev/tools/preflight.py'), str(here / name), '--jobs', '1']
    start = time.monotonic()
    with (here / (name.removesuffix('.py') + '.preflight.log')).open('w') as out:
        p = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT)
    row = dict(file=name, returncode=p.returncode, seconds=time.monotonic()-start, mem_available_kib=mem_kb, command=cmd)
    rows.append(row)
    (here / 'compile_exact_runs.json').write_text(json.dumps(rows, indent=2) + '\n')
    print(json.dumps(row), flush=True)
