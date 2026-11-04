from pathlib import Path
import tempfile,subprocess,os,time
repo=Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge')
src=(repo/'serving/m0_20261104_realprobe/box/run_realprobe.sh').read_text()
cleanup=src[src.index('cleanup() {'):src.index('\ntrap cleanup EXIT INT TERM')]
d=Path(tempfile.mkdtemp(prefix='realprobe_sol_cleanup_')); (d/'results').mkdir()
stub=d/'docker_stub'; stub.write_text('#!/bin/bash\ncase "$1" in\n ps) echo fake_container;;\n exec) sleep 3;;\n rm) exit 0;;\nesac\n'); stub.chmod(0o755)
sh=d/'fixture.sh'; sh.write_text('set -euo pipefail\nRESULTS="'+str(d/'results')+'"; CNAME=fake; KEEP=1; TREE=""; FETCH_PID=""\nDOCKER=("'+str(stub)+'")\np4_stop() { :; }; stop_fetcher() { :; }\n'+cleanup+'\nHARD_END=$(( $(date +%s) + 1 )); start=$(date +%s); cleanup; end=$(date +%s); echo "cleanup_elapsed=$((end-start)) hard_end_overrun=$((end-HARD_END))"\n')
r=subprocess.run(['bash',str(sh)],capture_output=True,text=True,timeout=8)
print('REPRO',sh,'rc',r.returncode,r.stdout.strip(),r.stderr.strip())
