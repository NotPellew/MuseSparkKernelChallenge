"""Desk-only preparation. Creates a fresh ops dir; NEVER starts or contacts the VM. Owner fills paths.json afterwards."""
import argparse,hashlib,json,shutil
from pathlib import Path
PK=Path(__file__).resolve().parents[1]; REPO=PK.parents[1]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('out',type=Path); a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    for n in ('session.py','stop_plan.py','remote_preflight.sh','host_memory.sh','fuse_fetch.sh','bounded.py','emergency_stop.py'):
        shutil.copy2(PK/'box/operator'/n,a.out/n)
    seal=json.loads((PK/'SEAL.json').read_text())
    check='#!/usr/bin/env bash\nset -euo pipefail\n'
    for n in ('PREREG.md','PINS.md5','MD5SUMS'):
        check+=f"printf '%s\\n' '{seal[n]}  serving/m0e_offline_20261108_v4/{n}' | md5sum -c -\n"
    check+='md5sum -c --quiet serving/m0e_offline_20261108_v4/PINS.md5\n(cd serving/m0e_offline_20261108_v4 && md5sum -c --quiet MD5SUMS)\n'
    check+="here=\"${BASH_SOURCE[0]:-}\"\nif [[ -n \"$here\" && -f \"$here\" ]]; then\n  for f in session.py stop_plan.py remote_preflight.sh host_memory.sh fuse_fetch.sh bounded.py emergency_stop.py; do cmp -s \"$(dirname \"$here\")/$f\" \"serving/m0e_offline_20261108_v4/box/operator/$f\"; done\nfi\necho ALL_PINS_VERIFIED\n"
    (a.out/'check_pins.sh').write_text(check)
    files={str(f.relative_to(REPO)) for f in PK.rglob('*') if f.is_file() and '__pycache__' not in f.parts}
    for line in (PK/'PINS.md5').read_text().splitlines(): files.add(line.split(None,1)[1])
    files=sorted(files)
    (a.out/'sync_files.txt').write_text('\n'.join(files)+'\n')
    (a.out/'local_sync_sha256.txt').write_text(''.join(hashlib.sha256((REPO/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in files))
    (a.out/'paths.json').write_text(json.dumps(dict(results=str(a.out.relative_to(REPO))+'/fetched',remote='/home/okc/MuseSparkKernelChallenge',earliest_utc='',owner_go=False,numerics_only_confirmed=False),indent=2)+'\n')
    (a.out/'fetched').mkdir()
    print('PREPARED ONLY: set owner_go, numerics_only_confirmed and earliest_utc after owner decision; inspect exact seals. No VM action taken.')
if __name__=='__main__': main()
