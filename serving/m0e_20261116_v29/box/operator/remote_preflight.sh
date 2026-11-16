#!/usr/bin/env bash
set -euo pipefail
cd /home/okc/MuseSparkKernelChallenge
date -u
id
# Presence-only token audit: no names, paths from environment, values, or process environments are printed.
sudo -n python3 - <<'PYTOKEN'
import os,pathlib,json,subprocess,hashlib
bad_vars=0; paths=set(); homes=[pathlib.Path('/root'),pathlib.Path('/home/okc')]+list(pathlib.Path('/home').glob('*'))
def examine(e):
 global bad_vars
 bad_vars+=sum(1 for k in e if (('TOKEN' in k.upper() or 'API_KEY' in k.upper()) and (k.upper().startswith(('HF_','HUGGINGFACE','HUGGING_FACE')))))
 for k in ['HF_HOME','HUGGINGFACE_HUB_CACHE']:
  if e.get(k):paths.update([pathlib.Path(e[k])/'token',pathlib.Path(e[k])/'stored_tokens'])
 if e.get('HF_TOKEN_PATH'):paths.add(pathlib.Path(e['HF_TOKEN_PATH']))
 if e.get('XDG_CACHE_HOME'):paths.update([pathlib.Path(e['XDG_CACHE_HOME'])/'huggingface/token',pathlib.Path(e['XDG_CACHE_HOME'])/'huggingface/stored_tokens'])
examine(os.environ)
for proc in pathlib.Path('/proc').glob('[0-9]*/environ'):
 try:examine(dict(x.split('=',1) for x in proc.read_bytes().decode(errors='replace').split('\0') if '=' in x))
 except (FileNotFoundError,ProcessLookupError):pass
for h in homes:
 paths.update([h/'.cache/huggingface/token',h/'.cache/huggingface/stored_tokens',h/'.huggingface/token',h/'.huggingface/stored_tokens'])
# v17: the judge image is pinned by digest and may not be on the VM yet (the launcher pulls it): its environment is read
# from its content-addressed config (sha256 = the config digest); the launcher checks the pulled image's own one again.
cfg=pathlib.Path('serving/m0e_20261116_v29/manifest/image/config_f3a303d4.json').read_bytes()
assert hashlib.sha256(cfg).hexdigest()=='f3a303d4028dc4597e312c96ada28fa19509f46559601a94e89dc630ac1ef152','IMAGE_CONFIG_PIN'
examine(dict(x.split('=',1) for x in (json.loads(cfg)['config'].get('Env') or []) if '=' in x))
bad_files=sum(p.exists() for p in paths)
print(json.dumps({'token_variable_present':bad_vars>0,'token_file_present':bad_files>0,'presence_only':True}))
assert bad_vars==0 and bad_files==0,'TOKEN_PRESENCE_REFUSED'
PYTOKEN
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l) == 1 ]]
nvidia-smi --query-gpu=name,driver_version,mig.mode.current,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
# Require idle service queue; do not start or alter any queued work.
if [[ -d /home/okc/okc_dev/jobs ]]; then
 python3 - <<'PY'
from pathlib import Path
from collections import Counter
c=Counter(p.read_text().strip() for p in Path('/home/okc/okc_dev/jobs').glob('*/state'))
print('existing_service_jobs_counts',dict(c))
assert not c['running'] and not c['queued'], 'other box work pending'
PY
fi
if [[ -e /home/okc/okc_dev/run.lock ]]; then flock -n /home/okc/okc_dev/run.lock true; fi
ls -ld h200/results
probe=$(mktemp -d h200/results/.m0e_operator_probe_XXXXXX 2>/dev/null) || probe=''
if [[ -z "$probe" ]]; then
 echo 'APPROVED_NONRECURSIVE_CHOWN h200/results'
 sudo -n chown "$(id -u):$(id -g)" h200/results
 probe=$(mktemp -d h200/results/.m0e_operator_probe_XXXXXX)
fi
if [[ -e h200/results/.gpu.lock && ! -w h200/results/.gpu.lock ]]; then
 echo 'APPROVED_NONRECURSIVE_CHOWN h200/results/.gpu.lock'
 sudo -n chown "$(id -u):$(id -g)" h200/results/.gpu.lock
fi
flock -n h200/results/.gpu.lock true
DOCKER=(docker)
docker info >/dev/null 2>&1 || DOCKER=(sudo -n docker)
# v17: no image pulls or installs here, and no container: the pinned image may be absent (the launcher pulls it by
# digest, then runs v16's container write test there, box/run_m0e.sh section 2a). Present: its Id; absent: a marker.
"${DOCKER[@]}" image inspect lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f --format '{{.Id}}' 2>/dev/null \
 || echo IMAGE_ABSENT_THE_LAUNCHER_PULLS_IT
touch "$probe/write_test"; rm "$probe/write_test"; echo HOST_RESULTS_WRITABLE
rmdir "$probe"
# >>> disk floors (v18, Sol's v17 QA B2): every path's floor, summed over the paths that share one filesystem, so no floor
# is skipped or counted twice (v17 skipped Docker's whenever its filesystem held /var/tmp, the repo or /tmp). Floors:
# /var/tmp 100 GiB (v17: v16's 50 GB + the pull's about 32.4 GB new layers and up to 11.8 GB downloads), the repo 5 GiB,
# /tmp 5 GiB, Docker's data root 45 GiB (the pull lands there; v4's container floor, raised in v17). One filesystem holding
# all four, the VM's layout (v16's preflight, 2026-11-09), needs 155 GiB.
# v19 (Sol's v18 QA, B2): each path is canonicalized once (readlink -e, every symlink resolved; the sudo fallback too) and
# that one path is given to both stat (the filesystem) and df (its free bytes): v18 gave stat the link itself (no -L)
# while df followed it, so a symlinked Docker root could lend its target's free bytes to the link's filesystem.
droot=$("${DOCKER[@]}" info --format '{{.DockerRootDir}}')
[[ -n "$droot" ]]
fpath=(/var/tmp "$PWD" /tmp "$droot")
ffloor=(107374182400 5368709120 5368709120 48318382080)
declare -A fneed=() ffree=() fwho=()
for i in 0 1 2 3; do
 p=$(readlink -e "${fpath[$i]}" 2>/dev/null) || p=$(sudo -n readlink -e "${fpath[$i]}")
 [[ "$p" == /* ]]
 d=$(stat -c %d "$p" 2>/dev/null || sudo -n stat -c %d "$p")
 [[ "$d" =~ ^[0-9]+$ ]]
 b=$( (df -PB1 "$p" 2>/dev/null || sudo -n df -PB1 "$p") | awk 'NR==2{print $4}')
 [[ "$b" =~ ^[0-9]+$ ]]
 fneed[$d]=$(( ${fneed[$d]:-0} + ffloor[i] )); ffree[$d]=$b; fwho[$d]="${fwho[$d]:-}${fwho[$d]:+ + }$p"
done
for d in "${!fneed[@]}"; do
 echo "filesystem $d (${fwho[$d]}): ${ffree[$d]} bytes free, floors sum ${fneed[$d]}"
 [[ ${ffree[$d]} -ge ${fneed[$d]} ]]
done
# <<< disk floors
df -h h200/results /tmp
echo HOST_PREFLIGHT_PASS
