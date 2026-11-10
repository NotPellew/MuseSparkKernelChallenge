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
cfg=pathlib.Path('serving/m0e_20261110_v17/manifest/image/config_f3a303d4.json').read_bytes()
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
# v17: 100 GiB on /var/tmp (v16 50 GB; the pull adds about 32.4 GB of new layers and up to 11.8 GB of downloads)
[[ $(df -PB1 /var/tmp | awk 'NR==2{print $4}') -ge 107374182400 ]]
for p in "$PWD" /tmp; do [[ $(df -PB1 "$p" | awk 'NR==2{print $4}') -ge 5368709120 ]]; done
# >>> docker data root (v4, Sol suggestion): the containers' writable layers and logs live there. If it is a filesystem
# none of the checks above covers, it needs at least 5 GiB free too (a chosen floor, the same as the repo and /tmp; not a
# measured need of this job). v17: 45 GiB, because the image pull lands there (about 32.4 GB new layers + 11.8 GB downloads).
droot=$("${DOCKER[@]}" info --format '{{.DockerRootDir}}')
[[ -n "$droot" ]]
ddev=$(stat -c %d "$droot" 2>/dev/null || sudo -n stat -c %d "$droot")
sep=1; for p in /var/tmp "$PWD" /tmp; do [[ "$(stat -c %d "$p")" == "$ddev" ]] && sep=0; done
if ((sep)); then
 dfree=$( (df -PB1 "$droot" 2>/dev/null || sudo -n df -PB1 "$droot") | awk 'NR==2{print $4}')
 echo "docker_data_root $droot: separate filesystem, $dfree bytes free"
 [[ $dfree -ge 48318382080 ]]
else
 echo "docker_data_root $droot: on a filesystem checked above"
fi
# <<< docker data root
df -h h200/results /tmp
echo HOST_PREFLIGHT_PASS
