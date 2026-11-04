import subprocess, tempfile, os, time
from pathlib import Path
root=Path(tempfile.mkdtemp(prefix='realprobe_review2_sol_docker_')); name='rp_review2_sol_'+str(os.getpid()); image='lmsysorg/sglang:dev-muse-spark-open'
repo=Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge'); launcher=(repo/'serving/m0_20261104_realprobe/box/run_realprobe.sh').read_text()
cleanup=launcher[launcher.index('cleanup() {'):launcher.index('\n}\n',launcher.index('cleanup() {'))+3]
stub=root/'docker_stub'; stub.write_text('#!/bin/bash\nif [[ "$1" == ps ]]; then exec sleep 60; fi\nexec docker "$@"\n'); stub.chmod(0o755)
res=root/'results'; res.mkdir(); (res/'fetch').mkdir(); scratch=root/'scratch'; scratch.mkdir(); (scratch/'weight.bin').write_bytes(b'x'); tree=root/'tree'; tree.mkdir()
try:
 subprocess.run(['docker','run','-d','--rm','--pull=never','--network','none','--memory','128m','--memory-swap','128m','--cpus','1','-e','CUDA_VISIBLE_DEVICES=','--name',name,image,'sleep','120'],check=True,capture_output=True,text=True)
 r=subprocess.run(['timeout','--signal=KILL','1','docker','exec',name,'sleep','60'],capture_output=True,text=True)
 top=subprocess.run(['docker','top',name,'-eo','pid,args'],capture_output=True,text=True,check=True)
 print('EXEC_TIMEOUT rc',r.returncode,'IN_CONTAINER_SLEEP_60_SURVIVED',any('sleep 60' in ln for ln in top.stdout.splitlines()))
 script=f'''set -euo pipefail
RESULTS={res}; SCRATCH={scratch}; TREE={tree}; KEEP=0; CNAME={name}; DOCKER=({stub}); FETCH_PID=""; LOGGER=""
source {repo}/serving/m0_20261104_realprobe/box/rp_lib.sh
stop_fetcher() {{ :; }}
HARD_END=$(( $(date +%s)+8 )); STAGE_END=$(( HARD_END-150 ))
{cleanup}
cleanup
printf 'CLEANUP_DONE=%s SCRATCH_PRESENT=%s\\n' "$(test -f "$RESULTS/.cleanup_done" && echo yes || echo no)" "$(test -d "$SCRATCH" && echo yes || echo no)"
'''
 sp=root/'fixture.sh'; sp.write_text(script); t=time.monotonic(); r=subprocess.run(['bash',str(sp)],capture_output=True,text=True,timeout=15)
 print('CLEANUP rc',r.returncode,'wall_s',round(time.monotonic()-t,2),'stdout',r.stdout.strip(),'stderr',r.stderr.strip()[-200:])
 r=subprocess.run(['docker','inspect','-f','{{.State.Running}}',name],capture_output=True,text=True)
 print('REAL_CONTAINER_STILL_RUNNING',r.stdout.strip())
 # A completed marker does not stop the watchdog's first TERM. Use our own disposable sleep as the victim.
 victim=subprocess.Popen(['sleep','60'])
 try:
  sw=root/'watchdog.sh'; sw.write_text(f'''set -euo pipefail
source {repo}/serving/m0_20261104_realprobe/box/rp_lib.sh
RESULTS={res}; HARD_END=$(( $(date +%s)+16 )); STAGE_END=$(date +%s)
watchdog {victim.pid}
''')
  r=subprocess.run(['bash',str(sw)],capture_output=True,text=True,timeout=5)
  print('COMPLETED_CLEANUP_WATCHDOG_VICTIM_RC',victim.wait(timeout=2),'WATCHDOG_RC',r.returncode)
 finally:
  if victim.poll() is None: victim.kill(); victim.wait()
finally:
 subprocess.run(['docker','rm','-f',name],capture_output=True,text=True,timeout=20)
print('ARTIFACTS',root)
