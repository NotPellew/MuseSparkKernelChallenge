"""VM-HOST operational control only: no GPU, candidate, compiler, package install or volumes."""
import datetime
import json
import os
from pathlib import Path
import shutil
import shlex
import signal
import subprocess
import sys
import time

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=False)
T0 = time.monotonic()
ENV = {k:v for k,v in os.environ.items() if k not in ('DOCKER_HOST','DOCKER_CONTEXT')}
R = {'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(), 'purpose':'LIVE_CPU_CONTAINER_GUARD_ONLY', 'gpu_work':False}
CID = None
UNIT = 'okc-guard-canary-' + str(os.getpid())
CLIENT = OTHER = None


def run(args, check=True):
    p = subprocess.run(args, env=ENV, text=True, capture_output=True, timeout=12)
    if check and p.returncode:
        raise RuntimeError(str(args[:3])+' rc='+str(p.returncode)+' '+p.stderr[-500:])
    return p


def procs(cid):
    p = run(['docker','top',cid,'-eo','pid'])
    return [int(s.strip()) for s in p.stdout.splitlines()[1:] if s.strip()]


def birth(pid):
    try:
        fields = Path('/proc/'+str(pid)+'/stat').read_text().rsplit(')',1)[1].split()
        return None if fields[0]=='Z' else fields[19]
    except FileNotFoundError:
        return None


try:
    assert os.geteuid()==0
    assert Path('/proc/1/comm').read_text().strip()=='systemd'
    for name in ('docker','systemctl','systemd-run','busctl'):
        assert shutil.which(name),name
    ctx=json.loads(run(['docker','context','inspect']).stdout)[0]
    assert ctx['Endpoints']['docker']['Host']=='unix:///var/run/docker.sock'
    main=json.loads(run(['docker','inspect','okc_dev']).stdout)[0]
    assert main['State']['Running'] is True
    assert main['HostConfig'].get('PidMode','') not in ('host',) and not main['HostConfig'].get('PidMode','').startswith('container:')
    assert main['Config']['Cmd']==['sleep','infinity'],main['Config']['Cmd']
    states=list(Path('/home/okc/okc_dev/jobs').glob('*/state'))
    assert not [str(p) for p in states if p.read_text().strip() in ('queued','running')]
    R['main_container']={'id':main['Id'],'image':main['Image'],'pid_mode':main['HostConfig'].get('PidMode','')}
    cmd='import sys,hashlib,json;print(json.dumps(dict(executable=sys.executable,version=sys.version,sha256=hashlib.sha256(open(sys.executable,"rb").read()).hexdigest())))'
    R['actual_container_python']=json.loads(run(['docker','exec',main['Id'],'python3','-c',cmd]).stdout)
    CID=run(['docker','create','--name',UNIT,'--network','none','--entrypoint','sleep',main['Image'],'infinity']).stdout.strip()
    assert len(CID)==64 and all(c in '0123456789abcdef' for c in CID)
    run(['docker','start',CID])
    OTHER=subprocess.Popen(['sleep','60'])
    payload='import os,signal,time,json;signal.signal(signal.SIGTERM,signal.SIG_IGN);p=os.fork();\nif p==0:\n os.setsid();p=os.fork();\n if p:os._exit(0)\n print(json.dumps(dict(role="escaped_grandchild",pid=os.getpid())),flush=True)\ntime.sleep(60)'
    payload_log=(OUT/'payload.log').open('wb')
    CLIENT=subprocess.Popen(['docker','exec',CID,'python3','-c',payload],env=ENV,stdout=payload_log,stderr=subprocess.DEVNULL)
    until=time.monotonic()+5
    while time.monotonic()<until:
        ps=procs(CID)
        if len([p for p in ps if birth(p)])>=3:
            break
        time.sleep(.05)
    assert len([p for p in ps if birth(p)])>=3
    recorded={p:birth(p) for p in ps if birth(p)}
    R['recorded_host_pids']=recorded
    roles=[json.loads(line) for line in (OUT/'payload.log').read_text().splitlines() if line.strip()]
    roles=[x for x in roles if x.get('role')=='escaped_grandchild']
    assert len(roles)==1,roles
    ns_pid=roles[0]['pid']
    matches=[]
    for p in recorded:
        status=Path('/proc/'+str(p)+'/status').read_text()
        nspid=[line for line in status.splitlines() if line.startswith('NSpid:')]
        if nspid and int(nspid[0].split()[-1])==ns_pid:
            matches.append(p)
    assert len(matches)==1,matches
    escaped_pid=matches[0]
    R['identified_escaped_grandchild']={'namespace_pid':ns_pid,'host_pid':escaped_pid,'birth':recorded[escaped_pid]}
    # Persistent HOST timer, not the docker-exec client's cgroup, owns the kill.
    expiry_us=time.monotonic_ns()//1000+2000000
    run(['systemd-run','--unit='+UNIT,'--on-boot='+str(expiry_us)+'us','--timer-property=AccuracySec=1ms',
         '--timer-property=RandomizedDelaySec=0','--property=TimeoutStartSec=8s',shutil.which('docker'),'kill',CID])
    R['timer_readback']=run(['systemctl','show',UNIT+'.timer','-p','ActiveState','-p','NextElapseUSecMonotonic','-p','TimersMonotonic']).stdout
    assert 'ActiveState=active' in R['timer_readback']
    obj=shlex.split(run(['busctl','call','org.freedesktop.systemd1','/org/freedesktop/systemd1',
                        'org.freedesktop.systemd1.Manager','GetUnit','s',UNIT+'.timer']).stdout)[1]
    expiry=run(['busctl','get-property','org.freedesktop.systemd1',obj,
                'org.freedesktop.systemd1.Timer','NextElapseUSecMonotonic']).stdout.split()
    assert expiry==['t',str(expiry_us)],expiry
    R['absolute_timer_target_us']=expiry_us
    R['absolute_timer_actual_us']=int(expiry[1])
    R['service_readback']=run(['systemctl','show',UNIT+'.service','-p','ExecStart','-p','TimeoutStartUSec']).stdout
    assert CID in R['service_readback'] and 'kill' in R['service_readback']
    CLIENT.kill();CLIENT.wait(timeout=3)
    assert birth(escaped_pid)==recorded[escaped_pid]
    R['exec_client_dead_while_container_children_live']=True
    until=time.monotonic()+12
    while time.monotonic()<until:
        stopped=json.loads(run(['docker','inspect',CID]).stdout)[0]['State']['Running'] is False
        if stopped and not [p for p,b in recorded.items() if birth(p)==b]:
            break
        time.sleep(.1)
    R['survivors']=[p for p,b in recorded.items() if birth(p)==b]
    assert stopped and not R['survivors']
    assert OTHER.poll() is None
    R['unrelated_control_survives']=True
    R['service_result']=run(['systemctl','show',UNIT+'.service','-p','Result','-p','ExecMainStatus']).stdout
    assert 'Result=success' in R['service_result'] and 'ExecMainStatus=0' in R['service_result']
    R['status']='PASS'
except BaseException as e:
    R['status']='INVALID';R['error']=type(e).__name__+': '+str(e)
finally:
    if CLIENT and CLIENT.poll() is None:
        CLIENT.kill();CLIENT.wait(timeout=3)
    if 'payload_log' in globals():payload_log.close()
    if OTHER and OTHER.poll() is None:
        OTHER.kill();OTHER.wait(timeout=3)
    if CID:
        p=run(['docker','rm','-f',CID],check=False);R['canary_remove_rc']=p.returncode
        if p.returncode:R['status']='INVALID'
    run(['systemctl','stop',UNIT+'.timer',UNIT+'.service'],check=False)
    R['elapsed_s']=time.monotonic()-T0
    (OUT/'receipt.json').write_text(json.dumps(R,indent=2)+'\n')
    print(json.dumps(R,indent=2),flush=True)
sys.exit(0 if R['status']=='PASS' else 3)
