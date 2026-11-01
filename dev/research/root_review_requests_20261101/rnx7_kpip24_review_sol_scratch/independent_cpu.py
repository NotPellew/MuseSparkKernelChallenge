import ast, copy, hashlib, importlib.util, json, os, pathlib, re, runpy, signal, stat, subprocess, sys, time, types
ROOT=pathlib.Path.cwd()
S=ROOT/'dev/research/root_review_requests_20261101/rnx7_kpip24_review_sol_scratch'
TMP=pathlib.Path(os.environ['TMPDIR'])
J=ROOT/'dev/research/portable_jobs_2026-10-31'
K=ROOT/'dev/research/kperm3_imad_prof_2026-10-31'
results=[]
def record(name, ok, **details):
 results.append({'name':name,'pass':bool(ok),**details})
 print(('PASS ' if ok else 'FAIL ')+name,flush=True)
 assert ok, details
def load(p,name):
 spec=importlib.util.spec_from_file_location(name,p)
 mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
 return mod
def shell_run(argv, env=None, cap=20):
 return subprocess.run(argv,env=env,cwd=ROOT,capture_output=True,text=True,timeout=cap)
def env(**kw):
 d=dict(os.environ)
 for k in list(d):
  if k.startswith(('J1B_','J3_','KPIP_')): d.pop(k)
 d.update(kw)
 return d
def write(p,data):
 p.parent.mkdir(parents=True,exist_ok=True); p.write_text(data)
 return p
def same(a,b): return a.read_bytes()==b.read_bytes()

# Identity scope: compare actual old and new files, and program AST outside the repair.
for f in ('j3_gate.py','expect_j3_rnx6.json','expect_j3_rnx6w.json'):
 record('cold byte identity '+f,same(J/'j3_cold_v6'/f,J/'j3_cold_v7'/f))
for f in ('kpip_supervisor.py','prof_analyze_v2.py'):
 record('KPIP v23 byte identity '+f,same(K/'v2_3'/f,K/'v2_4'/f))
old=ast.parse((K/'v2_3/prof_drv_v2.py').read_text()); new=ast.parse((K/'v2_4/prof_drv_v2.py').read_text())
fns=lambda tree:{n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
o,n=fns(old),fns(new)
changed=[k for k in o if o[k]!=n.get(k)]
record('KPIP old driver functions unchanged except main',changed==['main'],changed=changed)
om=next(x for x in old.body if isinstance(x,ast.FunctionDef) and x.name=='main')
nm=copy.deepcopy(next(x for x in new.body if isinstance(x,ast.FunctionDef) and x.name=='main'))
ix=next(i for i,x in enumerate(nm.body) if isinstance(x,ast.Assign) and isinstance(x.value,ast.Call) and getattr(x.value.func,'id','')=='ncu_prewarm')
stop=next(i for i in range(ix,len(nm.body)) if isinstance(nm.body[i],ast.Assign) and any(getattr(t,'id','')=='tb' for t in nm.body[i].targets))
del nm.body[ix:stop]
record('KPIP main AST equals v23 after deleting prewarm block',ast.dump(om)==ast.dump(nm))

# Read failed real receipts independently: no peer reviews.
packet=ROOT/'h200/results/testfirst_recovery_20261101T0055Z_jobs'
failed=json.loads((packet/'kpip-v23_packet/B_rnx4w_kperm3.manifest.json').read_text())
base=failed['receipt_baseline']['files']
post=failed['receipt_post']['files']
newmaps=sorted(set(post)-set(base))
binarymaps=[p for p in newmaps if post[p].get('hashed')]
record('real KPIP failure adds exact two binary mappings',len(binarymaps)==2 and {pathlib.Path(p).name for p in binarymaps}=={'libnvperf_host.so','libnvidia-ptxjitcompiler.so.580.173.02'},binarymaps=binarymaps)

# Import driver only: its top level is stdlib; do not run main or CDLL.
drv=load(K/'v2_4/prof_drv_v2.py','sol_drv')
D='/opt/nvidia/nsight-compute/2025.3.1/target/linux-desktop-glibc_2_11_3-x64'
inj=D+'/libcuda-injection.so'; host=D+'/libnvperf_host.so'; ptx='/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.580.173.02'
for label,after,want in [('missing host',{inj,ptx},False),('missing ptx',{inj,host},False),('only host new',{inj,host,ptx},True)]:
 before={inj,ptx} if want else {inj}
 it=iter((before,after)); calls=[]
 r=drv.ncu_prewarm(receipt=lambda:{'files':{p:{} for p in next(it)}},loader=calls.append)
 record('prewarm '+label,r['ok']==want and calls==[host,drv.PTXJIT_SONAME],receipt=r,loads=calls)

# Use real stdlib stat/hash collector against synthetic maps of ordinary owned files.
# No ELF load, compiler, GPU, or real process mappings. Test-only system-directory binding.
M=TMP/'mapping_fakes'; M.mkdir()
injf=write(M/'libcuda-injection.so','injection fake bytes')
hostf=write(M/'libnvperf_host.so','host fake bytes')
ptxf=write(M/'libnvidia-ptxjitcompiler.so.580.173.02','ptx fake bytes')
maps=M/'maps.txt'; mapped=[injf]
def update_maps():
 lines=[]
 for p in mapped:
  st=p.stat(); dev=f'{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}'
  lines.append(f'1000-2000 r-xp 00000000 {dev} {st.st_ino} {p}\n')
 maps.write_text(''.join(lines))
def receipt(hash_files=False,prior=None):
 update_maps(); return drv.map_receipt(hash_files=hash_files,maps=str(maps),prior=prior)
def loader(target):
 p=hostf if target==str(hostf) else ptxf
 if p not in mapped: mapped.append(p)
dirs=drv.PTXJIT_DIRS; drv.PTXJIT_DIRS=(str(M),)
pw=drv.ncu_prewarm(receipt=receipt,loader=loader)
drv.PTXJIT_DIRS=dirs
b=receipt(True)
record('prewarm objects become hashed baseline',pw['ok'] and all(b['files'][str(p)]['sha256']==hashlib.sha256(p.read_bytes()).hexdigest() and b['files'][str(p)]['identity_ok'] for p in (injf,hostf,ptxf)),prewarm=pw)
record('unchanged maps accepted mid and post',not drv.receipt_diff(b,receipt(False,b))[0] and not drv.receipt_diff(b,receipt(True))[0])
extra=write(M/'later.so','later'); mapped.append(extra)
bad=drv.receipt_diff(b,receipt(False,b))[0]
record('later new mapping rejected mid',any('newly loaded mapping' in x for x in bad),why=bad)
mapped.remove(extra)
hostf.write_text('changed fake host bytes')
bad=drv.receipt_diff(b,receipt(True))[0]
record('later same inode bytes rejected post',any('sha256' in x for x in bad),why=bad)
hostf.write_text('host fake bytes')
replacement=write(M/'replacement','replacement host'); replacement.replace(hostf)
bad=drv.receipt_diff(b,receipt(False,b))[0]
record('later replacement inode rejected mid',any('inode' in x for x in bad),why=bad)
mapped.remove(ptxf)
bad=drv.receipt_diff(b,receipt(False,b))[0]
record('later removed mapping rejected mid',any('mapping removed' in x for x in bad),why=bad)

# Exact new log-creation statements, fixed PID AND fixed UUID, real mkdtemp/O_EXCL.
wrapper=J/'j1b_v7/j1b_run_v7.py'
wt=ast.parse(wrapper.read_text()); main=next(x for x in wt.body if isinstance(x,ast.FunctionDef) and x.name=='main')
logassign=next(x for x in main.body if isinstance(x,ast.Assign) and any(getattr(t,'id','')=='log' for t in x.targets))
setup=next(x for x in main.body if isinstance(x,ast.Try) and isinstance(x.body[0],ast.If))
fdassign=next(x for x in setup.body if isinstance(x,ast.Assign) and any(getattr(t,'id','')=='fd' for t in x.targets))
fragment=ast.Module(body=[logassign,setup.body[0],fdassign],type_ignores=[])
code=compile(fragment,'<exact v7 log creation AST>','exec')
import tempfile
fakeos=types.SimpleNamespace(environ={'TMPDIR':str(TMP)},path=os.path,getpid=lambda:89,open=os.open,O_WRONLY=os.O_WRONLY,O_CREAT=os.O_CREAT,O_EXCL=os.O_EXCL)
fixed=types.SimpleNamespace(uuid4=lambda:types.SimpleNamespace(hex='0'*32))
logs=[]
for _ in range(2):
 ns={'os':fakeos,'tempfile':tempfile,'uuid':fixed}; exec(code,ns); os.close(ns['fd']); logs.append(pathlib.Path(ns['log']))
record('same PID and UUID create distinct private logs',logs[0]!=logs[1] and all(stat.S_IMODE(p.parent.stat().st_mode)==0o700 and p.exists() for p in logs),logs=list(map(str,logs)))

# Real wrapper with only harmless owned shell jobs. No real job scripts, git, compiler or libraries.
fakejob=write(TMP/'pass_job.sh','echo "${J1B_RUN_TAG:-J1B} VERDICT x=PASS (exit 0; fake)"\n')
for tag in ('J1B','J3'):
 r=shell_run([sys.executable,str(wrapper)],env(J1B_RUN_JOB=str(fakejob),J1B_RUN_TAG=tag,J1B_RUN_DEADLINE_S='5'))
 record('actual wrapper fake PASS '+tag,r.returncode==0 and f'{tag} RUN VERDICT x=PASS' in r.stdout,rc=r.returncode,stdout=r.stdout)
exists=write(TMP/'existing.log','PRESERVE\n')
r=shell_run([sys.executable,str(wrapper)],env(J1B_RUN_JOB=str(fakejob),J1B_RUN_LOG=str(exists),J1B_RUN_DEADLINE_S='5'))
record('explicit log collision invalid without truncation',r.returncode==3 and 'FileExistsError' in r.stdout and exists.read_text()=='PRESERVE\n',stdout=r.stdout)
sleepjob=write(TMP/'sleep_job.sh','echo ready\nsleep 30\necho "J1B VERDICT x=PASS (exit 0; fake)"\n')
r=shell_run([sys.executable,str(wrapper)],env(J1B_RUN_JOB=str(sleepjob),J1B_RUN_DEADLINE_S='1'),cap=15)
record('actual wrapper deadline invalid',r.returncode==3 and 'outer deadline 1s reached' in r.stdout and '0 survivors' in r.stdout,stdout=r.stdout)
siglog=TMP/'signal_job.log'
p=subprocess.Popen([sys.executable,str(wrapper)],cwd=ROOT,env=env(J1B_RUN_JOB=str(sleepjob),J1B_RUN_LOG=str(siglog),J1B_RUN_DEADLINE_S='10'),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
end=time.monotonic()+3
while time.monotonic()<end:
 if siglog.exists() and 'ready' in siglog.read_text(): break
 time.sleep(.02)
p.send_signal(signal.SIGTERM); out,err=p.communicate(timeout=15)
side=pathlib.Path(str(siglog)+'.verdict').read_text()
record('actual wrapper TERM remains invalid sidecar',p.returncode==3 and 'cancelled by signal 15' in side and 'rc 3' in side,sidecar=side,stdout=out)

# Fake interpreter runs actual preflight with fake torch/SGLang modules ONLY.
fakepy=write(TMP/'fake_python', '#!'+sys.executable+'\n'+r'''
import contextlib, os, runpy, sys, types
mode=os.environ.get('SOL_FAKE_PROBE_MODE','warm')
class Flag:
 @contextlib.contextmanager
 def override(self,value):
  assert value is True
  os.environ['SOL_FAKE_CRASH_ACTIVE']='1'
  try: yield
  finally: os.environ.pop('SOL_FAKE_CRASH_ACTIVE',None)
flag=Flag()
sys.modules['torch']=types.SimpleNamespace(bfloat16='FAKE_BF16')
sys.modules['sglang.srt.environ']=types.SimpleNamespace(envs=types.SimpleNamespace(SGLANG_CRASH_ON_JIT_COMPILE=flag))
def call(*args):
 assert os.environ.get('SOL_FAKE_CRASH_ACTIVE')=='1'
 if mode=='cold': raise RuntimeError('SGLANG_CRASH_ON_JIT_COMPILE')
 if mode=='unknown': raise RuntimeError('unexpected fake error')
for name,fn in [('sglang.kernels.ops.moe.moe_wna16_marlin','_jit_moe_wna16_marlin_module'),('sglang.kernels.ops.quantization.gptq_marlin_repack','_jit_gptq_marlin_repack_module'),('sglang.kernels.ops.activation.activation','activation_module')]:
 sys.modules[name]=types.SimpleNamespace(**{fn:call})
if mode=='setup': del sys.modules['sglang.srt.environ']
args=[a for a in sys.argv[1:] if a!='-u']
assert len(args)==1 and args[0].endswith('sgl_warm_preflight_v7.py'),args
runpy.run_path(args[0],run_name='__main__')
''')
fakepy.chmod(0o700)
for mode,rc,state in [('warm',0,'warm'),('cold',3,'cold'),('unknown',3,'unknown'),('setup',3,'unknown')]:
 r=shell_run([str(fakepy),str(J/'j1b_v7/sgl_warm_preflight_v7.py')],env(SOL_FAKE_PROBE_MODE=mode))
 record('actual preflight with fake modules '+mode,r.returncode==rc and json.loads(r.stdout.split('J1B PREFLIGHT ')[1])['state']==state,stdout=r.stdout)
trees=[ast.parse(p.read_text()) for p in (J/'j1b_v7/sgl_warm_preflight_v7.py',ROOT/'problems/decode_layer/stack/stack10r/cand_stack10rnx6w.py',ROOT/'problems/decode_layer/stack/stack10r/cand_stack10rnx6.py')]
probes=[next(ast.literal_eval(x.value) for x in t.body if isinstance(x,ast.Assign) and any(getattr(a,'id','')=='SGL_JIT_PROBES' for a in x.targets)) for t in trees]
record('probe tuple identical both actual candidates',probes[0]==probes[1]==probes[2])

# W1/W2: exact pinned job prefix through preflight rc gate; only cwd git discovery replaced.
# Prefix stops before hook control, so real driver/candidate code is never imported.
src=(J/'j1b_v7/j1b_job.sh').read_text().split('# --- hook positive control:')[0]
cwdline='cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"'
assert src.count(cwdline)==1
src=src.replace(cwdline,': # reviewer already sets cwd; no Git allowed')+'\nexit 0\n'
tk=TMP/'toolkit'; tk2=TMP/'other_toolkit'
for t in (tk,tk2):
 f=write(t/'bin/nvcc','#!/bin/sh\nexit 99\n'); f.chmod(0o700)
alias=TMP/'toolkit_alias'; alias.symlink_to(tk,target_is_directory=True)
def cache(name,lines):
 root=TMP/name
 for k,line in zip(('moe_wna16_marlin','gptq_marlin_repack','activation'),lines):
  d=root/'sm90a'/k/'build-0/deps-0'; write(d/'x.so','fake not ELF'); write(d/'build.ninja',line+'\n')
 return root
line='nvcc = '+str(alias/'bin/nvcc')
c=cache('good_cache',[line]*3)
nonunique=cache('two_cache',[line,'nvcc = '+str(tk/'bin/nvcc'),line])
missing=cache('missing_cache',['no compiler']*3)
relative=cache('relative_cache',['nvcc = relative/bin/nvcc']*3)
cases=[('alias warm',c,str(tk),'warm',0),('unset warm',c,None,'warm',0),('different toolkit',c,str(tk2),'warm',3),('nonunique',nonunique,str(tk),'warm',3),('missing nvcc line',missing,str(tk),'warm',3),('relative prefix',relative,str(tk),'warm',3),('cold preflight',c,str(tk),'cold',3),('unknown preflight',c,str(tk),'unknown',3),('setup preflight',c,str(tk),'setup',3)]
for i,(name,cachepath,home,mode,rc) in enumerate(cases):
 outdir=TMP/f'job_prefix_{i}'
 e=env(J1B_V7_WRAPPED='1',J1B_RUN_TAG='J1B',J1B_V5_INNER_DEADLINE_S='120',J1B_PYTHON=str(fakepy),J1B_OUT=str(outdir),J1B_SGL_SRC=str(cachepath),SOL_FAKE_PROBE_MODE=mode)
 e.pop('CUDA_HOME',None)
 if home is not None: e['CUDA_HOME']=home
 r=shell_run(['bash','-c',src],e)
 (S/f'prefix_{i}.log').write_text(r.stdout+r.stderr)
 good=r.returncode==rc
 if name in ('alias warm','unset warm'): good=good and json.loads((outdir/'preflight.log').read_text().split('J1B PREFLIGHT ')[1])['CUDA_HOME']==str(alias)
 if name in ('different toolkit','nonunique','missing nvcc line','relative prefix'): good=good and not outdir.exists()
 if 'preflight' in name: good=good and 'preflight_sgl_not_warm' in r.stdout
 record('exact W1/W2 prefix '+name,good,rc=r.returncode)

# Fail-closed launch guards, prefix only before any lib/check/import; cwd discovery omitted.
for label,file,kw in [('warm unwrapped',J/'j1b_v7/j1b_job.sh',{}),('cold unwrapped',J/'j3_cold_v7/j3_job.sh',{}),('warm bad tag',J/'j1b_v7/j1b_job.sh',{'J1B_V7_WRAPPED':'1','J1B_RUN_TAG':'J3'}),('cold bad tag',J/'j3_cold_v7/j3_job.sh',{'J1B_V7_WRAPPED':'1','J1B_RUN_TAG':'J1B'})]:
 text=file.read_text().replace(cwdline,':')
 r=shell_run(['bash','-c',text],env(**kw))
 record('actual launch guard '+label,r.returncode==3 and 'INVALID' in r.stdout,stdout=r.stdout)
(S/'independent_results.json').write_text(json.dumps(results,indent=2)+'\n')
print('INDEPENDENT_CPU PASS',len(results),'checks',flush=True)
