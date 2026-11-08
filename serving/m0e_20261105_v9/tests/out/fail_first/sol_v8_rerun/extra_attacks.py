import os,sys,json,subprocess,pathlib,importlib.util,contextlib,io,time,stat,hashlib
P=pathlib.Path;A=P(os.environ['DEV_JOB_ARTIFACTS']);PK=P(os.environ['DEV_JOB_SCRATCH'])/'repo/serving/m0e_20261105_v8'
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
H=load('f2',PK/'tests/fixtures_stage2b.py');out=[]
for name,cap,health in [('health_control',600.0,601.0),('health_plan_mismatch',602.0,601.0)]:
 d=A/name;d.mkdir();dd,w=H.build(d);w['arms']['patched']['rec']['caps']['health_s']=cap;w['arms']['patched']['rec']['health_s']=health;H.write(dd,w)
 with contextlib.redirect_stdout(io.StringIO()):rc=H.S.final(d)
 s=json.loads((dd/'score.json').read_text());out.append(dict(case=name,rc=rc,verdict=s['verdict'],findings=s['findings']))
d=A/'device_refusal';d.mkdir();before=os.lstat('/dev/null')
r=subprocess.run([sys.executable,'-I','-B',str(PK/'box/idle_guard.py'),'start',str(d),str(int(time.time())+60),str(os.getpid())],env={**os.environ,'IDLE_FLAG':'/dev/null'},capture_output=True,text=True,timeout=15)
after=os.lstat('/dev/null');out.append(dict(case='real_character_device_refusal',rc=r.returncode,character_device=stat.S_ISCHR(before.st_mode),unchanged=(before.st_ino,before.st_mode,before.st_mtime_ns)==(after.st_ino,after.st_mode,after.st_mtime_ns),res_files=[p.name for p in d.iterdir()],stderr=r.stderr))
d=A/'directory_symlink_lock_refusal';d.mkdir();real=d/'real';real.mkdir();ln=d/'ln';ln.symlink_to(real);res=d/'res';res.mkdir()
r=subprocess.run([sys.executable,'-I','-B',str(PK/'box/idle_guard.py'),'start',str(res),str(int(time.time())+60),str(os.getpid())],env={**os.environ,'IDLE_FLAG':str(ln/'FLAG')},capture_output=True,text=True,timeout=15)
out.append(dict(case='symlinked_lock_directory',rc=r.returncode,target_files=[p.name for p in real.iterdir()],stderr=r.stderr))
print(json.dumps(out,indent=2));(A/'extra_attacks.json').write_text(json.dumps(out,indent=2)+'\n')
