"""Read-only preservation checks and preparation handoff; never imports session.py."""
from pathlib import Path
import hashlib,json,os,stat,subprocess
root=Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge');os.chdir(root)
ops=Path(__file__).resolve().parent;packet=root/'serving/m0e_companion_20261109_v3'
now=subprocess.check_output(['date','-u','+%Y-%m-%dT%H:%M:%SZ'],text=True).strip()
base=json.loads((ops/'preparation_baseline.json').read_text())
paths=json.loads((ops/'paths.json').read_text());dest=root/paths['results']
def meta(p):
 s=p.lstat()
 d=dict(type='directory' if stat.S_ISDIR(s.st_mode) else 'file' if stat.S_ISREG(s.st_mode) else 'symlink' if stat.S_ISLNK(s.st_mode) else 'other',mode=oct(stat.S_IMODE(s.st_mode)),uid=s.st_uid,gid=s.st_gid,size=s.st_size,mtime_ns=s.st_mtime_ns,inode=s.st_ino)
 if d['type']=='file':d['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
 if d['type']=='symlink':d['target']=os.readlink(p)
 return d
def snapshot(p):return {'.':meta(p),**{str(q.relative_to(p)):meta(q) for q in sorted(p.rglob('*'))}}
problems=[]
for name,record in base['earlier_ops'].items():
 if snapshot(root/name)!=record:problems.append('earlier ops changed: '+name)
for name,record in base['sealed_packet_files'].items():
 if meta(packet/name)!=record:problems.append('sealed packet changed: '+name)
if snapshot(root/'h200/results/m0e_20261109T130658Z')!=base['main_results']:problems.append('main job results changed')
if meta(root/'h200/HOLD_START')!=base['hold_start']:problems.append('HOLD_START changed')
if meta(root/'h200/results/.last_start_attempt')!=base['last_start_attempt']:problems.append('last start attempt changed')
for marker in ('session.started','start.requested','start_budget_epoch','fuse.deadline','HOLD_START.moved','emergency_stop.sh'):
 if (ops/marker).exists():problems.append('unexpected run artifact '+marker)
assert dest.is_dir() and not list(dest.iterdir()) and os.access(dest,os.W_OK|os.X_OK)
assert not problems,problems
for name in ['session.py','stop_plan.py','remote_preflight.sh','host_memory.sh']:
 assert (ops/name).read_bytes()==(packet/'box/operator'/name).read_bytes(),name
assert (ops/'session.py').read_bytes()!=(root/'serving/m0e_20261109_v16/box/operator/session.py').read_bytes()
assert (ops/'session.py').read_bytes()!=(root/'serving/m0e_companion_20261109_v2/box/operator/session.py').read_bytes()
expected=(packet/'box/operator/check_pins.template.sh').read_text()
for key,value in [('PREREG','ac235dd14710844383d81838d39e90d9'),('PINS','14a97e0a087949e5b36ee1d9c702bd85'),('MD5SUMS','f148ca596c2869dcc064a118924c1063')]:expected=expected.replace('__'+key+'_MD5__',value)
assert (ops/'check_pins.sh').read_text()==expected
scope=json.loads((ops/'sync_scope_audit.json').read_text())
# Final source list expansion comparison, without changing any earlier evidence.
expanded=set()
for line in (packet/'box/operator/SYNC_FILES.txt').read_text().splitlines():
 line=line.strip()
 if not line or line.startswith('#'):continue
 p=root/line
 expanded.update(str(q.relative_to(root)) for q in (p.rglob('*') if p.is_dir() else [p]) if q.is_file() and '__pycache__' not in q.relative_to(root).parts)
assert sorted(expanded)==(ops/'sync_files.txt').read_text().splitlines(),'SYNC_SPEC_EXPANSION_CHANGED'
perms=json.loads((ops/'preparation_permissions.json').read_text());audit=json.loads((ops/'local_path_audit.json').read_text())
assert not perms['missing_permission'] and not audit['unresolved_parent_or_access']
for entry in perms['files']:assert stat.S_IMODE((root/entry['path']).stat().st_mode)&4
for entry in perms['directories']:assert stat.S_IMODE((root/entry['path']).stat().st_mode)&5==5
systemd=json.loads((ops/'preparation_systemd_manager.json').read_text())
state=json.loads((ops/'preparation_state.json').read_text())
assert state['checks'][0]['rc']==0 and state['checks'][0]['stdout'].startswith('state STOPPED ')
assert state['checks'][1]['stdout'].splitlines()==['inactive']*4
assert state['checks'][2]['stdout'].splitlines()==['disabled']*2
receipt=dict(checked_utc=now,earlier_ops_unchanged=len(base['earlier_ops']),sealed_packet_files_unchanged=len(base['sealed_packet_files']),main_job_results_unchanged=True,HOLD_START_unchanged=True,last_start_attempt_unchanged=True,no_session_execution=True,no_scope_creation=True,no_VM_start=True,operator_copies_v3_byte_identical=True,generated_check_pins_matches_v3_template=True,local_results_empty_writable=True,unresolved=problems)
(ops/'preservation_final.json').write_text(json.dumps(receipt,indent=2)+'\n')
start='python3 -u '+str(ops/'session.py')
md=['# Companion v3 operator preparation', '',f'Checked {now}. PREPARATION ONLY. Await a separate START.','',
    f'Ops: `{ops}`',f'Results: `{dest}` (fresh, empty, writable).',f'earliest_utc: `{paths["earliest_utc"]}`. No owner_go/numerics_only_confirmed fields in this harness; GO and numerics exemption remain external authority.','',
    '## Checks','',
    '- `ALL_PINS_VERIFIED`; current packet seals: PREREG `ac235dd14710844383d81838d39e90d9`, PINS `14a97e0a087949e5b36ee1d9c702bd85`, MD5SUMS `f148ca596c2869dcc064a118924c1063`.',
    '- session.py, stop_plan.py, remote_preflight.sh and host_memory.sh equal the sealed v3 source bytes. check_pins.sh equals its template after exactly the three seal substitutions. session.py differs from v16 and companion v2.',
    f'- Exact prescribed sync expansion: {scope["file_count"]} files ({scope["packet_file_count"]} packet, {scope["dependency_file_count"]} dependencies). Eight companion Python files and pytest.ini included; all h200/results paths excluded, including main-job results.',
    f'- Permissions: {len(perms["files"])} files o+r, {len(perms["directories"])} repo-relative parent directories o+rx; zero failures. Repo root and its ancestors excluded.',
    f'- Local path audit: {len(audit["rows"])} entries, {len(audit["mark_paths"])} mark call sites, {len(audit["command_label_call_sites"])} command-label call sites; zero unresolved parent/access issues. See LOCAL_PATH_AUDIT.md, local_path_audit.json and input_parent_index.json.',
    '- Results root exists before session.py:146 (mkdir without parents=True); rsync:151 creates nested paths before hash reads:158. Incremental-only archive parents:166 use parents=True before move:167.',
    '- Ops receipt/log/mark parents exist (session.py:18-22,102,139-140,154-169,207,271-272,301-321,371). Fuse script/log parents exist; hold_original is copied at 272 before fuse read/restore at 313. Transient unit parent exists; app.slice exists, with readable events/procs controls and writable kill control by stat/access checks only (session.py:34-54,61-67,313-321).',
    '- stop_plan.py has no direct filesystem I/O (24,51-152). vmctl.sh uses existing h200/results and h200 parents for lock/start/log/HOLD paths; full inventory and metadata are in the audit.',
    f'- Preservation: {receipt["earlier_ops_unchanged"]} earlier ops directories, {receipt["sealed_packet_files_unchanged"]} packet files, main results, HOLD_START and .last_start_attempt unchanged; no run marker or fuse artifact in new ops.',
    '', '## Read-only states', '',
    '- User manager answers. is-system-running: `degraded` (rc 1). Version: `259.9-0ubuntu0.1` (rc 0). ControlGroup query: rc 0, `/user.slice/user-1000.slice/user@1000.service`.',
    '- No scope was created during preparation. Actual transient scope creation/command execution remains unverified until START. No manager reset, repair, restart or cgroup writes were performed.',
    '- VM: `'+state['checks'][0]['stdout'].strip()+'` (rc 0). Keeper/watchdog timers and services: inactive; timers: disabled.',
    '', '## Launcher and preconditions', '',
    '- session.py:347 launches serving/m0e_companion_20261109_v3/box/detached.sh; detached.sh:15 launches this packet\'s run_m0e.sh.',
    '- New command containment uses manager ControlGroup lookup at session.py:34-36 and its per-command scopes at 61-95. Failure records OPERATOR_COMMAND_NOT_CONTAINED and returns 125. Cleanup split/finally:226-264; scoped fuse:313-321. All are v3 bytes.',
    '- Before VM start: nonblocking exclusive locks:269-270; HOLD_START:271-272; pins:274,290; local SHA:275,291; STOPPED:276,289; inactive/disabled timers:277-280,292-295; valid earliest_utc and wait:282-287; one-hour spacing:288; price quote uniqueness/USD/GPU hour/0 <= price < 3:298-303; syntax/armed active fuse/deadline readback:323-327; price freshness <=20 s:328; only then HOLD rename:329 and start:330-331.',
    '', '## Dependencies outside current and inherited seals', '',
    f'{len(scope["outside_current_packet_sealed_coverage"])} external files are outside direct/current seal coverage; {len(scope["covered_only_by_verified_v16_seals_or_its_PINNED_MANIFEST"])} are covered by independently verified v16/realprobe pins, leaving {len(scope["outside_current_and_inherited_seals"])} below. All are in the prescribed sync list and have local SHA256 hashes. No changes were made to remove or modify them. See sync_scope_audit.json for the complete coverage inventory.','']
md += ['- `'+n+'`' for n in scope['outside_current_and_inherited_seals']]
md += ['', 'The broad directory sync also includes unsealed packet report/review/test-output metadata; enumerated separately in sync_scope_audit.json. Coverage here is the packet and its verified inherited pin closure, not an assertion about unrelated historical seals.', '',
       '## Budget (PREREG claims, not measurements of this unrun job)', '',
       'Expected 7.62–10.35 GPU-min; last stop-watch 27.50 min; local arithmetic ceiling 29.00 min under the 30 GPU-min cap. STOP_NOT_CONFIRMED does not guarantee cloud shutdown.', '',
       '## Start command — only after START', '', '```bash',start,'```','',
       '## Preparation-only helper correction','',
       'The dependency helper initially looked for official config files one directory too high (manifest/config.json). Its local path was corrected to manifest/official/config.json and the complete helper reran successfully. No sealed or operator-copy file was changed.','']
(ops/'PREPARATION_REPORT.md').write_text('\n'.join(md)+'\n')
print('PRESERVATION_PASS',receipt['earlier_ops_unchanged'],'EARLIER_OPS',receipt['sealed_packet_files_unchanged'],'SEALED_PACKET_FILES')
print('RESULTS_EMPTY_WRITABLE',str(dest))
print('REPORT',str(ops/'PREPARATION_REPORT.md'))
# Last substantive preparation check: actual sha256sum -c, with the full output retained privately in this ops directory.
r=subprocess.run(['sha256sum','-c',str(ops/'local_sync_sha256.txt')],cwd=root,capture_output=True,text=True,timeout=60)
(ops/'local_sync_sha256.final.stdout').write_text(r.stdout);(ops/'local_sync_sha256.final.stderr').write_text(r.stderr)
(ops/'local_sync_sha256.final.rc').write_text(str(r.returncode)+'\n')
(ops/'local_sync_sha256.final.json').write_text(json.dumps(dict(checked_utc=now,command=['sha256sum','-c',str(ops/'local_sync_sha256.txt')],cwd=str(root),rc=r.returncode,ok_lines=sum(x.endswith(': OK') for x in r.stdout.splitlines()),stderr_empty=not r.stderr),indent=2)+'\n')
with (ops/'PREPARATION_REPORT.md').open('a') as f:f.write('\nFinal `sha256sum -c local_sync_sha256.txt`: rc '+str(r.returncode)+', '+str(sum(x.endswith(': OK') for x in r.stdout.splitlines()))+' OK lines.\n')
print('FINAL_SHA256_RC',r.returncode,'OK_LINES',sum(x.endswith(': OK') for x in r.stdout.splitlines()))
if r.returncode:raise SystemExit(r.returncode)
print('PREPARATION_COMPLETE_NO_SESSION_NO_START')
