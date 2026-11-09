"""Static preparation audit only. Never imports or executes the sealed session."""
from pathlib import Path
import ast
import difflib
import grp
import json
import os
import pwd
import re
import shutil
import stat
import subprocess

root = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge')
ops = Path(__file__).resolve().parent
packet = root / 'serving/m0e_companion_20261109_v3'
paths = json.loads((ops / 'paths.json').read_text())
dest = root / paths['results']
prior_ops = root / 'h200/results/m0e_ops_20261109T193336Z'
prior_dest = root / 'h200/results/m0e_20261109T193336Z'
old = json.loads((prior_ops / 'local_path_audit.json').read_text())
old_source = (root / 'serving/m0e_companion_20261109/box/operator/session.py').read_text()
source = (ops / 'session.py').read_text()
assert source.encode() == (packet / 'box/operator/session.py').read_bytes()
for name in ('stop_plan.py', 'remote_preflight.sh', 'host_memory.sh'):
    assert (ops / name).read_bytes() == (packet / 'box/operator' / name).read_bytes()
    assert (ops / name).read_bytes() == (root / 'serving/m0e_companion_20261109/box/operator' / name).read_bytes()

now = subprocess.check_output(['date', '-u', '+%Y-%m-%dT%H:%M:%SZ'], text=True).strip()
print('PATH_AUDIT_UTC', now, flush=True)
normalized = old_source.replace('m0e_companion_20261109', 'm0e_companion_20261109_v3')
before, after = normalized.splitlines(), source.splitlines()
matcher = difflib.SequenceMatcher(a=before, b=after, autojunk=False)
line_map, changes = {}, []
for tag, i, j, k, l in matcher.get_opcodes():
    if tag == 'equal':
        line_map.update({i + off + 1: k + off + 1 for off in range(j - i)})
    else:
        changes.append({'kind': tag, 'v1_start': i + 1, 'v1_end': j, 'v3_start': k + 1, 'v3_end': l})
        for n in range(i + 1, j + 1):
            line_map[n] = k + 1
assert changes == [
    {'kind':'insert','v1_start':23,'v1_end':22,'v3_start':23,'v3_end':96},
    {'kind':'replace','v1_start':25,'v1_end':29,'v3_start':99,'v3_end':101},
    {'kind':'replace','v1_start':137,'v1_end':137,'v3_start':209,'v3_end':209},
    {'kind':'insert','v1_start':154,'v1_end':153,'v3_start':226,'v3_end':226},
    {'kind':'insert','v1_start':158,'v1_end':157,'v3_start':231,'v3_end':232},
    {'kind':'insert','v1_start':178,'v1_end':177,'v3_start':253,'v3_end':264},
    {'kind':'replace','v1_start':221,'v1_end':221,'v3_start':308,'v3_end':321},
]
line_map[221] = 313
assert {n: line_map[n] for n in (30,74,94,182,185,201,221,247)} == {
    30:102,74:146,94:166,182:269,185:272,201:288,221:313,247:347}



def path_text(s):
    return (s.replace(str(prior_ops), str(ops)).replace(str(prior_dest), str(dest))
            .replace('m0e-stop-20261109t193336z', 'm0e-stop-' + ops.name.removeprefix('m0e_ops_').lower())
            .replace('serving/m0e_companion_20261109/', 'serving/m0e_companion_20261109_v3/'))


def refs(s):
    return re.sub(r'session\.py:([0-9][0-9,;\-]*)',
                  lambda m: 'session.py:' + re.sub(r'\d+', lambda n: str(line_map[int(n.group())]), m.group(1)), s)


def metadata(p):
    p = Path(p)
    exists = p.exists()
    st = p.stat() if exists else None
    ancestor = p if exists and p.is_dir() else p.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    parent_st = ancestor.stat()
    vfs = os.statvfs(ancestor)
    return {'path': str(p), 'exists': exists,
            'type': 'directory' if exists and p.is_dir() else 'file' if exists and p.is_file() else 'not yet created',
            'uid': st.st_uid if st else None, 'gid': st.st_gid if st else None,
            'owner': pwd.getpwuid(st.st_uid).pw_name if st else None,
            'group': grp.getgrgid(st.st_gid).gr_name if st else None,
            'mode': oct(stat.S_IMODE(st.st_mode)) if st else None,
            'readable': os.access(p, os.R_OK) if exists else None,
            'writable': os.access(p, os.W_OK) if exists else None,
            'nearest_existing_ancestor': str(ancestor), 'ancestor_uid': parent_st.st_uid,
            'ancestor_mode': oct(stat.S_IMODE(parent_st.st_mode)),
            'ancestor_writable_searchable': os.access(ancestor, os.W_OK | os.X_OK),
            'available_bytes': vfs.f_bavail * vfs.f_frsize, 'available_inodes': vfs.f_favail}


def absolute(s):
    if s.startswith('ops/'):
        return ops / s[4:]
    if s.startswith('dest/'):
        return dest / s[5:]
    return Path(s)


rows, problems = [], []
for prior in old['rows']:
    r = {k: path_text(v) if isinstance(v, str) else v for k, v in prior.items()
         if k not in ('path_metadata', 'parent_metadata', 'parent_exists_now')}
    r['source'] = refs(r['source'])
    r['before_use'] = re.sub(r'\b\d+\b', lambda m: str(line_map.get(int(m.group()), int(m.group()))), r['before_use'])
    if r['parent'] == 'not applicable':
        r.update(parent_exists_now=True, path_metadata=None, parent_metadata=None)
        rows.append(r)
        continue
    parent = absolute(r['parent'])
    r.update(parent=str(parent), parent_exists_now=parent.is_dir(), parent_metadata=metadata(parent))
    pm = prior.get('path_metadata')
    r['path_metadata'] = metadata(path_text(pm['path'])) if pm else None
    planned = bool(prior.get('parent_created_by_prior_step'))
    if not r['parent_exists_now'] and not planned:
        problems.append({'path': r['path'], 'source': r['source'], 'error': 'parent missing without earlier creation'})
    if r['write_required']:
        if not r['parent_metadata']['ancestor_writable_searchable']:
            problems.append({'path': r['path'], 'error': 'ancestor not writable/searchable'})
        if r['path_metadata'] and r['path_metadata']['exists'] and not r['path_metadata']['writable']:
            problems.append({'path': r['path'], 'error': 'existing output not writable'})
        if r['parent_metadata']['available_bytes'] < 1048576 or r['parent_metadata']['available_inodes'] < 1:
            problems.append({'path': r['path'], 'error': 'insufficient space or inodes'})
    rows.append(r)

# Only read-only metadata is inspected. No scope is created; no cgroup control file is written.
manager = json.loads((ops/'preparation_systemd_manager.json').read_text())
app = Path(manager['app_slice'])
transient = Path('/run/user')/str(os.getuid())/'systemd/transient'
assert manager['answers'] and app.is_dir() and os.access(app, os.R_OK|os.W_OK|os.X_OK)
assert transient.is_dir() and os.access(transient, os.W_OK|os.X_OK)
command_scope = 'm0e-op-'+re.sub('[^a-z0-9]','',ops.name.removeprefix('m0e_ops_').lower())+'-<n>.scope'
fuse_scope = 'm0e-fuse-'+ops.name.removeprefix('m0e_ops_').lower()+'-<stop|status>.scope'
for p, operation, source_ref, planned, before, representative in [
    (Path('/sys/fs/cgroup'), 'read cgroup mount root', 'session.py:36', False, 'existing kernel cgroup mount', Path('/sys/fs/cgroup')),
    (app.parent, 'read user manager cgroup root', 'session.py:34-36', False, 'manager is running; root exists', app.parent),
    (app, 'read delegated scope parent', 'session.py:36,62', False, 'app.slice exists and is writable/searchable', app),
    (app/command_scope, 'systemd creates scope before executing command', 'session.py:61-67', False, 'app.slice exists; manager creates scope before command and containment header', app),
    (app/command_scope/'cgroup.events', 'read scope populated state', 'session.py:39-40', True, 'manager/kernel create scope and controls before execution; gone is explicitly handled', app/'cgroup.events'),
    (app/command_scope/'cgroup.procs', 'read scope process list', 'session.py:43-44', True, 'manager/kernel create scope and controls; disappearance/read errors are explicitly handled', app/'cgroup.procs'),
    (app/command_scope/'cgroup.kill', 'write own populated scope kill control', 'session.py:53-55', True, 'manager/kernel create scope and controls before command; only used for own populated scope; OSError is handled', app/'cgroup.kill'),
    (transient/command_scope, 'manager transient scope unit lifecycle', 'session.py:65-67', False, 'user manager transient root exists', transient),
    (app/fuse_scope, 'manager creates fuse call scope', 'session.py:313-321', False, 'app.slice exists; user manager creates scope before fuse command', app),
    (transient/fuse_scope, 'manager transient fuse scope unit lifecycle', 'session.py:313-321', False, 'user manager transient root exists', transient),
]:
    parent=p.parent
    rows.append({'path':str(p),'operation':operation,'source':source_ref,'parent':str(parent),
                 'before_use':before,'write_required':'write' in operation or 'creates' in operation or 'lifecycle' in operation,
                 'parent_exists_now':parent.is_dir(),'parent_created_by_prior_step':planned,
                 'path_metadata':metadata(p),'parent_metadata':metadata(parent),
                 'representative_stat_metadata':metadata(representative),'kernel_or_manager_managed':True,
                 'space_floor_exemption':'cgroup virtual controls have no artifact storage requirement' if str(p).startswith('/sys/') else None})
    if not parent.is_dir() and not planned:
        problems.append({'path':str(p),'error':'manager path parent missing'})
assert os.access(app/'cgroup.events',os.R_OK) and os.access(app/'cgroup.procs',os.R_OK)
assert os.access(app/'cgroup.kill',os.W_OK)

tree = ast.parse(source)
marks, labels, fs_calls = [], [], []
methods = {'open', 'read_text', 'read_bytes', 'write_text', 'write_bytes', 'mkdir', 'rglob',
           'stat', 'exists', 'is_file', 'rename', 'copy2', 'move', 'iterdir'}
for n in ast.walk(tree):
    if not isinstance(n, ast.Call):
        continue
    if isinstance(n.func, ast.Name) and n.args:
        if n.func.id == 'mark':
            assert isinstance(n.args[0], ast.Constant) and '/' not in n.args[0].value
            marks.append({'path': 'ops/' + n.args[0].value, 'line': n.lineno})
        if n.func.id in ('cmd', 'must', 'cloud', 'retry', 'pull_operator'):
            labels.append({'callee': n.func.id, 'label_expression': ast.unparse(n.args[0]), 'line': n.lineno})
    if ((isinstance(n.func, ast.Attribute) and n.func.attr in methods)
            or (isinstance(n.func, ast.Name) and n.func.id in ('open', 'Path'))):
        fs_calls.append({'line': n.lineno, 'expression': ast.unparse(n)})
expected_marks = [{**r, 'line': line_map[r['line']]} for r in old['mark_paths']]
expected_labels = [{**r, 'line': line_map[r['line']]} for r in old['command_label_call_sites']]
assert sorted(marks, key=str) == sorted(expected_marks, key=str)
assert sorted(labels, key=str) == sorted(expected_labels, key=str)

inputs, manifest_inputs = [], []
for name in (ops / 'sync_files.txt').read_text().splitlines():
    p = root / name
    inputs.append({'path': name, 'metadata': metadata(p), 'parent_metadata': metadata(p.parent)})
    if not p.is_file() or not p.parent.is_dir() or not os.access(p, os.R_OK):
        problems.append({'path': name, 'error': 'missing/unreadable input or parent'})
for manifest, base in [(packet / 'PINS_m0e.md5', root), (packet / 'MD5SUMS_m0e', packet),
                       (root / 'serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5', root)]:
    for line in manifest.read_text().splitlines():
        if not line:
            continue
        match = re.fullmatch(r'[0-9a-fA-F]{32} [ *](.+)', line)
        assert match
        p = base / match.group(1)
        manifest_inputs.append({'path': str(p.relative_to(root)), 'manifest': str(manifest.relative_to(root)),
                                'metadata': metadata(p), 'parent_metadata': metadata(p.parent)})
        if not p.is_file() or not p.parent.is_dir() or not os.access(p, os.R_OK):
            problems.append({'path': str(p), 'error': 'missing/unreadable manifest input'})

assert dest.is_dir() and not list(dest.iterdir()) and os.access(dest, os.W_OK | os.X_OK)
for p in (ops, dest):
    if shutil.disk_usage(p).free < 5 * 1024**3:
        problems.append({'path': str(p), 'error': 'below chosen 5 GiB artifact margin'})
assert not re.search(r'^\s*(?:export\s+)?(?:HERE|CONF|LOG)\s*=', (root / 'h200/vmctl.conf').read_text(), re.M)
audit = {'checked_utc': now, 'scope': 'Source-declared local filesystem paths; tool-internal OS/library paths excluded. '
         'V1 path definitions reused after an exact seven-hunk comparison, with current v3 line references and fresh metadata. '
         'New cgroup/control paths audited read-only. No session import/execution, scope creation or process-control calls.',
         'rows': rows, 'mark_paths': marks, 'command_label_call_sites': labels,
         'filesystem_call_sites': fs_calls, 'unresolved_parent_or_access': problems,
         'local_results': metadata(dest), 'local_results_empty': True,
         'artifact_free_space_floor_bytes': 5 * 1024**3,
         'artifact_floor_basis': 'operator-chosen preparation margin; no aggregate output bound claimed',
         'process_supervision': {'source':'session.py:32-104','persistent_token_or_pid_file':False,
                                 'manager_answers':True,'manager_state':manager['state'],
                                 'scope_root':str(app),'live_scope_creation_unverified':True},
         'fuse': {'source':'session.py:313-321','parent_paths_unchanged':False,
                  'stop_bound_s':180,'status_bound_s':60,'RuntimeMaxSec':'BOUND - 5',
                  'TimeoutStopSec':2,'fallback':'timeout --kill-after=2 (BOUND - 3)'}}

(ops / 'local_path_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
(ops / 'input_parent_index.json').write_text(json.dumps({'sync_inputs': inputs, 'hash_manifest_inputs': manifest_inputs}, indent=2) + '\n')
(ops / 'session_line_map_v1_v3.json').write_text(json.dumps({'changes': changes, 'line_map': line_map}, indent=2) + '\n')
(ops / 'session_v1_v3.diff').write_text(''.join(difflib.unified_diff(old_source.splitlines(True), source.splitlines(True), fromfile='companion_v1/session.py', tofile='companion_v3/session.py')))
md = ['# Companion v3 local-path audit', '', f'Checked {now}; no session import/execution.', '', audit['scope'], '',
      '| Path/family | Operation | V3 file:line | Parent before use |', '|---|---|---|---|']
for r in rows:
    md.append('| ' + ' | '.join(str(r[k]).replace('|', '\\|') for k in ('path', 'operation', 'source'))
              + ' | ' + r['before_use'].replace('|', '\\|') + ' |')
md += ['',f'Unresolved parent/access issues: {len(problems)}.','',
       'Results root exists before session.py:146 (mkdir without parents=True). Rsync at 151 creates nested '
       'directories before hashes at 158/169; archive parents use mkdir(parents=True) at 166 before move at 167. '
       'All 24 mark and 51 command-label call sites are indexed.','',
       'The fuse writes emergency_stop.sh at session.py:313-321 and emergency_stop.log under existing ops. '
       'It reads hold_original copied at 272 and restores h200/HOLD_START under its existing parent. '
       'Its timer/service files are manager-created in the existing transient root. Each stop/status call uses its own '
       'scope under app.slice, with the direct timeout fallback when the manager does not answer.','',
       'The new runner uses cgroup.events, cgroup.procs and cgroup.kill in its own manager-created scope '
       '(session.py:39,43,54). Existing delegated app.slice controls were stat/access checked only; '
       'actual future scope creation and permissions are unverified until START. No scope was created and no '
       'cgroup control file was written during preparation. cgroup virtual files need no ordinary artifact-space floor.']

(ops / 'LOCAL_PATH_AUDIT.md').write_text('\n'.join(md) + '\n')
print('LOCAL_PATH_AUDIT_ROWS', len(rows), 'SYNC_INPUTS', len(inputs), 'MANIFEST_INPUTS', len(manifest_inputs),
      'UNRESOLVED', len(problems), 'RESULTS_EMPTY', not list(dest.iterdir()), flush=True)
if problems:
    print(json.dumps(problems, indent=2))
    raise SystemExit(2)
print('ALL_V3_LOCAL_PATH_PARENTS_VERIFIED', flush=True)
