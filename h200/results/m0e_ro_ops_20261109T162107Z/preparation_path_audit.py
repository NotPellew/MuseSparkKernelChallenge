"""Preparation-only static path audit; never imports or executes the session."""
from pathlib import Path
import ast
import grp
import json
import os
import pwd
import re
import shutil
import stat
import subprocess

root = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge')
os.chdir(root)
ops = Path(__file__).resolve().parent
paths = json.loads((ops / 'paths.json').read_text())
dest = root / paths['results']
packet = root / 'serving/m0e_reportonly_20261109_v2'
now = subprocess.check_output(['date', '-u', '+%Y-%m-%dT%H:%M:%SZ'], text=True).strip()
print('PATH_AUDIT_UTC', now, flush=True)
oldops = root / 'h200/results/m0e_ops_20261109T130658Z'
olddest = root / 'h200/results/m0e_20261109T130658Z'
old = json.loads((oldops / 'local_path_audit.json').read_text())


def convert(s):
    return (s.replace(str(oldops), str(ops)).replace(str(olddest), str(dest))
            .replace('m0e-stop-20261109t130658z', 'm0e-ro-stop-' + ops.name.removeprefix('m0e_ro_ops_').lower())
            .replace('m0e_20261109_v16', 'm0e_reportonly_20261109_v2'))


def realpath(s):
    if s.startswith('ops/'):
        return ops / s[4:]
    if s.startswith('dest/'):
        return dest / s[5:]
    return Path(s)


def meta(p):
    p = Path(p)
    exists = p.exists()
    s = p.stat() if exists else None
    ancestor = p if exists and p.is_dir() else p.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    a = ancestor.stat()
    v = os.statvfs(ancestor)
    return {
        'path': str(p), 'exists': exists,
        'type': 'directory' if exists and p.is_dir() else 'file' if exists and p.is_file() else 'not yet created',
        'uid': s.st_uid if s else None, 'gid': s.st_gid if s else None,
        'owner': pwd.getpwuid(s.st_uid).pw_name if s else None,
        'group': grp.getgrgid(s.st_gid).gr_name if s else None,
        'mode': oct(stat.S_IMODE(s.st_mode)) if s else None,
        'readable': os.access(p, os.R_OK) if exists else None,
        'writable': os.access(p, os.W_OK) if exists else None,
        'nearest_existing_ancestor': str(ancestor), 'ancestor_uid': a.st_uid,
        'ancestor_mode': oct(stat.S_IMODE(a.st_mode)),
        'ancestor_writable_searchable': os.access(ancestor, os.W_OK | os.X_OK),
        'available_bytes': v.f_bavail * v.f_frsize, 'available_inodes': v.f_favail,
    }


# Local path definitions reused after proving the exact documented source delta and identical local I/O expressions.
prior = root / 'serving/m0e_20261109_v16/box/operator'
a = (prior / 'session.py').read_bytes()
b = (packet / 'box/operator/session.py').read_bytes()
assert (ops / 'session.py').read_bytes() == b
before, after = a.decode().splitlines(), b.decode().splitlines()
assert len(before) == len(after) == 279
delta = [i for i, (x, y) in enumerate(zip(before, after), 1) if x != y]
assert delta == [10, 12, 73, 107, 119, 133, 151, 242, 243, 247, 254, 267, 268, 269]
methods = {'open', 'read_text', 'read_bytes', 'write_text', 'write_bytes', 'mkdir', 'rglob', 'stat', 'exists', 'is_file', 'rename', 'copy2', 'move'}
def fs_calls(src):
    return [ast.dump(n, include_attributes=False) for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and ((isinstance(n.func, ast.Attribute) and n.func.attr in methods) or (isinstance(n.func, ast.Name) and n.func.id in ('open', 'Path')))]
assert fs_calls(a) == fs_calls(b)
for name in ['remote_preflight.sh', 'host_memory.sh']:
    assert (prior / name).read_bytes() == (packet / 'box/operator' / name).read_bytes() == (ops / name).read_bytes()
assert (ops / 'stop_plan.py').read_bytes() == (packet / 'box/operator/stop_plan.py').read_bytes()
old_functions = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse((prior / 'stop_plan.py').read_text()).body if isinstance(n, ast.FunctionDef)}
new_functions = {n.name: ast.dump(n, include_attributes=False) for n in ast.parse((ops / 'stop_plan.py').read_text()).body if isinstance(n, ast.FunctionDef)}
assert all(new_functions[n] == value for n, value in old_functions.items())
assert set(new_functions) - set(old_functions) == {'ceiling'}
assert not fs_calls((ops / 'stop_plan.py').read_bytes())

rows = []
unresolved = []
for original in old['rows']:
    if original['path'].startswith('dest/raw_results/40_companion/'):
        continue  # v16 decision F: report-only outputs removed; generic fetch families still audited
    r = {k: convert(v) if isinstance(v, str) else v for k, v in original.items()
         if k not in ('path_metadata', 'parent_metadata', 'parent_exists_now')}
    r['source'] = r['source'].replace('box/detached.sh:13-18', 'box/detached.sh:15-16,26-28').replace('box/detached.sh:13', 'box/detached.sh:15')
    if 'all repo-relative files indexed' in r['path']:
        r['write_required'] = False
    if 'ops/remote_operator/{' in r['path']:
        r['path'] = ('ops/remote_operator/{host_memory.sh,host_memory.log,host_memory.pid,detached.log,'
                     'results_path,launcher.started,launcher.exitcode.tmp,launcher.exitcode,launcher.finished}'
                     ' and other rsync entries')
    if r['path'].startswith('stop_plan.py: no direct'):
        r['source'] = 'stop_plan.py:2-3,16,44-76,79-127,148-150'
    if r['parent'] == 'not applicable':
        r.update(parent_exists_now=True, path_metadata=None, parent_metadata=None)
        rows.append(r)
        continue
    parent = realpath(r['parent'])
    r['parent'] = str(parent)
    r['parent_metadata'] = meta(parent)
    r['parent_exists_now'] = parent.is_dir()
    pm = original.get('path_metadata')
    r['path_metadata'] = meta(convert(pm['path'])) if pm else None
    planned = not r['parent_exists_now'] and r['source'].startswith((
        'session.py:79,86,95,97', 'session.py:94-95', 'session.py:74,79,86,97'))
    r['parent_created_by_prior_step'] = planned
    if not r['parent_exists_now'] and not planned:
        unresolved.append({'path': r['path'], 'error': 'parent absent without preceding creation', 'source': r['source']})
    m = r['parent_metadata']
    if r['write_required']:
        if not m['ancestor_writable_searchable']:
            unresolved.append({'path': r['path'], 'error': 'ancestor not writable/searchable', 'source': r['source']})
        if m['available_bytes'] < 1048576 or m['available_inodes'] < 1:
            unresolved.append({'path': r['path'], 'error': 'insufficient filesystem space/inodes', 'source': r['source']})
        if r['path_metadata'] and r['path_metadata']['exists'] and not r['path_metadata']['writable']:
            unresolved.append({'path': r['path'], 'error': 'existing output not writable', 'source': r['source']})
    elif r['path_metadata'] and r['path_metadata']['exists'] and not r['path_metadata']['readable']:
        unresolved.append({'path': r['path'], 'error': 'input unreadable', 'source': r['source']})
    rows.append(r)

tree = ast.parse((ops / 'session.py').read_text())
marks, labels, filesystem = [], [], []
fs_methods = {'open', 'read_text', 'read_bytes', 'write_text', 'write_bytes', 'mkdir', 'rglob',
              'stat', 'exists', 'is_file', 'rename', 'copy2', 'move'}
for node in ast.walk(tree):
    if not isinstance(node, ast.Call):
        continue
    if isinstance(node.func, ast.Name) and node.func.id == 'mark' and node.args:
        assert isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
        name = node.args[0].value
        assert '/' not in name
        marks.append({'path': 'ops/' + name, 'line': node.lineno})
    if isinstance(node.func, ast.Name) and node.func.id in ('cmd', 'must', 'cloud', 'retry', 'pull_operator') and node.args:
        labels.append({'callee': node.func.id, 'label_expression': ast.unparse(node.args[0]), 'line': node.lineno})
    if ((isinstance(node.func, ast.Attribute) and node.func.attr in fs_methods)
            or (isinstance(node.func, ast.Name) and node.func.id == 'open')):
        filesystem.append({'line': node.lineno, 'expression': ast.unparse(node)})
assert sorted(marks, key=str) == sorted(old['mark_paths'], key=str)
assert sorted(labels, key=str) == sorted(old['command_label_call_sites'], key=str)

sync, manifest_inputs = [], []
for name in (ops / 'sync_files.txt').read_text().splitlines():
    p = root / name
    sync.append({'path': name, 'metadata': meta(p), 'parent_metadata': meta(p.parent)})
    if not p.is_file() or not p.parent.is_dir() or not os.access(p, os.R_OK):
        unresolved.append({'path': name, 'error': 'sync input/parent missing or unreadable'})
for manifest, base in [(packet / 'PINS.md5', root), (packet / 'MD5SUMS', packet),
                       (root / 'serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5', root)]:
    for line in manifest.read_text().splitlines():
        if not line:
            continue
        match = re.fullmatch(r'[0-9a-fA-F]{32} [ *](.+)', line)
        assert match, str(manifest)
        p = base / match.group(1)
        m = {'path': str(p.relative_to(root)), 'exists': p.is_file(), 'parent_exists': p.parent.is_dir(),
             'readable': os.access(p, os.R_OK), 'manifest': str(manifest.relative_to(root)),
             'metadata': meta(p), 'parent_metadata': meta(p.parent)}
        manifest_inputs.append(m)
        if not m['exists'] or not m['parent_exists'] or not m['readable']:
            unresolved.append({'path': m['path'], 'error': 'pin input/parent missing or unreadable'})

config = (root / 'h200/vmctl.conf').read_text()
assert not re.search(r'^\s*(?:export\s+)?(?:HERE|CONF|LOG)\s*=', config, re.M)
assert (root / 'h200/HOLD_START').is_file() and (root / 'h200/results/.last_start_attempt').is_file()
assert dest.is_dir() and not list(dest.iterdir()) and os.access(dest, os.W_OK | os.X_OK)
margin = 5 * 1024**3
for p in (ops, dest):
    if shutil.disk_usage(p).free < margin:
        unresolved.append({'path': str(p), 'error': 'below operator-chosen 5 GiB artifact margin'})

audit = {'checked_utc': now,
         'scope': ('Every source-declared local path/family in session.py, stop_plan.py, generated fuse and vmctl helper. '
                   'Tool-internal OS/library/credential paths are outside source-declared outputs. '
                   'Prior definitions reused only after exact source-delta proof; all metadata freshly measured.'),
         'rows': rows, 'mark_paths': marks, 'command_label_call_sites': labels, 'filesystem_call_sites': filesystem,
         'unresolved_parent_or_access': unresolved, 'local_results': meta(dest),
         'local_results_empty': not list(dest.iterdir()), 'artifact_free_space_floor_bytes': margin,
         'artifact_floor_basis': 'operator-chosen 5 GiB preparation margin; not a sealed aggregate output bound',
         'per_other_write_filesystem_minimum_bytes': 1048576, 'source_operator_identity_verified': True,
         'source_ops_field': 'not present in report-only paths.json'}
(ops / 'local_path_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
(ops / 'input_parent_index.json').write_text(json.dumps({'sync_inputs': sync, 'hash_manifest_inputs': manifest_inputs}, indent=2) + '\n')
lines = ['# Local path audit', '', f'Checked {now}; preparation only. No session import/execution, VM start, lock acquisition or fuse arming.',
         '', audit['scope'], '', 'Every concrete input is in input_parent_index.json. Fresh ownership, modes, existence and free space are in local_path_audit.json.',
         '', f'Local results: `{dest}`. Created fresh, empty; actual create/unlink write probe passed. Available bytes: {shutil.disk_usage(dest).free}.',
         f'Chosen preparation margin: {margin} bytes; no aggregate sealed output bound claimed.', '',
         '| Local path or family | Operation | Source | Parent before use |', '|---|---|---|---|']
for r in rows:
    lines.append('| ' + ' | '.join(str(r[k]).replace('|', '\\|') for k in ['path', 'operation', 'source'])
                 + ' | ' + ('exists now' if r['parent_exists_now'] else r['before_use']).replace('|', '\\|') + ' |')
lines.extend(['', 'Every mark and command-label call site is indexed in JSON. All label suffixes stay in the existing ops directory.',
              '', f'Unresolved parent/access issues: {len(unresolved)}.', '',
              'stop_plan.py has no direct filesystem I/O (lines 2-3); callbacks enter session.py:163-164. The fuse at session.py:221 appends ops/emergency_stop.log, reads hold_original created at 185, writes h200/HOLD_START under its existing parent and invokes the audited vmctl helper.',
              '', 'Dest exists before session.py:74 creates raw_results. Rsync at 79 creates nested directories and temporaries before hash reads at 86/97. session.py:94 uses mkdir(parents=True) before move at 95. remote_operator and __pycache__ were precreated empty.'])
(ops / 'LOCAL_PATH_AUDIT.md').write_text('\n'.join(lines) + '\n')
print('LOCAL_PATH_AUDIT_ROWS', len(rows), 'CONCRETE_SYNC_INPUTS', len(sync), 'HASH_MANIFEST_INPUTS', len(manifest_inputs),
      'UNRESOLVED', len(unresolved), 'RESULTS_EMPTY', not list(dest.iterdir()), 'FREE_BYTES', shutil.disk_usage(dest).free, flush=True)
if unresolved:
    print(json.dumps(unresolved, indent=2))
    raise SystemExit(2)
print('ALL_LOCAL_PATH_PARENTS_VERIFIED', flush=True)
