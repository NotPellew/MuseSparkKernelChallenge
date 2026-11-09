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
packet = root / 'serving/m0e_companion_20261109_v2'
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
normalized = old_source.replace('m0e_companion_20261109', 'm0e_companion_20261109_v2')
before, after = normalized.splitlines(), source.splitlines()
matcher = difflib.SequenceMatcher(a=before, b=after, autojunk=False)
line_map, changes = {}, []
for tag, i, j, k, l in matcher.get_opcodes():
    if tag == 'equal':
        line_map.update({i + off + 1: k + off + 1 for off in range(j - i)})
    else:
        changes.append({'kind': tag, 'v1_start': i + 1, 'v1_end': j, 'v2_start': k + 1, 'v2_end': l})
        for n in range(i + 1, j + 1):
            line_map[n] = k + 1
assert changes == [
    {'kind': 'insert', 'v1_start': 23, 'v1_end': 22, 'v2_start': 23, 'v2_end': 84},
    {'kind': 'replace', 'v1_start': 25, 'v1_end': 29, 'v2_start': 87, 'v2_end': 89},
    {'kind': 'insert', 'v1_start': 31, 'v1_end': 30, 'v2_start': 91, 'v2_end': 91},
    {'kind': 'replace', 'v1_start': 221, 'v1_end': 221, 'v2_start': 282, 'v2_end': 290},
]
line_map[221] = 286  # actual emergency.write_text call, after its explanatory comment
assert {n: line_map[n] for n in (30, 74, 94, 182, 185, 201, 221, 247)} == {
    30: 90, 74: 135, 94: 155, 182: 243, 185: 246, 201: 262, 221: 286, 247: 316}


def path_text(s):
    return (s.replace(str(prior_ops), str(ops)).replace(str(prior_dest), str(dest))
            .replace('m0e-stop-20261109t193336z', 'm0e-stop-' + ops.name.removeprefix('m0e_ops_').lower())
            .replace('serving/m0e_companion_20261109/', 'serving/m0e_companion_20261109_v2/'))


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

# The new supervision reads kernel-owned process metadata. Only stat metadata is inspected in preparation.
for name, operation, line, representative in [
        ('/proc', 'enumerate process directories', 30, '/proc'),
        ('/proc/<pid>', 'kernel process-directory family', 30, '/proc/self'),
        ('/proc/<pid>/stat', 'read process metadata; disappearance handled by OSError', 33, '/proc/self/stat'),
        ('/proc/<pid>/environ', 'runtime token comparison; no contents read/copied in preparation', 36, '/proc/self/environ')]:
    parent = Path(name).parent
    rows.append({'path': name, 'operation': operation, 'source': f'session.py:{line}',
                 'parent': str(parent), 'parent_exists_now': parent.is_dir(),
                 'before_use': 'kernel creates process entries before enumeration; exited/inaccessible entries caught at session.py:37',
                 'write_required': False, 'path_metadata': metadata('/proc') if name == '/proc' else None,
                 'parent_metadata': metadata(parent), 'representative_stat_metadata': metadata(representative),
                 'parent_created_by_prior_step': '<pid>' in str(parent),
                 'kernel_parent_creation': 'process creation before /proc enumeration; disappearance is handled by the source',
                 'kernel_managed_dynamic_path': True})
assert Path('/proc').is_dir() and os.access('/proc', os.R_OK | os.X_OK)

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
         'V1 path definitions reused after exact documented four-hunk comparison, with current v2 line references and fresh metadata. '
         'New /proc reads audited without reading environment contents. No session import/execution or process-control calls.',
         'rows': rows, 'mark_paths': marks, 'command_label_call_sites': labels,
         'filesystem_call_sites': fs_calls, 'unresolved_parent_or_access': problems,
         'local_results': metadata(dest), 'local_results_empty': True,
         'artifact_free_space_floor_bytes': 5 * 1024**3,
         'artifact_floor_basis': 'operator-chosen preparation margin; no aggregate output bound claimed',
         'process_supervision': {'source': 'session.py:28-92', 'persistent_token_or_pid_file': False,
                                 'new_filesystem_paths': ['/proc', '/proc/<pid>/stat', '/proc/<pid>/environ']},
         'fuse': {'source': 'session.py:281-290', 'parent_paths_unchanged': True,
                  'stop_term_kill_s': [170, 180], 'status_term_kill_s': [55, 60]}}
(ops / 'local_path_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
(ops / 'input_parent_index.json').write_text(json.dumps({'sync_inputs': inputs, 'hash_manifest_inputs': manifest_inputs}, indent=2) + '\n')
(ops / 'session_line_map_v1_v2.json').write_text(json.dumps({'changes': changes, 'line_map': line_map}, indent=2) + '\n')
(ops / 'session_v1_v2.diff').write_text(''.join(difflib.unified_diff(old_source.splitlines(True), source.splitlines(True), fromfile='companion_v1/session.py', tofile='companion_v2/session.py')))
md = ['# Companion v2 local-path audit', '', f'Checked {now}; no session import/execution.', '', audit['scope'], '',
      '| Path/family | Operation | V2 file:line | Parent before use |', '|---|---|---|---|']
for r in rows:
    md.append('| ' + ' | '.join(str(r[k]).replace('|', '\\|') for k in ('path', 'operation', 'source'))
              + ' | ' + r['before_use'].replace('|', '\\|') + ' |')
md += ['', f'Unresolved parent/access issues: {len(problems)}.', '',
       'Dest exists before session.py:135. Rsync at 140 creates nested directories before hashes at 147/158; '
       'archive parents use mkdir(parents=True) at 155 before move at 156. All 24 mark and 51 command-label call sites are indexed.', '',
       'Fuse writes emergency_stop.sh at 286-290 and emergency_stop.log under existing ops. It reads hold_original copied at 246, '
       'restores h200/HOLD_START under its existing parent, then runs the audited vmctl helper with TERM/KILL supervision. '
       'It introduces no new persistent file paths. Process tokens and pipes are in memory/kernel objects, not pid/token files.', '',
       'Dynamic /proc entries are kernel-created and may disappear or be unreadable; members() catches OSError at line 37. '
       'Only representative stat metadata was observed during preparation; no environ contents were read or copied.']
(ops / 'LOCAL_PATH_AUDIT.md').write_text('\n'.join(md) + '\n')
print('LOCAL_PATH_AUDIT_ROWS', len(rows), 'SYNC_INPUTS', len(inputs), 'MANIFEST_INPUTS', len(manifest_inputs),
      'UNRESOLVED', len(problems), 'RESULTS_EMPTY', not list(dest.iterdir()), flush=True)
if problems:
    print(json.dumps(problems, indent=2))
    raise SystemExit(2)
print('ALL_V2_LOCAL_PATH_PARENTS_VERIFIED', flush=True)
