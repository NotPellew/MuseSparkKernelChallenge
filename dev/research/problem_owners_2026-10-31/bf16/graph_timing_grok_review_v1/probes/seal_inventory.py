# SPDX-License-Identifier: Apache-2.0
"""Rehash the sealed target and seal this review inventory. Stdlib only."""
import datetime
import hashlib
import json
from pathlib import Path

REVIEW = Path(__file__).resolve().parents[1]
BF16 = REVIEW.parent
TARGET = BF16 / 'graph_timing_v1'
REPO = BF16.parents[3]
KB = REPO / 'dev/kb/bf16_graph_timing_grok_review_v1_20261101.md'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def target_pin():
    files = sorted(p for p in TARGET.rglob('*') if p.is_file())
    rows = []
    for path in files:
        rel = str(path.resolve().relative_to(REPO))
        rows.append({'path': rel, 'sha256': sha256(path), 'bytes': path.stat().st_size})
    blob = ''.join(f"{row['sha256']}  {row['path']}\n" for row in rows)
    packets = {}
    for packet in ('I1', 'I2'):
        man = TARGET / packet / 'MANIFEST.sha256'
        mismatches = []
        lines = man.read_text().splitlines()
        for line in lines:
            digest, name = line.split('  ', 1)
            full = REPO / name
            if sha256(full) != digest or not full.resolve().is_relative_to(REPO):
                mismatches.append(name)
        packets[packet] = {
            'manifest_md5': md5(man),
            'manifest_sha256': sha256(man),
            'payloads': len(lines),
            'mismatches': mismatches,
        }
    return {
        'target': 'dev/research/problem_owners_2026-10-31/bf16/graph_timing_v1',
        'files': rows,
        'file_count': len(rows),
        'tree_sha256': hashlib.sha256(blob.encode()).hexdigest(),
        'packets': packets,
        'once_exists': {packet: (TARGET / packet / 'ONCE.json').exists() for packet in ('I1', 'I2')},
    }


def main():
    before = json.loads((REVIEW / 'pin_before.json').read_text())
    after = target_pin()
    keys = ('target', 'files', 'file_count', 'tree_sha256', 'packets', 'once_exists')
    if any(before[key] != after[key] for key in keys):
        raise SystemExit('target pin changed')
    if after['packets']['I1']['mismatches'] or after['packets']['I2']['mismatches']:
        raise SystemExit('manifest mismatch')
    if after['once_exists'] != {'I1': False, 'I2': False}:
        raise SystemExit('ONCE appeared')
    stamped = dict(after, recorded_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                   recorded_purpose='target tree and both manifests after review text, compared to pin_before')
    (REVIEW / 'pin_after.json').write_text(json.dumps(stamped, indent=2) + '\n')
    payloads = []
    for path in sorted(REVIEW.rglob('*')):
        if not path.is_file():
            continue
        rel = path.relative_to(REVIEW).as_posix()
        if rel in ('ARTIFACTS.sha256', 'SEAL.json') or rel.startswith('.cache/'):
            continue
        payloads.append((sha256(path), rel))
    payloads.append((sha256(KB), 'dev/kb/bf16_graph_timing_grok_review_v1_20261101.md'))
    lines = ''.join(f'{digest}  {rel}\n' for digest, rel in payloads)
    (REVIEW / 'ARTIFACTS.sha256').write_text(lines)
    seal = {
        'schema': 'bf16.graph_timing.grok_review.v1',
        'recorded_utc': stamped['recorded_utc'],
        'author_self_review': False,
        'ready': False,
        'hardware_qualified': False,
        'native_or_numerical_result': False,
        'torch_numpy_native_compiler_gpu': 0,
        'I1': {
            'manifest_md5': after['packets']['I1']['manifest_md5'],
            'manifest_sha256': after['packets']['I1']['manifest_sha256'],
            'payloads': 38,
            'verdict': 'SCOPED_PASS_FOR_BOUNDED_TIMING_TEST',
        },
        'I2': {
            'manifest_md5': after['packets']['I2']['manifest_md5'],
            'manifest_sha256': after['packets']['I2']['manifest_sha256'],
            'payloads': 36,
            'verdict': 'SCOPED_PASS_FOR_BOUNDED_TIMING_TEST',
        },
        'target_tree_sha256': after['tree_sha256'],
        'target_tree_unchanged': True,
        'target_file_count': after['file_count'],
        'once_exists': after['once_exists'],
        'artifact_manifest_sha256': sha256(REVIEW / 'ARTIFACTS.sha256'),
        'payload_count': len(payloads),
        'payloads': [rel for _, rel in payloads],
        'kb_note': 'dev/kb/bf16_graph_timing_grok_review_v1_20261101.md',
    }
    (REVIEW / 'SEAL.json').write_text(json.dumps(seal, indent=2) + '\n')
    print(json.dumps({k: seal[k] for k in (
        'recorded_utc', 'artifact_manifest_sha256', 'payload_count', 'target_tree_sha256',
        'target_tree_unchanged', 'I1', 'I2')}, indent=2))


if __name__ == '__main__':
    main()
