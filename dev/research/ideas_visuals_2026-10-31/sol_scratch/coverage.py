"""CPU-only exhaustive role/T coverage for both visualized candidates."""
import collections
import json
from pathlib import Path

root = Path(__file__).resolve().parents[4]
m = json.loads((root / 'dev/research/visuals/data/model.json').read_text())
groups = collections.defaultdict(lambda: collections.defaultdict(list))
count = 0
for s in m['shapes']:
    for file, f in s['files'].items():
        for k in f['kernels']:
            role = k['short'] if k['role'] == 'glue' else k['role']
            groups[s['T'], role][file].append((k['exA'], s['idx'], k['pos']))
            count += 1

def verdict(t, role):
    if role == 'qkv':
        return ('Stream ramp + codec + drain; SM-fill falsified. CUT bytes (#7/§v18); REORDER/GLUE no.' if t <= 32
                else 'Thin-M matmul/packing/startup; exact split unknown. KEEP; CUT only paired new plan; no generic fusion.')
    if role == 'attention':
        if t == 8:
            return 'q8 tile chain/merge plus full-context traffic. KEEP keys; CUT instructions; REORDER needs new tile, GLUE no.'
        if t <= 32:
            return 'Sliding latency; full KV gather plus arithmetic/merge. CUT q1 QK (#3); REORDER tile only, GLUE no.'
        return 'Sliding tile latency, full paged stream + tail. KEEP keys; CUT true compute; REORDER tail only, GLUE no.'
    if role == 'o':
        return ('Weight stream; O1 extra epilogue at small T. KEEP O1; CUT only proven epilogue cost; REORDER already PDL, GLUE already partial.' if t <= 8
                else 'Thin-K stream/startup, large T also matmul. KEEP; REORDER weights only when safe; GLUE F1 lost.')
    if role in ('pooler', 'pooler+router'):
        return ('Long weight stream + routing/finalizer tail. KEEP; CUT metadata (#5); REORDER top-k already A2; GLUE already fused.' if t <= 16
                else 'Weight stream/large-T matmul. KEEP; CUT exact instructions/plans only; REORDER side stream lost; GLUE T32 fused plan lost.')
    if role == 'router':
        return 'Separate hi+lo GEMM plus startup. KEEP precision; REORDER with pooler needs resource proof; GLUE T32 desk low upside.'
    if role == 'experts':
        return ('Consumer LDS/decode/MMA/epilogue chain. CUT #4; REORDER chunk only; A/B already GLUED.' if t <= 16
                else 'WGS dequant, unit boundaries, stream, final. CUT KPERM (#1); REORDER whole-unit tickets lost; A/B already GLUED.')
    if role == 'unpooler':
        if t <= 8:
            return 'Sliced stream + fixed startup/drain. KEEP; REORDER already overlaps MoE; GLUE statistics only (#2).'
        return 'Long weight stream; large T matmul too. KEEP; CUT local output moments (#2); REORDER already hidden where PDL, no full-row GLUE.'
    if role == '_boundary1':
        if t <= 8:
            return 'Old full-row two-norm chain. Already CUT/GLUED by O1 in stack10; do not count again.'
        return 'Dependent reductions/gate math; large-T waves. CUT row math (#6); REORDER constants; GLUE F1/prologue lost.'
    if role in ('_route', '_route_split'):
        return 'Sigmoid/top-8 plus pre-expert norm/stores. KEEP IDs; CUT plan rebuild downstream (#5); REORDER independent norm; no MoE-prologue GLUE.'
    if role == '_boundary2':
        return 'Two norms, gate math, carry/output store. CUT prepared statistics (#2/#6); REORDER carry early; GLUE local stats, not last-CTA finish.'
    raise ValueError(role)

order = {k:i for i,k in enumerate(['qkv','attention','o','_boundary1','pooler+router','pooler','router',
                                 '_route','_route_split','experts','unpooler','_boundary2'])}
lines = ['| Role / T | M: stack10 µs | M: v2bw4 µs | C: explanation and cut/reorder/glue verdict |',
         '|---|---:|---:|---|']
for (t, role), files in sorted(groups.items(), key=lambda x: (x[0][0], order[x[0][1]])):
    def fmt(name):
        vals = [v[0] for v in files.get(name, [])]
        return '—' if not vals else f'{min(vals):.3f}–{max(vals):.3f}'
    lines.append(f'| {role} / {t} | {fmt("stack10")} | {fmt("v2bw4")} | {verdict(t, role)} |')
p = root / 'dev/research/ideas_visuals_2026-10-31/sol.md'
text = p.read_text()
if '<!-- KERNEL_LEDGER -->' in text:
    text = text.replace('<!-- KERNEL_LEDGER -->', '\n'.join(lines))
else:
    start = text.index('| Role / T |')
    end = text.index('\n\nWhy the tiny floor', start)
    text = text[:start] + '\n'.join(lines) + text[end:]
p.write_text(text)
out = {'covered_kernel_rows': count, 'role_T_rows': len(groups),
       'groups': {str(k):dict(v) for k,v in groups.items()}}
Path(__file__).with_name('coverage.json').write_text(json.dumps(out, indent=2) + '\n')
assert count == 204, count
print({'kernel_rows':count, 'role_T_rows':len(groups)})
