"""Summarize independent exploration blocks; no adoption verdict."""
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEY = [
    'production_base', 'production_nocomp',
    '0_d2_c2', '0_d4_c2', '0_d2_grid8',
    '0_d1_c2_nosink', '0_d2_c2_nosink', '0_d4_c2_nosink',
    '0_d1_grid8_nosink', '0_d2_grid4_nosink', '0_d2_grid8_nosink',
    '0_d4_grid4_nosink', '0_d4_grid8_nosink',
    '1_d1_c2', '1_d2_c2', '1_d4_c2', '1_d5_c2', '1_d6_c2', '1_d8_c1',
    '1_d2_c4', '1_d2_grid4', '1_d2_grid8', '1_d4_grid4', '1_d4_grid8',
    '2_d4_c2', 'tma_single_d4', 'sorted_1_d4', 'linear_1_d4',
    'linear_3_d4', 'linear_4_d4',
    '1_d4_nosink', '1_d6_nosink', '2_d4_nosink',
]
blocks = [json.loads((HERE / 'results' / f'block{i}.json').read_text()) for i in range(3)]
summary = {}
markdown = ['# Load-path three-block summary', '',
            'Medians of per-block medians; ranges are independent-process results, not confidence intervals.', '']
for shape in blocks[0]['shapes']:
    arms = blocks[0]['shapes'][shape]['arms']
    summary[shape] = {}
    for name in arms:
        rows = [b['shapes'][shape]['arms'][name] for b in blocks]
        tbps = [r['tbps'] for r in rows]
        us = [r['median_us'] for r in rows]
        summary[shape][name] = {
            'tbps_median': st.median(tbps),
            'tbps_range': [min(tbps), max(tbps)],
            'us_median': st.median(us),
            'us_range': [min(us), max(us)],
            'us_by_block': us,
            'metadata': {k: v for k, v in rows[0].items() if k not in ('times_us', 'tbps', 'median_us')},
        }
    print('\n', shape)
    real = [(n, r) for n, r in summary[shape].items()
            if r['metadata'].get('layout') == 'real' and isinstance(r['metadata'].get('mode'), int)]
    for n, r in sorted(real, key=lambda x: -x[1]['tbps_median'])[:12]:
        print(n, round(r['tbps_median'], 3), r['tbps_range'])
    for left, right in [('1_d5_c2', '1_d4_c2'), ('1_d6_c2', '1_d4_c2'),
                        ('1_d2_c4', '1_d4_c2'), ('1_d8_c1', '1_d4_c2'),
                        ('sorted_1_d4', '1_d4_c2'), ('linear_1_d4', '1_d4_c2')]:
        ratios = [b['shapes'][shape]['arms'][left]['median_us'] /
                  b['shapes'][shape]['arms'][right]['median_us'] for b in blocks]
        print(left, '/', right, 'time ratios', ratios)
    markdown += [f'## {shape}', '',
                 '| arm | us median [range] | TB/s median [range] | resident CTAs/SM | allocated window KiB/SM |',
                 '|---|---:|---:|---:|---:|']
    for name in KEY:
        if name not in summary[shape]:
            continue
        r = summary[shape][name]
        md = r['metadata']
        active = md.get('resident_blocks_limit', '—')
        window = md.get('window_bytes_per_sm')
        window = '—' if window is None else f'{window / 1024:.0f}'
        markdown.append(f"| `{name}` | {r['us_median']:.2f} [{r['us_range'][0]:.2f}, {r['us_range'][1]:.2f}] | "
                        f"{r['tbps_median']:.3f} [{r['tbps_range'][0]:.3f}, {r['tbps_range'][1]:.3f}] | {active} | {window} |")
    markdown.append('')
(HERE / 'results' / 'summary.json').write_text(json.dumps(summary, indent=1))
(HERE / 'results' / 'summary.md').write_text('\n'.join(markdown))
