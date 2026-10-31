"""CPU-only score accounting and producer sum-of-squares identity probe."""
import hashlib
import json
import math
from pathlib import Path
import random
import struct

ROOT = Path(__file__).resolve().parents[4]
MODEL = ROOT / 'dev/research/visuals/data/model.json'
m = json.loads(MODEL.read_text())
pairs = [('d1s', 'd1f'), ('v1s', 'v1f'), ('d16s', 'd16f'),
         ('d32s', 'd32f'), ('v16s', 'v16f'), ('v32s', 'v32f')]
shapes = {s['tag']: s for s in m['shapes']}
loads = []
for a, b in pairs:
    L = sum(w * shapes[tag]['files']['stack10']['judge']['median_us']
            for tag, w in [(a, 46), (b, 16)])
    loads.append({'T': shapes[a]['T'], 'weighted_us': L,
                  'pct_per_us_both': 100 * 62 / (6 * L)})

def gain(saves):
    # saves is a six-element list of (sliding_us, full_us).
    return 100 * (math.exp(sum(math.log(x['weighted_us'] /
        (x['weighted_us'] - 46 * ds - 16 * df))
        for x, (ds, df) in zip(loads, saves)) / 6) - 1)

vectors = {
    '0_kperm3_port': [(0, 0)] * 3 + [(2.05, 2.05), (3.01, 3.01), (5.92, 5.92)],
    '1_ss_pipeline': [(0, 0), (0, 0), (0, 0), (4, 4), (8, 8), (12, 12)],
    '2_first_moment': [(1, 1)] * 6,
    '3_q1_fp8_qk': [(0.4, 0.7), (0, 0), (0.6, 3), (0.8, 5), (0, 0), (0, 0)],
    '4_skinny_job_engine': [(2, 2), (3, 3), (4, 4), (0, 0), (0, 0), (0, 0)],
    '5_plan_publication': [(0.4, 0.4)] * 3 + [(0.8, 0.8)] * 3,
    '6_large_t_glue': [(0, 0)] * 4 + [(3, 3), (5, 5)],
    '7_lossless_prefix': [(1, 1)] * 3 + [(0, 0)] * 3,
    'all_idle_removed': [(0, 0)] * 4 + [(3.488, 3.616), (3.184, 3.392)],
}

def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]

def tree_sum(xs):
    xs = list(xs)
    while len(xs) > 1:
        xs = [f32(xs[i] + xs[i + 1]) for i in range(0, len(xs), 2)]
    return xs[0]

rng = random.Random(20261031)
tested = mismatches = 0
for nu in (1024, 8192):
    for scale in (0.0, 1e-8, 1.0, 1e8):
        for case in range(8):
            v = [f32(rng.gauss(0, 1) * scale) for _ in range(nu)]
            sq = [f32(x * x) for x in v] + [0.0] * (8192 - nu)
            direct = tree_sum(sq)
            for tile in (64, 128, 256):
                partials = [tree_sum(sq[i:i+tile]) for i in range(0, 8192, tile)]
                moved = tree_sum(partials)
                mismatches += struct.pack('<f', direct) != struct.pack('<f', moved)
                tested += 1

result = {
    'model_md5': hashlib.md5(MODEL.read_bytes()).hexdigest(),
    'loads': loads,
    'central_claims': {k: {'saves_s_f_us_by_T_1_8_16_32_128_256': v,
                            'exact_score_pct_claimed': gain(v)}
                       for k, v in vectors.items()},
    'first_moment_cpu': {'cases': tested, 'bit_mismatches': mismatches,
        'scope': 'same FP32 values and same binary reduction tree only; not GPU/codegen validation'},
    'sum_sensitivities': sum(x['pct_per_us_both'] for x in loads),
}
perm = []
for p in range(256):
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    perm.append(16 * (4 * t + j) + 4 * lg + i)
assert sorted(perm) == list(range(256))
scale_errors = sum(perm[16 * (4 * lg + j) + c] // 16 != 4 * ((c >> 1) & 3) + j
                   for lg in range(4) for j in range(4) for c in range(16))
rowmap = [(p >> 8) * 256 + perm[p & 255] for p in range(4096)]
assert sorted(rowmap) == list(range(4096))
result['kperm_cpu'] = {'stage_positions': len(perm), 'scale_block_errors': scale_errors,
    'intermediate_row_permutation_size': len(rowmap),
    'scope': 'index identity only, no CUDA or runtime output qualification'}
ext = Path('/home/yannic/okc_ext/okc-muse-spark-kernels')
theirs = json.loads((ext / 'results.json').read_text())['boards']['muse_decode_layer']
ours = json.loads((ROOT / 'problems/decode_layer/stack/stack10/profiles/cand_stack10.5107ee258b6a4f05.json').read_text())
result['cross_run_comparison_descriptive_only'] = [
    {'tag': m['shapes'][i]['tag'], 'alygg77_us': a['ours_us'], 'stack10_submit_us': b['median_ns'] / 1000,
     'stack10_minus_alygg77_us': b['median_ns'] / 1000 - a['ours_us']}
    for i, (a, b) in enumerate(zip(theirs['shapes'], ours['benchmarks']))]
out = Path(__file__).with_name('analysis.json')
out.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
