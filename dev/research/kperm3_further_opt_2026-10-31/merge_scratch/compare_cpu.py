"""Read-only source/receipt comparison. Standard library only; no candidate execution."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
D = ROOT / 'dev/research/kperm3_further_opt_2026-10-31'
PINS = {
    D / 'astra.md': '2ce2a3ce4afa1f2f6634f6474da760bd',
    D / 'opus.md': 'acf1254e088d42eca29c7fe0d4369f16',
    ROOT / 'dev/research/kperm3_further_opt_review_2026-10-31.md': '51e4a36beed94fa85b2f6996925c73e5',
}
RECEIPT_ANALYSIS = ROOT / 'dev/research/h200_explore_2026-10-31/batch0769_0770_results_sol.md'
RECEIPT_SHA256 = 'd9563d76de5cf54cd2bfedc612c06499b15439ff7c5803a9843b3529b84e88c2'
def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()
def verify():
    for p, expected in PINS.items():
        assert md5(p) == expected, str(p)
    for line in (D / 'INPUTS.md5').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert md5(ROOT / name) == digest, name
    assert hashlib.sha256(RECEIPT_ANALYSIS.read_bytes()).hexdigest() == RECEIPT_SHA256
verify()
out = {'scope': 'CPU source and arithmetic only; existing compile/GPU receipts read, not rerun',
       'report_pins': {str(p.relative_to(ROOT)): h for p,h in PINS.items()}}
out['new_sealed_receipt_analysis'] = {'path': str(RECEIPT_ANALYSIS.relative_to(ROOT)),
    'sha256': RECEIPT_SHA256, 'scope': 'sealed analysis read; raw traces/receipts not reanalyzed by merge'}

def cuda(path):
    tree = ast.parse(path.read_text())
    return next(n.value.value for n in tree.body if isinstance(n,ast.Assign)
                and any(isinstance(t,ast.Name) and t.id == 'MOE_CUDA_SRC' for t in n.targets))
out['device_source_identity'] = {}
for tag, p in [('base', ROOT / 'problems/decode_layer/stack/stack10r/cand_stack10rnx3w.py'),
               ('kp3', ROOT / 'problems/decode_layer/kperm3_portable/fixtures_v3/FIXTURE_cand_stack10rnx3w_kperm3.py')]:
    cu = cuda(p)
    cut = cu.index('}  // namespace okc\n') + len('}  // namespace okc\n')
    dev = cu[:cut] + '\ntemplate __global__ void okc::moe_fused<false>(okc::Params);\ntemplate __global__ void okc::moe_fused<true>(okc::Params);\n'
    saved = D / f'opus_scratch/{tag}_dev.cu'
    assert dev == saved.read_text()
    out['device_source_identity'][tag] = {'python_md5': md5(p), 'device_tu_md5': md5(saved),
                                       'exact_ast_extraction_identity': True}
f = '_ZN3okc9moe_fusedILb0EEEvNS_6ParamsE'
out['static_receipt_normalization'] = {}
for tag in ['base_noflush','kp3_noflush','ko_none','ko_dq','ko_hm','ko_both','lb512_gs2','lb512_gs4']:
    p = D / f'opus_scratch/census_{tag}.json'
    c = json.loads(p.read_text())[f]
    out['static_receipt_normalization'][tag] = {'receipt_md5': md5(p),
        'whole_function_including_nop': c['ALL'],
        'source_attributed_static_total': c['stage:ALL'],
        'divisor_32_inline_copies_not_dynamic_replays': 32,
        'per_copy': {k.removeprefix('stage:'): v/32 for k,v in c.items() if k.startswith('stage:')},
        'classes_per_copy_mnemonic_only': {k.removeprefix('stage_class:'): v/32 for k,v in c.items() if k.startswith('stage_class:')}}
b = out['static_receipt_normalization']['base_noflush']['per_copy']
k = out['static_receipt_normalization']['kp3_noflush']['per_copy']
out['base_minus_kp3_static_per_copy'] = {q:b.get(q,0)-k.get(q,0) for q in sorted(set(b)|set(k))}
out['source_work_per_lane_stage'] = {'dq_words':16, 'dq_ops_per_word':9, 'dq_ops':144,
    'hmul2_base_and_kp3':64, 'scale_pairs_base':16, 'scale_pairs_kp3':4,
    'scale_build_instructions_base':32, 'scale_build_instructions_kp3':8,
    'scale_loads_base':4, 'scale_loads_kp3':1,
    'direct_scale_instruction_saving':24+3, 'kp3_arithmetic_dq_scale_hmul':144+8+64,
    'source_style_residual_306_minus_216_minus_5lds_minus_16mma':306-216-5-16,
    'exact_static_other_class_per_copy':2568/32,
    'exact_static_other_minus_lds_hgmma':(2568-160-492)/32}
out['floors_CLAIMED_model_not_measurements'] = {
    'weight_bytes_per_expert':3*4096*4096*9//16,
    'hbm_us_per_expert_at_4p8TBps':3*4096*4096*9/16/4_800_000,
    'gather_read_write_us_per_route':2*4096*2/4_800_000,
    'expanded_scale_extra_bytes_per_expert':3*4096*4096//16,
    'expanded_scale_increase_fraction_of_packed':1/9,
    'block_scale_compression_max_saving_4bit_no_metadata':1/18,
    'block_scale_compression_max_saving_5bit_no_metadata':1/24,
}
out['counterexamples'] = {
    'unequal_k_scales': {'x':[1,1], 'codes':[1,1], 'scales':[1,2], 'correct':3, 'single_scale_one_result':2},
    'hidden_work_can_cancel': 'A/B equal can mean saved scale time equals added gather time, or both hidden; not identifiable without C',
    'occupancy_register_arithmetic_only': {'96_times_576':96*576,'128_times_512':128*512,
      '128_times_576':128*576,'registers_assumed_per_sm':65536},
}
out['selected_receipt_manifest_checks'] = {}
for dirname, manifest_name, names in [
    ('opus_scratch', 'MD5SUMS_opus_scratch', [
        'census.py', 'census_show.py', 'compile.sh', 'extract_cu.py',
        'census_base_noflush.json', 'census_kp3_noflush.json',
        'census_ko_none.json', 'census_ko_dq.json', 'census_ko_hm.json', 'census_ko_both.json',
        'census_lb512_gs2.json', 'census_lb512_gs4.json',
        'base_dev.cu', 'kp3_dev.cu', 'kp3_lb_dev.cu', 'kp3_rreg_dev.cu',
        'dq_partition.py', 'dq64_partition.py', 'dq64_mix.py', 'dq_validate.py',
        'make_ko_fixture.py', 'ko_fixtures/MANIFEST_KO.json', 'scale_stats.json', 'scale_span_all.json',
        'build/kp3.ptxas.log', 'build/kp3_gs4.ptxas.log',
        'build/lb512_gs4.ptxas.log', 'build/rreg_gs4.ptxas.log']),
    ('astra_scratch', 'ARTIFACTS.md5', [
        'gpu_results.json', 'cpu_results.json', 'accounting.json', 'accounting.py',
        'proofs.py', 'compile.log', 'H200_REQUEST.md']),
]:
    directory = D / dirname
    manifest = {}
    for line in (directory / manifest_name).read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        manifest[Path(name).name if '/' not in name.lstrip('./') else name.removeprefix('./')] = digest
    for name in names:
        # ARTIFACTS uses repository-root paths; Opus uses paths relative to its scratch.
        keys = [name, str((directory / name).relative_to(ROOT))]
        expected = next((manifest[k] for k in keys if k in manifest), None)
        assert expected is not None, (dirname, name, 'missing manifest entry')
        actual = md5(directory / name)
        assert actual == expected, (dirname, name, 'receipt drift')
        out['selected_receipt_manifest_checks'][str((directory / name).relative_to(ROOT))] = actual
pf = json.loads((ROOT / 'problems/decode_layer/kperm3_portable/fixtures_v3/FIXTURE_cand_stack10rnx3w_kperm3.preflight.json').read_text())
main = next(b for b in pf['builds'] if b['tag'] == 'moe_main')
c = next(c for c in main['kernels'] if c['symbol'] == f)
assert c['instr'] + c['nop'] == out['static_receipt_normalization']['kp3_noflush']['whole_function_including_nop']
out['kp3_nop_reconciliation'] = {'preflight_instr': c['instr'], 'preflight_nop': c['nop'],
                                'sum_equals_opus_whole_function': True}
verify()
print(json.dumps(out, indent=2, sort_keys=True))
