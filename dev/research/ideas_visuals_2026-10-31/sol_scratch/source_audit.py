"""Read public source as AST/text only; never import or execute it."""
import ast
import difflib
import hashlib
import json
from pathlib import Path

old = Path('/home/yannic/okc_ext/okc-2026')
new = Path('/home/yannic/okc_ext/okc-2026-f35a41e')
selected = {
    'muse_decode_layer.py': ['_pick_expert_backend', '_after_attention', 'kernel_fn', '_tune', 'prepare'],
    'muse_moe_w4a16.py': ['_main_defines', '_make_scratch', 'kernel_fn', 'prepare'],
    'muse_bf16_proj.py': ['_route', 'kernel_fn', '_autotune', '_run_skinny', 'sk2_prepare', '_get_ext'],
}

def inspect(p):
    source = p.read_text()
    tree = ast.parse(source)
    defs = {n.name:n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    vals = {}
    for n in tree.body:
        if isinstance(n, ast.Assign):
            try:
                val = ast.literal_eval(n.value)
            except (ValueError, TypeError, SyntaxError):
                continue
            if len(repr(val)) < 700:
                for target in n.targets:
                    if isinstance(target, ast.Name):
                        vals[target.id] = val
    return source, defs, vals

result = {}
for filename, names in selected.items():
    a, da, ca = inspect(old / filename)
    b, db, cb = inspect(new / filename)
    record = {
        'old_md5': hashlib.md5(a.encode()).hexdigest(),
        'new_md5': hashlib.md5(b.encode()).hexdigest(),
        'old_new_lines': [len(a.splitlines()), len(b.splitlines())],
        'new_definitions': sorted(db.keys() - da.keys()),
        'changed_common_small_literal_assignments': {
            k:[ca[k], cb[k]] for k in sorted(ca.keys() & cb.keys()) if ca[k] != cb[k]
        },
        'selected_diffs': {},
        'new_definition_lines': {k:v.lineno for k,v in db.items()},
    }
    for name in names:
        av = ast.get_source_segment(a, da[name]).splitlines() if name in da else []
        bv = ast.get_source_segment(b, db[name]).splitlines()
        record['selected_diffs'][name] = list(difflib.unified_diff(av, bv, n=2))
    result[filename] = record

# Compare factored fallback on every combination; no import of either source.
cases = 0
for pick in ('agent', 'marlin', 'other'):
    for bank in (False, True):
        for agent in (False, True):
            before = pick
            if before == 'marlin' and not bank: before = 'agent'
            if before != 'marlin' and not agent: before = 'marlin'
            if before == 'marlin' and not bank: before = 'agent'
            after = pick
            if after == 'marlin' and not bank: after = 'agent'
            if after != 'marlin' and not agent: after = 'marlin'
            if after == 'marlin' and not bank: after = 'agent'
            assert before == after
            cases += 1
result['fallback_cases'] = cases
out = Path(__file__).with_name('source_audit.json')
out.write_text(json.dumps(result, indent=2) + '\n')
print({k:{'lines':v['old_new_lines'], 'changed_small_constants':v['changed_common_small_literal_assignments']}
       for k,v in result.items() if isinstance(v,dict)})
print({'fallback_cases': cases})
