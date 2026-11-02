from pathlib import Path
import ast, hashlib, json
root = Path(__file__).resolve().parent
old = root / 'cand_keell_p.py'
s = old.read_text()
assert hashlib.md5(old.read_bytes()).hexdigest() == '7cefa8b318834f2822643cec5d549f72'
changes = []
def replace(tag, before, after, count=1):
    global s
    assert s.count(before) == count, (tag, s.count(before), count)
    s = s.replace(before, after)
    changes.append(dict(tag=tag, occurrences=count, before=before, after=after))
replace('attribution', '# okc: problem=muse_decode_layer\n', '# okc: problem=muse_decode_layer\n# NotPellew v2: real BF16 attention boundaries, completed Gluon GEMM casts,\n# and full-row post-gather boundary-2; no zero-tail norm precomputation.\n')
# All 12 call-site lines (21 expressions) are normalized Q/K, rotated Q/K,
# or completed attention before norm-gate; none is an internal softmax partial.
replace('native_bf16_helper', '__device__ __forceinline__ float pr8(float x) {\n  return x;\n}',
'''// B(x): SGLang BF16 activation boundary, exactly representable again in FP32.
// Call sites: Q/K norm -> RoPE, RoPE -> Q/FP8 K, completed attention -> norm-gate.
// Never use on softmax partials, FP32 residuals/router inputs, or gained expert rows.
__device__ __forceinline__ float bf16r(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}''')
# Rename every classified call, so the name cannot be mistaken for FP8 rounding.
assert s.count('pr8(') == 21, s.count('pr8(')
replace('classified_native_calls', 'pr8(', 'bf16r(', 21)
replace('triton_completed_attention', '    if NORMGATE:\n        o = o * tl.rsqrt(tl.sum(o * o, 0) / 64.0 + 1e-5)',
        '    if NORMGATE:\n        o = o.to(tl.bfloat16).to(tl.float32)  # completed attention before norm-gate\n        o = o * tl.rsqrt(tl.sum(o * o, 0) / 64.0 + 1e-5)')
# CuBLAS FP32 output and fallback dense() can reach these Gluon boundaries.
replace('gluon_completed_branch',
        '    b = _gl.load(Branch + row * F + c, c < F, 0).to(_gl.float32)',
        '    b = _gl.load(Branch + row * F + c, c < F, 0).to(_gl.bfloat16).to(_gl.float32)', 2)
replace('router_recompute_gain',
        '    gw = 1.0 + tl.load(G + offs).to(tl.float32)\n    hh = s1 *',
        '    gw = (1.0 + tl.load(G + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)\n    hh = s1 *')
replace('remove_b2s_dispatch',
'''        if post and width == 1024 and nu == 1024:
            _graft_b2_module().b2s(br, stream, g["post2"], g["pre2"], g["alpha2"], g["beta2"], h_out, s_out)
            return True
''', '')
# The sliced GEMM stays. Explicit padding is baseline.py's identity-all-gather
# stand-in, not next-norm work: in serving it is replaced by the actual TP gather.
# Boundary2 then reads all 8192 columns *after* its wait, for every T.
replace('graft_full_gathered_row',
'''    nu = wu.shape[0]
    s2 = torch.empty((T, HIDDEN), **f32)
    out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if not _graft_boundary(P, S, T, s1, state, True, s2, out, nu=nu):''',
'''    nu = wu.shape[0]
    if T <= 8:
        # Identity all-gather stand-in, exactly as baseline F.pad: serving fills
        # the other ranks' columns here. No boundary-2 work precedes this point.
        P = F.pad(P, (0, HIDDEN - nu))
        nu = HIDDEN
    s2 = torch.empty((T, HIDDEN), **f32)
    out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if T <= 8 or not _graft_boundary(P, S, T, s1, state, True, s2, out, nu=nu):''')
# Fail closed even if a caller invokes a saved upstream wrapper directly.
for fn in ('_sl_cluster_after_attention', '_sl_tile_after_attention', '_gle_after_attention'):
    tree=ast.parse(s)
    node=next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name==fn)
    lines=s.splitlines(keepends=True)
    first=node.body[0]
    pos=first.end_lineno if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value,str) else node.lineno
    lines.insert(pos, '    raise RuntimeError("N2b: legacy carry/tail boundary path is disabled; use _graft_after_attention")\n')
    s=''.join(lines)
    changes.append(dict(tag='reject_'+fn))
replace('disable_sl_cluster_config', 'SL_CLUSTER_CONFIG={1: (8, 256), 8: (16, 1024)}', 'SL_CLUSTER_CONFIG={}  # N2b: legacy carry/tail paths disabled')
replace('disable_sl_tile_config', 'SL_TILE_CONFIG={1:(4,1,True),8:(4,4,True)}', 'SL_TILE_CONFIG={}  # N2b: legacy carry/tail paths disabled')
replace('final_graft_dispatch',
'''    # Separate o -> BF16 -> boundary: serving TP all-reduce precedes the
    # boundary in both paths. Keep the original small-T carry/tail fusion.
    if T in SL_TILE_CONFIG and state.get('bfp') is not None:
        return _sl_tile_after_attention(data, state, o_in, gate, T)
    return _graft_after_attention(data, state, o_in, gate, T)''',
'''    # Serving TP all-reduce precedes boundary 1; TP all-gather precedes boundary 2.
    # No small-T carry/tail specialization: every norm consumes its whole row.
    return _graft_after_attention(data, state, o_in, gate, T)''')
replace('remove_unused_tail_builds',
'''    _graft_glue_module()
    _graft_b2_module()
    _sl_cluster_module()
    _graft_lt_plan(st)''',
'''    _graft_glue_module()
    _graft_lt_plan(st)''')
ast.parse(s)
out=root/'cand_keell_p2.py'
assert not out.exists(), out
out.write_text(s)
(root/'P2_CHANGES.json').write_text(json.dumps(changes,indent=2)+'\n')
print(out.name, hashlib.md5(out.read_bytes()).hexdigest(), len(out.read_bytes()), len(changes))
