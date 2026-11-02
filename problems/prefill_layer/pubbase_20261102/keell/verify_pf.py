#!/usr/bin/env python3
"""CPU/source-only routing, preservation and board-audit receipt; no candidate import."""
import ast
import copy
import hashlib
import json
import py_compile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BOARD = ROOT / 'h200/candidates/prefill_layer/board1030_hard2b/cand_vj_hard2b.py'
SCORed = [
    (1, 753, 80000, 2048), (1, 753, 80000, 0),
    (4, 753, 80000, 2048), (4, 753, 80000, 0),
    (1, 16384, 0, 0), (1, 16384, 32768, 2048),
    (1, 16384, 32768, 0), (1, 16384, 65536, 0),
]


def functions(src):
    return {n.name: n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}


def const(src, key):
    return ast.literal_eval(next(n.value for n in ast.parse(src).body
                               if isinstance(n, ast.Assign)
                               and any(isinstance(t, ast.Name) and t.id == key for t in n.targets)))


def load_function(src, names, env):
    fs = functions(src)
    module = ast.Module(body=[copy.deepcopy(fs[k]) for k in names], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), '<source-only>', 'exec'), env)


if __name__ == '__main__':
    px = (HERE / 'cand_keell_px.py').read_text()
    pf = (HERE / 'cand_keell_pf.py').read_text()
    board = BOARD.read_text()
    for name in ('cand_keell_pf.py', 'make_cand_keell_pf.py', 'verify_pf.py'):
        py_compile.compile(str(HERE / name), cfile=str(HERE / '__pycache__' / (name + '.pf.pyc')), doraise=True)
    old, new = functions(px), functions(pf)
    changed = {'prepare', '_attention', '_attention_norm_gate', '_attn_variant', '_zh_ok', 'kernel_fn', '_build'}
    preserved = []
    for name in sorted(set(old) & set(new) - changed):
        assert ast.dump(old[name], include_attributes=False) == ast.dump(new[name], include_attributes=False), name
        preserved.append(name)
    # All device code before the removed attention suffix is byte-identical except the one SiLU helper.
    prefix = const(px, '_CUDA_SRC').split('namespace okc_moe {\n// ---- gather the attended keys/values')[0]
    a = prefix.index('// SwiGLU\'s x * sigmoid(x)')
    b = prefix.index('// wgmma descriptor', a)
    pf_device = const(pf, '_CUDA_SRC')
    x = pf_device.index('// NP-PF-R1:')
    y = pf_device.index('// wgmma descriptor', x)
    assert prefix[:a] + prefix[b:] == pf_device[:x] + pf_device[y:]
    assert const(px, 'LT_CPP') == const(pf, 'LT_CPP')
    assert const(px, 'LT_GLUE') == const(pf, 'LT_GLUE')
    # Execute the actual kernel_fn prefix with spies; stop before output projection.
    node = copy.deepcopy(new['kernel_fn'])
    stop = next(i for i, n in enumerate(node.body) if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'a' for t in n.targets))
    node.body = node.body[:stop] + [ast.Return(value=ast.Name(id='og', ctx=ast.Load()))]
    events = []
    class Tensor:
        device = 'source-only'
        def view(self, dtype):
            events.append('view:' + dtype)
            return self
    env = dict(torch=SimpleNamespace(empty=lambda *a, **kw: Tensor(), uint8='u8'), Q_SIZE=1024, FP8='e4m3',
               _mm=lambda *a: events.append('qkv') or Tensor(),
               _run_qk_prep=lambda *a: events.append('qk_prep'),
               _attention_norm_gate=lambda *a: events.append('FA3_norm_gate') or 'result')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), '<kernel-prefix>', 'exec'), env)
    load_function(pf, ['_attn_variant', '_zh_ok'], env)
    cases = [(B, L, ctx, win, 1) for B, L, ctx, win in SCORed]
    cases += [(1, 300, 0, 2048, 1), (1, 753, 3000, 0, 1), (2, 753, 2500, 2048, 1),
              (3, 200, 5000, 0, 64), (1, 4096, 4096, 2048, 1)]
    cases += [(B, L, 8192, win, page) for B in (1, 2, 4, 5)
              for L in (1, 7, 8, 752, 754, 4095, 4097, 16383, 16385)
              for win in (0, 2048) for page in (1, 3, 64)]
    for B, L, ctx, win, page in cases:
        cfg = dict(batch=B, q_len=L, tokens=B*L, window=win, page_size=page)
        st = {'attn_choice': dict.fromkeys(('slide', 'full_long', 'full_short', 'full_batch'), 43), 'zh': object()}
        assert env['_attn_variant'](st, cfg) is None
        assert env['_zh_ok'](st, cfg) is False
        events.clear()
        assert env['kernel_fn']({'config': cfg, 'attn_input': Tensor()}, st) == 'result'
        assert events == ['qkv', 'qk_prep', 'view:e4m3', 'FA3_norm_gate'], events
    # Board routing is evaluated from its real Python functions, without importing/building it.
    benv = {k: const(board, k) for k in ('ATTN_VARIANTS', 'ATTN_SPLIT_MODE', '_NSM', 'ATTN_FIXED')}
    load_function(board, ['_attn_variant', '_attn_splits'], benv)
    routes = []
    class Pages:
        def __init__(self, B, S): self.shape = (B, S)
    for B, L, ctx, win in SCORed:
        cfg = dict(batch=B, q_len=L, tokens=B*L, window=win, page_size=1)
        v = benv['_attn_variant']({'attn_choice': benv['ATTN_FIXED']}, cfg)
        ns = benv['_attn_splits'](cfg, {'page_table': Pages(B, ctx+L)}, v)
        routes.append(dict(batch=B, q_len=L, ctx=ctx, window=win, pf='FA3 + norm_gate',
                           hard2b_variant=v, hard2b_splits=ns))
    result = dict(verdict='PASS_SOURCE_ONLY', pf_md5=hashlib.md5(pf.encode()).hexdigest(),
                  px_md5=hashlib.md5(px.encode()).hexdigest(), board_md5=hashlib.md5(board.encode()).hexdigest(),
                  py_compile='PASS', ast='PASS', route_configs=len(cases),
                  preserved_python_functions=preserved, retained_device_prefix_except_silu='BYTE_IDENTICAL',
                  lt_sources='BYTE_IDENTICAL', routes=routes,
                  limitation='No candidate import, GPU execution, numerical or runtime qualification.')
    (HERE / 'verify_pf.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
