#!/usr/bin/env python3
"""Reproduce the FA3-only derivative from the pinned px source, without importing it."""
import ast
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_MD5 = "59510448ba066db12761b3f1b956f357"


def once(src, old, new):
    assert src.count(old) == 1, (old[:90], src.count(old))
    return src.replace(old, new, 1)


def cut(src, start, end, replacement=""):
    lo = src.index(start)
    hi = src.index(end, lo)
    return src[:lo] + replacement + src[hi:]


def replace_function(src, name, replacement):
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = src.splitlines(keepends=True)
    return "".join(lines[:node.lineno - 1]) + replacement + "".join(lines[node.end_lineno:])


def make(src):
    assert hashlib.md5(src.encode()).hexdigest() == BASE_MD5
    src = once(src, '#   MODIFIED by team NotPellew. Changes (all marked "NP-PORT" in the code), and nothing else:',
               '#   MODIFIED by team NotPellew. Inherited portability changes (marked "NP-PORT"):')
    src = once(src, '#   Not changed: kernel launch structure, tile tables, tuning pins, the single MoE weight layout, the attention kernels.',
               '#   NP-PF: FA3-only attention; custom attention sources/builds/tuning removed.\n'
               '#   NP-PF-R1: SiLU uses x / (1.f + expf(-x)); inherited BF16 gate/up/output boundaries kept.\n'
               '#   Non-attention launch structure, tuning pins, single MoE layout and weight-ring fence retained.')
    # No shape-dependent selection/tuning and no custom attention init, even in prepare.
    src = once(src, '    global SIDE_STREAM\n    dev = weights["qkv_gate"].device',
               '    global SIDE_STREAM\n    if _fa3 is None:\n'
               '        raise RuntimeError("NP-PF requires FA3; no custom or synchronizing attention fallback")\n'
               '    dev = weights["qkv_gate"].device')
    src = once(src, '    st["attn_smem"] = ATTN_SMEM + (0 if props.major >= 9 else ATTN_SMEM_SM80_EXTRA)\n'
               '    st["mod"].attn_init(st["attn_smem"])\n', '')
    src = once(src, '    st["attn_choice"] = _choose_attention(st, props)\n    _zh_prepare(st)',
               '    st["attn_choice"] = None  # NP-PF: all shapes use FA3\n    st["zh"] = None')
    src = once(src, 'for fn in (_selftest_attn2, _selftest_boundary):', 'for fn in (_selftest_boundary,):')
    src = once(src, '        return _attention_fallback(data, q8, cfg)',
               '        raise RuntimeError("NP-PF requires FA3")')
    src = once(src, '    """FA3 paged FP8 attention (or the FP32 fallback when FA3 is unavailable)."""',
               '    """FA3 paged FP8 attention; fail closed when FA3 is unavailable."""')
    src = once(src, '    att = _attention(data, q8, cfg)\n',
               '    att = _attention(data, q8, cfg).to(torch.bfloat16)  # NP-PF: SGLang boundary before output norm/gate\n')
    src = cut(src, 'PREP_SPLIT_MAX_T =', 'FALLBACK_Q_BLOCK =')
    src = cut(src, 'def _attn_splits(', '# --------------------------------------------------------------------------------------\n# MoE:',
              'def _attn_variant(st, cfg):\n'
              '    """NP-PF: no custom attention for any config or prepare-time state."""\n'
              '    return None\n\n\n')
    # Delete ZH source, import-time builder thread, and synthetic validation paths.
    src = cut(src, 'def _run_attention(', 'def kernel_fn(',
              'ZH_FMHA = {"slide": False, "full_long": False, "full_short": False, "full_batch": False}\n'
              'ZH_EXACT = True  # retained provenance; no ZH source or build remains\n\n\n'
              'def _zh_ok(st, cfg):\n'
              '    """NP-PF: ZH is unconditionally disabled, including stale state."""\n'
              '    return False\n\n\n')
    src = cut(src, '    av = _attn_variant(st, cfg)', '    q8 = torch.empty((T, Q_SIZE)',
              '    qkv = _mm(st, data["attn_input"], "qkv")\n')
    src = once(src, '    og = _zh_attn(st, data, q8, qkv, cfg) if zh else _run_attention(st, data, q8, qkv, cfg, av, pre)',
               '    og = _attention_norm_gate(data, q8.view(FP8), qkv, cfg)  # NP-PF: FA3 on every shape')
    src = replace_function(src, '_selftest_attn2', '')
    # Remove custom-attention exports/declarations/wrappers from the host TU.
    src = cut(src, 'void k_kv_gather(', 'void k_moe_init(int smem);')
    src = cut(src, 'void k_attn_prep(', 'static cudaStream_t cur()')
    src = cut(src, 'void kv_gather(', 'void moe_init(int64_t smem)')
    src = cut(src, 'void attn_prep(', "'''\n\nGLUE =")
    # Remove matching launch glue and all custom attention CUDA, retaining qk_prep.
    src = once(src, 'static int g_attn_merge_host = 0;\n', '')
    src = cut(src, 'void k_kv_gather(', 'void k_moe_fused(')
    src = cut(src, '// ---- attention ----\n#define ATTN_HALF_MAX', "'''\n\n_CUDA_SRC =")
    src = cut(src, 'namespace okc_moe {\n// ---- gather the attended keys/values', "'''\n\nLT_CPP =")
    src = once(src, '                                  "kv_gather", "attn_prep", "attn_fwd", "attn_init", "attn_set_prof"],',
               '                                  ],')
    src = once(src, '# and the file\'s own Hopper kernel (validated + tuned in prepare).',
               '# with FA3 required on every device/config in this derivative.')
    src = once(src, '// SwiGLU\'s x * sigmoid(x) as 0.5 x (1 + tanh(x / 2)): one MUFU op instead of exp + reciprocal (the epilogue is\n'
               '// MUFU-bound and the tensor cores idle during it)\n'
               'DEVI float silu_fast(float x) {\n  float t;\n'
               '  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));\n'
               '  return 0.5f * x * (1.f + t);\n}',
               '// NP-PF-R1: direct SiLU; caller keeps the NP-PORT-4 BF16 gate/up boundary.\n'
               'DEVI float silu_fast(float x) {\n  return x / (1.f + expf(-x));\n}')
    ast.parse(src)
    for forbidden in ('ZH_CUDA_SRC', '_ZH_THREAD', '_attn_custom', 'okc_attn::', 'tanh.approx', 'ex2.approx.f16x2'):
        assert forbidden not in src, forbidden
    return src


if __name__ == '__main__':
    base = HERE / 'cand_keell_px.py'
    dest = HERE / 'cand_keell_pf.py'
    output = make(base.read_text())
    dest.write_text(output)
    print(hashlib.md5(output.encode()).hexdigest(), dest)
