#!/usr/bin/env python3
"""Reproducible lab copies of vjeux Apache-2.0 hard3. Never edits rebase/."""
from pathlib import Path
import hashlib
HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'rebase/cand_vj_hard3.py'
src = BASE.read_text()
EXPECTED = '8c222e4322b21dd8276caeada0aea432'
assert hashlib.md5(src.encode()).hexdigest() == EXPECTED, 'hard3 source drift: inspect before regenerating'

def replace(s, old, new):
    assert s.count(old) == 1, (old[:100], s.count(old))
    return s.replace(old, new, 1)

def write(name, s):
    s = replace(s, 'okc_attn_v298h3{tag}', f'okc_attn_sl_{name}{{tag}}')
    s = s.replace('# hard3: base plus the K2 page-index fence only. K3 is not in this file.',
                  f'# NotPellew sliding lab {name}, modified 2026-10-28 from hard3. UNTESTED until HANDOFF records hardware gates.\n# hard3: base plus the K2 page-index fence only. K3 is not in this file.', 1)
    (HERE / f'cand_{name}.py').write_text(s)

write('base', src)
phase = replace(src, '#define DBGSTRIDE (OKC_SEGDBG ? 64 : 16)', '#define DBGSTRIDE 128 // lab: ns stamps [0:64], clock64 stamps [64:128]')
a = phase.index('#define DBG(k)')
b = phase.index('__device__ __forceinline__ void ldsm_x4', a)
phase = phase[:a] + '''#define DBG(k) do { if (OKC_DBGON && p.dbg && threadIdx.x == 0) { \\
  const long long _ns = gtime(); const long long _cy = clock64(); \\
  const int _base = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE; \\
  p.dbg[_base + (k)] = _ns; p.dbg[_base + 64 + (k)] = _cy; } } while (0);

''' + phase[b:]
phase = replace(phase, '#define OKC_DBGON 0 ', '#define OKC_DBGON 1 ')
phase = replace(phase, '  // ---- 1. page indices', '  DBG(16);\n  // ---- 1. page indices')
phase = replace(phase, '  // ---- 2. K/V of the first', '  DBG(17);\n  // ---- 2. K/V of the first')
phase = replace(phase, '  // ---- 3. while they load:', '  DBG(18);\n  // ---- 3. while they load:')
phase = phase.replace('  PROF_INIT\n  for (int i = 0;', '  DBG(19);\n  PROF_INIT\n  for (int i = 0;', 1)
phase = replace(phase, '  const int nit = S2 ?', '  DBG(19);\n  const int nit = S2 ?')
# Warp-0 instruction-issue marks; QK/PV marks do not claim completion beyond existing waits.
phase = phase.replace('      if (i == 0) DBG(12);', '      if (i == 0) DBG(12);')
phase = replace(phase, '  // ---- merge: rescale', '  // ---- merge: rescale')
# Distinguish atomic publication from request/grid wait.
phase = replace(phase, '  constexpr bool MRG2 = OKC_MERGE2;', '  DBG(20);\n  constexpr bool MRG2 = OKC_MERGE2;')
phase = replace(phase, '  if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {\n    // flat cooperative mode:', '  DBG(21);\n  if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {\n    // flat cooperative mode:')
# End after final CTA synchronization, includes other warps finishing their output stores (not DRAM completion).
phase = replace(phase, '  return true;\n}\n\n// Flat grids', '  DBG(22);\n  return true;\n}\n\n// Flat grids')
write('phase', phase)
print('generated base + phase; source md5', EXPECTED)
