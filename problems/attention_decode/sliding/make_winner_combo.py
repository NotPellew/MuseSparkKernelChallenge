#!/usr/bin/env python3
"""Hash-bound, UNTESTED combination of a measured winner with latency controls."""
import argparse
import hashlib
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent


def replace(s, old, new):
    assert s.count(old) == 1, (old[:100], s.count(old))
    return s.replace(old, new, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('winner', choices=['ring4', 'ring6', 'ready', 'last', 'fin4'])
    ap.add_argument('--expect-md5', required=True)
    ap.add_argument('--gatepre', action='store_true')
    ap.add_argument('--fin4', action='store_true')
    args = ap.parse_args()
    if not args.gatepre and not args.fin4:
        raise SystemExit('select at least one control')
    source_path = HERE / f'cand_{args.winner}.py'
    s = source_path.read_text()
    actual = hashlib.md5(s.encode()).hexdigest()
    assert actual == args.expect_md5, (actual, args.expect_md5)
    suffix = ('_gatepre' if args.gatepre else '') + ('_fin4' if args.fin4 else '')
    name = args.winner + suffix

    if args.fin4:
        s = replace(s, '  constexpr int GP = PASSES >= 2 ? 2 : 1;', '''#ifndef NP_FIN_GROUP
#define NP_FIN_GROUP 2
#endif
  constexpr int GP = PASSES >= NP_FIN_GROUP ? NP_FIN_GROUP : PASSES;
  static_assert(PASSES % GP == 0, "finalize groups must cover whole passes");''')

    if args.gatepre:
        anchor = '''  if constexpr (!FLAT && OKC_FINWARM) {   // warm the cold last-CTA finalize code while the first tiles load
'''
        gatepre = '''#if defined(NP_GATEPRE) && NP_GATEPRE
  if constexpr (!FLAT) {
    if (first && p.cs <= 1 && tid < L * 16) {
      const int j = tid >> 4, hh = tid & 15;
      const char* gp = reinterpret_cast<const char*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv +
          (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64);
      asm volatile("prefetch.global.L2 [%0];" :: "l"(gp));
    }
  }
#endif
'''
        s = replace(s, anchor, gatepre + anchor)

    flags = []
    if args.gatepre:
        flags.append('-DNP_GATEPRE=1')
    if args.fin4:
        flags.append('-DNP_FIN_GROUP=4')
    if args.winner == 'last':
        route = f'''
_SLIDING_MOD = None
_LAB_FLAGS = {tuple(flags)!r}

def _sliding_module():
    global _SLIDING_MOD
    if _SLIDING_MOD is None:
        _SLIDING_MOD = _build(tag="_{name}", flags=_LAB_FLAGS)
    return _SLIDING_MOD

'''
        s = replace(s, 'def kernel_fn(data: Inputs) -> torch.Tensor:', route + '\ndef kernel_fn(data: Inputs) -> torch.Tensor:')
        s = replace(s, '            return _launch(data,**plan)', '            return _launch(data,_mod=_sliding_module(),**plan)')
    else:
        match = re.search(r'^_LAB_FLAGS = \((.*)\)$', s, re.M)
        assert match, args.winner
        old_flags = match.group(1).rstrip().rstrip(',')
        additions = ''.join(', ' + repr(flag) for flag in flags)
        s = s[:match.start()] + f'_LAB_FLAGS = ({old_flags}{additions})' + s[match.end():]

    s = replace(s, f'okc_attn_sl_{args.winner}{{tag}}', f'okc_attn_sl_{name}{{tag}}')
    s = replace(s, f'# NotPellew sliding lab {args.winner},', f'# NotPellew sliding lab {name},')
    out = HERE / f'cand_{name}.py'
    out.write_text(s)
    print(out.name, hashlib.md5(s.encode()).hexdigest(), 'UNTESTED')


if __name__ == '__main__':
    main()
