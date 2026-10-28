#!/usr/bin/env python3
"""Isolated sliding-latency followups; UNTESTED until block A/B and gates."""
from make_lab import src, replace, write


def with_original_plan(s, name, flags):
    route = f'''
_SLIDING_MOD = None
_LAB_FLAGS = {flags!r}

def _sliding_module():
    global _SLIDING_MOD
    if _SLIDING_MOD is None:
        _SLIDING_MOD = _build(tag="_{name}", flags=_LAB_FLAGS)
    return _SLIDING_MOD


def _lab_plan(data):
    cfg=data["config"]
    pairs=cfg["num_kv_heads"]//2
    plan=_plan(cfg["batch"],pairs,cfg["q_len"],cfg["window"],data["page_table"].shape[1],cfg["page_size"],data["qkv"].device)
    plan.update(_TUNED.get((cfg["batch"],cfg["q_len"],True,pairs),{{}}))
    return plan if plan["cs"] <= 1 else None

'''
    s = replace(s, 'def kernel_fn(data: Inputs) -> torch.Tensor:', route + '\ndef kernel_fn(data: Inputs) -> torch.Tensor:')
    return replace(s, '    return _launch(data)\n', '''    if data["config"]["window"]:
        plan=_lab_plan(data)
        if plan is not None:
            return _launch(data,_mod=_sliding_module(),**plan)
    return _launch(data)
''')


anchor = '''  if constexpr (!FLAT && OKC_FINWARM) {   // warm the cold last-CTA finalize code while the first tiles load
'''
gatepre = '''#if defined(NP_GATEPRE) && NP_GATEPRE
  if constexpr (!FLAT) {
    // Split 0 prefetches each gate row once; the last/cooperative finalizer consumes them after the tile chain.
    if (first && p.cs <= 1 && tid < L * 16) {
      const int j = tid >> 4, hh = tid & 15;
      const char* gp = reinterpret_cast<const char*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv +
          (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64);
      asm volatile("prefetch.global.L2 [%0];" :: "l"(gp));
    }
  }
#endif
'''
s = replace(src, anchor, gatepre + anchor)
write('gatepre', with_original_plan(s, 'gatepre', ('-DNP_GATEPRE=1',)))

write('finwarm', with_original_plan(src, 'finwarm', ('-DOKC_FINWARM=1',)))
print('generated gatepre, finwarm; UNTESTED')
