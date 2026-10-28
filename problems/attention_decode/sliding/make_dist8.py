#!/usr/bin/env python3
"""Distributed sense-reversing q8 cooperative barrier; UNTESTED."""
from make_lab import src, replace, write


def with_original_plan(s, name, flags):
    limit = 16 if '-DNP_DIST8_MAX=16' in flags else 1024
    route = f'''
_SLIDING_MOD = None
_LAB_FLAGS = {flags!r}
_SENSE_FLAGS = True
_DIST8_MAX = {limit}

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


anchor = '''    if (tid == 0 && (OKC_SENSE || OKC_SENSE2)) {
'''
branch = '''#if defined(NP_DIST8) && NP_DIST8
#ifndef NP_DIST8_MAX
#define NP_DIST8_MAX 1024
#endif
    if (p.window && p.n_splits <= NP_DIST8_MAX && p.B * (p.Hkv >> 1) * p.n_splits <= 2048) {
      const int ep = S.sense;
      const unsigned long long want = ((unsigned long long)(unsigned)bp << 32) | (unsigned)(ep + 1);
      unsigned long long* flags = reinterpret_cast<unsigned long long*>(p.ws_cnt + 4096) + bp * p.n_splits;
      if (tid == 0) asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(flags + split_idx), "l"(want) : "memory");
      if (tid < 32) {
        for (int peer = tid; peer < nact; peer += 32) {
          unsigned long long value;
          SPIN_T0;
          do {
            asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(value) : "l"(flags + peer) : "memory");
            SPIN_CHECK;
          } while (value != want);
        }
        __syncwarp();
      }
      if (split_idx == 0 && tid == 0) {
        p.ws_cnt[8192 + bp] = 0;
        p.ws_cnt[12288 + bp] = 0;
        p.ws_cnt[24576 + bp] = ep + 1;
      }
    } else
#endif
'''
s = replace(src, anchor, branch + anchor)
write('dist8', with_original_plan(s, 'dist8', ('-DNP_DIST8=1',)))
write('dist8s', with_original_plan(s, 'dist8s', ('-DNP_DIST8=1', '-DNP_DIST8_MAX=16')))
print('generated dist8, dist8s; UNTESTED')
