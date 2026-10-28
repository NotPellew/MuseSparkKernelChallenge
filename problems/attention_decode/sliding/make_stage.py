#!/usr/bin/env python3
"""Ring-depth controls with the original split/occupancy plan; UNTESTED."""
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


write('st4', with_original_plan(src, 'st4', ('-DOKC_STN=4',)))
write('st6', with_original_plan(src, 'st6', ('-DOKC_STN=6',)))
print('generated st4, st6; UNTESTED')
