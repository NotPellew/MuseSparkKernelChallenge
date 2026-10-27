"""o9i: prepare-time guard for a compressed twin made by make_cz9.py (in place). The cz build + checks + second
warm-up (~30 s on the judge) run only if the plain prepare finished below PREP_CZ_BUDGET_S, so prepare stays under the
judge's 300 s limit; otherwise the plain plans are kept (as on any cz failure).
usage: python cz_guard_o9i.py <cand_*_cz_frozen.py>"""
import sys

p = sys.argv[1]
s = open(p).read()
old = '''def prepare(weights):  # noqa: F811
    state = _prepare_plain(weights)
    if not CZ_ENABLE or torch.cuda.get_device_capability(state["qkv_gate"].device)[0] < 9:
        return state
'''
new = '''PREP_CZ_BUDGET_S = 250.0  # o9i: cz build + checks + warm-up (~30 s) must fit under the judge's 300 s prepare limit


def prepare(weights):  # noqa: F811
    state = _prepare_plain(weights)
    if not CZ_ENABLE or torch.cuda.get_device_capability(state["qkv_gate"].device)[0] < 9:
        return state
    if time.time() - _PREP_T0[0] > PREP_CZ_BUDGET_S:
        print(f"[cz] skipped at {time.time() - _PREP_T0[0]:.0f}s (budget {PREP_CZ_BUDGET_S:.0f}s); plain plans kept",
              flush=True)
        return state
'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
open(p, "w").write(s)
print("patched", p)
