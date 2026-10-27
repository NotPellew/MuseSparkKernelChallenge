"""o9j: prepare-time guard for a compressed twin made by make_cz9.py from an o9j-patched file (in place). Replaces
o9i's fixed PREP_CZ_BUDGET_S = 250 s test: the cz build + checks + second warm-up are optional work, admitted by the
same rule as every other (_admit: elapsed + (cz est + one warm-up) x factor <= PREP_DEADLINE_S); the second
warm-up's buckets are each admitted against PREP_FAILSAFE_S inside _warm_plans (else: board route, i.e. plain).
usage: python cz_guard_o9j.py <cand_*_cz_frozen.py>"""
import sys

p = sys.argv[1]
s = open(p).read()
assert "def _admit(" in s and "PREP_DEADLINE_S" in s, "not an o9j-patched base (run make_o9j.py first)"
old = '''def prepare(weights):  # noqa: F811
    state = _prepare_plain(weights)
    if not CZ_ENABLE or torch.cuda.get_device_capability(state["qkv_gate"].device)[0] < 9:
        return state
'''
new = '''def prepare(weights):  # noqa: F811
    state = _prepare_plain(weights)
    if not CZ_ENABLE or torch.cuda.get_device_capability(state["qkv_gate"].device)[0] < 9:
        return state
    # o9j: cz build + checks + second warm-up = optional work, admitted like every other (PREP_DEADLINE_S)
    if not _admit("cz", extra=len(BUCKETS) * _best("warm")):
        print("[cz] skipped (prepare budget); plain plans kept", flush=True)
        return state
'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
old_end = '''        state["plans"] = plans0
        state["cz"] = None
    return state
'''
new_end = '''        state["plans"] = plans0
        state["cz"] = None
    print(f"[budget] prepare (cz) done at {_bt():.1f}s", flush=True)
    return state
'''
assert s.count(old_end) == 1 and s.endswith(old_end), s.count(old_end)
s = s.replace(old_end, new_end)
open(p, "w").write(s)
print("patched", p)
