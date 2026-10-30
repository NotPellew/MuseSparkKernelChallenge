"""LAB ONLY: stack8d (3f6bb41c) with O1 forced ON / OFF after prepare's O1 check (Python only; same builds as stack8d).
The force is applied before the [path] line, so every log states the path it ran. usage: python3 make_force.py"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
KEY = sys.argv[1] if len(sys.argv) > 1 else "s8d"   # s8d (cand_stack8d.py) | s8e (cand_stack8e.py) | s9 (stack9/cand_stack9.py)
BASES = {"s8d": ("cand_stack8d.py", "1c73881733467fb67222300e3d266b92", "stack8d"),
         "s8e": ("cand_stack8e.py", "1acd1667777969a6a83fdeacf06f8ebe", "stack8e"),
         "s9": ("stack9/cand_stack9.py", "79af7d41074e2750aeb8953ae4823312", "stack9"),
         "s10": ("stack10/cand_stack10.py", "1c7a451ee56156b7d8ca58f37b3cdf97", "stack10")}
s0 = (HERE.parent / BASES[KEY][0]).read_text()
if hashlib.md5(s0.encode()).hexdigest() != BASES[KEY][1]:
    sys.exit(f"{BASES[KEY][0]} is not the expected base")
OLD = """        _np_o1_check(st)    # NotPellew o1
        _np_ph("o1 check")
"""
assert s0.count(OLD) == 1
for name, val in ((f"{KEY}_o1on.py", "True"), (f"{KEY}_o1off.py", "False")):
    t = s0.replace(OLD, OLD + f"""    st["o1_ok"] = {val} and st.get("np_rr_ok", False)   # LAB: O1 forced {'ON' if val == 'True' else 'OFF'} (stack/repro/make_force.py)
    print("[o1] LAB force: O1 {'ON' if val == 'True' else 'OFF'} (after the check)", flush=True)
""")
    t = f"# LAB ONLY: {BASES[KEY][2]} with O1 forced {'ON' if val == 'True' else 'OFF'} (stack/repro/make_force.py); never submit\n" + t
    (HERE / name).write_text(t)
    print(name, hashlib.md5(t.encode()).hexdigest())
