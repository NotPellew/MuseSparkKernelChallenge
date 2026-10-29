"""LAB ONLY: stack8d (3f6bb41c) with O1 forced ON / OFF after prepare's O1 check (Python only; same builds as stack8d).
The force is applied before the [path] line, so every log states the path it ran. usage: python3 make_force.py"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
s0 = (HERE.parent / "cand_stack8d.py").read_text()
if hashlib.md5(s0.encode()).hexdigest() != "3f6bb41ccca03bc9324a3ca53525478d":
    sys.exit("cand_stack8d.py is not the expected base")
OLD = """        _np_o1_check(st)    # NotPellew o1
        _np_ph("o1 check")
"""
assert s0.count(OLD) == 1
for name, val in (("s8d_o1on.py", "True"), ("s8d_o1off.py", "False")):
    t = s0.replace(OLD, OLD + f"""    st["o1_ok"] = {val} and st.get("np_rr_ok", False)   # LAB: O1 forced {'ON' if val == 'True' else 'OFF'} (stack/repro/make_force.py)
    print("[o1] LAB force: O1 {'ON' if val == 'True' else 'OFF'} (after the check)", flush=True)
""")
    t = f"# LAB ONLY: stack8d with O1 forced {'ON' if val == 'True' else 'OFF'} (stack/repro/make_force.py); never submit\n" + t
    (HERE / name).write_text(t)
    print(name, hashlib.md5(t.encode()).hexdigest())
