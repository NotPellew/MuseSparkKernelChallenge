"""Generate lab_cz2.py = lab_cz2_tmpl.py with czk.cu inlined (MEASUREMENT ONLY).  python dev/compress/gen_lab_cz2.py"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "czk.cu")).read()
assert '"""' not in src and not src.rstrip().endswith("\\")
tmpl = open(os.path.join(HERE, "lab_cz2_tmpl.py")).read()
assert tmpl.count("@@CZK_CU@@") == 1
open(os.path.join(HERE, "lab_cz2.py"), "w").write(tmpl.replace("@@CZK_CU@@", src))
print("wrote lab_cz2.py", len(src), "chars of CUDA")
