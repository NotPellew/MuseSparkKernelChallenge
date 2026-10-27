"""Per-role split of an ncu report's source-page metrics for the wsk kernels (H200 session item P2 / P4).
Every SASS line is attributed to its CUDA source line (ncu --print-source cuda,sass; the kernels are built with
-lineinfo), the CUDA line to the enclosing device function of the regenerated wsk source (same text load_inline
compiled: cuda.cu = _wsk_source() + the pybind block), and every numeric column (warp-stall samples, instructions,
L2 sectors, ...) is summed per role: produce_w (weight TMA warp), produce_x (x cp.async warps), epilogue (EP warp 3),
task / consume (consumers), routing, other.
usage: python r20/ncu_roles.py <report.ncu-rep> <module.py> [kernel-regex (default wsk_gemm)] [--top N]"""
import csv, io, os, re, subprocess, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
rep, modf = sys.argv[1], sys.argv[2]
kre = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else "wsk_gemm"
top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 12
os.environ.setdefault("MOE_ARCH", "9.0")
import importlib.util
spec = importlib.util.spec_from_file_location("m", modf)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
src = (m._wsk_source() + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + m._WSK_PYBIND + "\n}\n").splitlines()
# function start lines (regenerated source) -> function name; primary roles own their code region, inlined helpers
# (mbar_wait, dequant13, ...) are attributed to the primary role of the nearest preceding SASS line (address order)
PRIMARY = {"wsk_produce_w": "produce_w", "wsk_produce_x": "produce_x", "wsk_epilogue": "epilogue", "wsk_task": "task",
           "wsk_consume": "consume", "build_routing": "routing", "wsk_gemm": "kernel_entry", "decode_task": None}
starts = []
for i, line in enumerate(src, 1):
    if re.match(r"(KDEV|__global__)\s", line):
        names = [n for n in re.findall(r"(\w+)\s*\(", line) if n != "__launch_bounds__"]
        if names:
            starts.append((i, names[0]))
def fn_of(ln):
    f = "?"
    for st, name in starts:
        if st <= ln:
            f = name
        else:
            break
    return f
out = subprocess.run(["ncu", "--import", rep, "--page", "source", "--csv", "--print-source", "cuda,sass",
                      "--kernel-name", "regex:" + kre], capture_output=True, text=True).stdout
blocks = out.split('"File Path"')
for blk in blocks[1:]:
    rows = list(csv.reader(io.StringIO('"File Path"' + blk)))
    fn = next((r[1] for r in rows if r and r[0] == "Function Name"), "?")
    hdr = next((r for r in rows if r and r[0] == "Line No"), None)
    if hdr is None:
        continue
    cols = hdr[4:]
    acc = defaultdict(lambda: defaultdict(float))
    cur = 0
    sass = []   # (address, cuda line, values)
    for r in rows:
        if not r or r[0] in ("File Path", "Function Name", "Line No"):
            continue
        if r[0]:
            try:
                cur = int(r[0])
            except ValueError:
                pass
            continue
        if len(r) < 4 or r[2] in ("-", "..."):
            continue
        try:
            addr = int(r[2], 16)
        except ValueError:
            continue
        sass.append((addr, cur, r[4:]))
    sass.sort()
    role = "kernel_entry"
    for addr, ln, vals in sass:
        f = fn_of(ln)
        if f in PRIMARY and PRIMARY[f] is not None:
            role = PRIMARY[f]
            sub = role
        else:
            sub = role + "/" + f   # inlined helper inside the current role's region
        for key in (role, sub) if sub != role else (role,):
            acc[key]["#sass"] += 1
            for c, v in zip(cols, vals):
                try:
                    acc[key][c] += float(v)
                except ValueError:
                    pass
    print(f"=== {fn[:150]}")
    tot = defaultdict(float)
    for ro in acc:
        if "/" in ro:
            continue
        for c, v in acc[ro].items():
            tot[c] += v
    want = os.environ.get("COLS")   # e.g. COLS="Warp Stall Sampling (All Samples),Instructions Executed"
    keys = [c for c in want.split(",") if c in tot] if want else \
        sorted((c for c in tot if c != "#sass" and tot[c] > 0), key=lambda c: -tot[c])[:top]
    print("role".ljust(14) + "#sass".rjust(7) + "".join(c[:22].rjust(24) for c in keys))
    for ro in sorted(acc, key=lambda x: (x.split("/")[0], "/" in x, -acc[x].get(keys[0], 0) if keys else 0)):
        if "/" in ro and not os.environ.get("SUBROLES"):
            continue
        print(ro.ljust(14) + f"{int(acc[ro]['#sass']):7d}" + "".join(
            (f"{acc[ro].get(c, 0):.0f} ({100 * acc[ro].get(c, 0) / tot[c]:.0f}%)").rjust(24) for c in keys))
