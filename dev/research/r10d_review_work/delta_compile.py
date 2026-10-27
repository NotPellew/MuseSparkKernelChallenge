import ast
import difflib
import hashlib
import json
import os
import subprocess

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
WORK = os.path.join(ROOT, "dev/research/r10d_review_work")
C = os.path.join(ROOT, "dev/r10/cand_r10_c.py")
D = os.path.join(ROOT, "dev/r10/cand_r10_d.py")
BOARD = os.path.join(ROOT, "dev/cz7/cand_cz7_f3.py")
NVCC = "/usr/local/cuda-13.4/bin/nvcc"
CUOBJDUMP = "/usr/local/cuda-13.4/bin/cuobjdump"


def read(path):
    with open(path, "rb") as f:
        return f.read()


def final_table(path, name):
    tree = ast.parse(read(path).decode(), filename=path)
    values = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            values.append(ast.literal_eval(node.value))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            if node.value is not None:
                values.append(ast.literal_eval(node.value))
    assert values
    return values[-1]


def source_assignments(path):
    tree = ast.parse(read(path).decode(), filename=path)
    result = {}
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
            value = node.value
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name) and (target.id.endswith(("_SRC", "_CPP", "_DECL")) or "CUDA" in target.id):
                try:
                    val = ast.literal_eval(value)
                except Exception:
                    continue
                if isinstance(val, str):
                    result[target.id] = val
    return result


cb, db = read(C), read(D)
cs, ds = cb.decode(), db.decode()
assert hashlib.md5(cb).hexdigest() == "ded9848d99c32f427bbe23f660283c27"
assert hashlib.md5(db).hexdigest() == "f74a4c3d1d069750dafb74bcd6de4be0"
cl, dl = cs.splitlines(), ds.splitlines()
ops = [op for op in difflib.SequenceMatcher(None, cl, dl, autojunk=False).get_opcodes() if op[0] != "equal"]
diff_text = "\n".join(difflib.unified_diff(cl, dl, fromfile=C, tofile=D, lineterm="")) + "\n"
with open(os.path.join(WORK, "r10c_to_r10d.diff"), "w") as f:
    f.write(diff_text)
assert diff_text.count("@@ -") == 2, diff_text
changed_c = [cl[a:b] for tag, a, b, c, d in ops]
changed_d = [dl[c:d] for tag, a, b, c, d in ops]
assert changed_c[0] == ["constexpr int RECW = 160; // int32 per record: col | row_local << 16 [64], fp32 value bits [64], CSR row starts [17] + pad"]
assert changed_d[0] == ["constexpr int RECW = 160; // int32 per record: col | row_local << 16 [64], BF16 bit pattern in the low 16 bits [64], CSR row starts [17] + pad"]
assert len(changed_c[1]) == len(changed_d[1]) == 1
assert changed_c[1][0].startswith("# ======== appended: r10 FROZEN tables (r10_a lzk entries")
assert changed_d[1][0].startswith("# ======== appended: r10 FROZEN tables (r10_d = r10_c lzk entries")
expected_added = {
    "    ('pooler', 1): ('lskc', (132, 2, 1, 0)),",
    "    ('pooler', 8): ('lskc', (102, 2, 1, 0)),",
    "    ('pooler', 16): ('lskc', (138, 2, 1, 0)),",
    "    ('pooler', 32): ('lskc', (108, 2, 0, 0)),",
    "    ('qkv_gate', 1): ('lskc', (132, 3, 0, 0)),",
    "    ('qkv_gate', 8): ('lskc', (132, 3, 0, 0)),",
    "    ('unpooler', 16): ('lskc', (104, 1, 1, 0)),",
}
added = changed_d[2] + changed_d[3]
assert not changed_c[2] and not changed_c[3] and set(added) == expected_added and len(added) == 7

sources_c, sources_d = source_assignments(C), source_assignments(D)
assert sources_c.keys() == sources_d.keys()
source_diffs = {k: {"c_sha256": hashlib.sha256(sources_c[k].encode()).hexdigest(),
                    "d_sha256": hashlib.sha256(sources_d[k].encode()).hexdigest()}
                for k in sources_c if sources_c[k] != sources_d[k]}
assert set(source_diffs) == {"_LZK_SRC"}, source_diffs
old_comment = "fp32 value bits [64]"
new_comment = "BF16 bit pattern in the low 16 bits [64]"
assert sources_c["_LZK_SRC"].count(old_comment) == 1
assert sources_d["_LZK_SRC"].replace(new_comment, old_comment) == sources_c["_LZK_SRC"]
assert final_table(D, "LSKC_TABLE") == final_table(BOARD, "LSKC_TABLE")
assert final_table(D, "LZK_TABLE") == final_table(C, "LZK_TABLE")

results = {
    "c_md5": hashlib.md5(cb).hexdigest(),
    "d_md5": hashlib.md5(db).hexdigest(),
    "c_sha256": hashlib.sha256(cb).hexdigest(),
    "d_sha256": hashlib.sha256(db).hexdigest(),
    "unified_diff_hunks": diff_text.count("@@ -"),
    "diff_opcodes": [{"tag": tag, "c_lines": [a + 1, b], "d_lines": [c + 1, d]} for tag, a, b, c, d in ops],
    "source_assignments": sorted(sources_c),
    "source_differences": source_diffs,
    "lskc_table_equals_board": True,
    "lzk_table_equals_c": True,
    "compiles": [],
}
print(json.dumps({k: v for k, v in results.items() if k != "compiles"}, indent=2), flush=True)

for label, source in (("c", sources_c["_LZK_SRC"]), ("d", sources_d["_LZK_SRC"])):
    directory = os.path.join(WORK, "compile", label)
    os.makedirs(directory, exist_ok=True)
    cu = os.path.join(directory, "lzk.cu")
    cubin = os.path.join(directory, "lzk_sm90a.cubin")
    sass_path = cubin + ".sass"
    with open(cu, "w") as f:
        f.write(source)
    cmd = [NVCC, "-std=c++17", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "-cubin", cu, "-o", cubin]
    subprocess.run(cmd, check=True)
    sass = subprocess.run([CUOBJDUMP, "-sass", cubin], check=True, text=True, stdout=subprocess.PIPE).stdout
    with open(sass_path, "w") as f:
        f.write(sass)
    row = {"label": label, "cubin_bytes": os.path.getsize(cubin),
           "cubin_sha256": hashlib.sha256(read(cubin)).hexdigest(),
           "sass_sha256": hashlib.sha256(read(sass_path)).hexdigest()}
    results["compiles"].append(row)
    print("SM90A_COMPILE", json.dumps(row), flush=True)

cc, dd = results["compiles"]
results["cubin_byte_identical"] = read(os.path.join(WORK, "compile/c/lzk_sm90a.cubin")) == read(os.path.join(WORK, "compile/d/lzk_sm90a.cubin"))
results["sass_byte_identical"] = read(os.path.join(WORK, "compile/c/lzk_sm90a.cubin.sass")) == read(os.path.join(WORK, "compile/d/lzk_sm90a.cubin.sass"))
assert results["cubin_byte_identical"] and results["sass_byte_identical"]
with open(os.path.join(WORK, "delta_compile_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("DELTA_COMPILE ALL OK: 2 unified hunks covering the 3 reported change areas; only RECW comment differs in CUDA/C++; sm_90a cubin and SASS byte-identical", flush=True)
