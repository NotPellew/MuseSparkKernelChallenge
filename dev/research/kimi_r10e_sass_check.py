import ast
import hashlib
import os
import re

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
AD = os.path.join(ROOT, "problems", "attention_decode")
RESEARCH = os.path.join(ROOT, "dev", "research")


def source_constants(path):
    result = {}
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.endswith("_CU") or name.endswith("_DECL"):
                try:
                    result[name] = ast.literal_eval(node.value)
                except Exception:
                    pass
    return result


e_path = os.path.join(AD, "cand_r10_frozen_e.py")
e = source_constants(e_path)
r9 = source_constants(os.path.join(AD, "cand_r9_frozen_b.py"))
d = source_constants(os.path.join(AD, "cand_r10_frozen_d.py"))
for name in ("_C1_CU", "_SL_CU", "_WV_CU", "_WV8_CU"):
    assert e[name] == r9[name], name
for name in ("_C1_CU", "_SL_CU", "_WV_CU", "_WV8_CU", "_WV9_CU"):
    assert e[name] == d[name], name
with open(os.path.join(AD, "r10", "merge_t.cu")) as f:
    merge_source = f.read()
assert e["_MT_CU"] == merge_source
with open(os.path.join(AD, "r10", "pre_r.py")) as f:
    pre_source = f.read()
with open(e_path) as f:
    frozen_text = f.read()
assert pre_source in frozen_text
print("ALL OK source provenance: r9 sources preserved, r10d CUDA byte-identical, merge_t.cu and pre_r.py exact")
print("merge_t.cu sha256", hashlib.sha256(merge_source.encode()).hexdigest())


def functions(path):
    text = open(path).read()
    matches = list(re.finditer(r"\t\tFunction : (\S+)\n", text))
    return {m.group(1): text[m.start():matches[i + 1].start() if i + 1 < len(matches) else len(text)]
            for i, m in enumerate(matches)}


base = os.path.join(RESEARCH, "kimi_r10e_sass")
combined = functions(os.path.join(base, "comb_m2.sass"))
separate = functions(os.path.join(base, "sep_wv9.sass"))
main_names = [name for name in separate if "wv9_kernel" in name]
assert len(main_names) == 3, main_names
for name in main_names:
    assert name in combined, name
    assert combined[name] == separate[name], name
print("ALL OK combined M2 vs separate WV9: 3/3 main-kernel SASS bodies byte-identical")

for name in sorted(n for n in combined if "wv9t" in n):
    body = combined[name]
    lines = [line for line in body.splitlines() if re.search(r"/\*[0-9a-f]{4}\*/", line)]
    waits = [i for i, line in enumerate(lines) if "ACQBULK" in line]
    assert len(waits) == 1, (name, waits)
    wait = waits[0]
    pre = [line.strip() for line in lines[:wait] if "LDG" in line]
    post = [line.strip() for line in lines[wait + 1:] if "LDG" in line and "STRONG.GPU" in line]
    assert post, name
    assert not any("STRONG.GPU" in line for line in pre), (name, pre)
    print(name)
    print("  pre-ACQBULK global loads:", len(pre))
    for line in pre:
        print("   ", line.split("*/", 1)[1].strip(), "|", re.search(r"/\*[0-9a-f]{4}\*/", line).group(0))
    print("  first post-wait strong load:", post[0].split("*/", 1)[1].strip(), "|",
          re.search(r"/\*[0-9a-f]{4}\*/", post[0]).group(0), "| strong loads", len(post))

resources = open(os.path.join(base, "comb_m2.res")).read()
for name, regs in (("merge_tILi16", 80), ("merge_tILi8", 48), ("merge_tILi4", 28), ("merge_tuILi8", 64)):
    match = re.search(r"Function (\S*" + name + r"\S*):\n\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)", resources)
    assert match, name
    assert int(match.group(2)) == regs and int(match.group(3)) == 0 and int(match.group(4)) == 0, match.groups()
    print("resources", match.group(1), "REG", match.group(2), "STACK", match.group(3), "LOCAL", match.group(4))
print("ALL OK PDL SASS and resource checks")
