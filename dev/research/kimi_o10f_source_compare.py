import ast
import difflib
import hashlib
import os

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
P = os.path.join(ROOT, "problems/decode_layer/cand_o10f_frozen.py")
Z = os.path.join(ROOT, "problems/decode_layer/cand_o10f_cz_frozen.py")
A = os.path.join(ROOT, "problems/attention_decode/cand_r10_frozen_e.py")
M = os.path.join(ROOT, "problems/moe_w4a16/cand_r17_fe.py")
MS = os.path.join(ROOT, "problems/decode_layer/o10/ms_snapshot_r17fe.py")
B = os.path.join(ROOT, "dev/cz7/cand_cz7_f3.py")


def text(path):
    with open(path, "rb") as f:
        return f.read().decode()


def constants(path):
    out = {}
    for node in ast.parse(text(path)).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    return out


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def compare(label, a, b, show=False):
    same = a == b
    print(f"{'IDENTICAL' if same else 'DIFF'} {label} len={len(a)}/{len(b)} sha256={digest(a)}/{digest(b)}")
    if not same and show:
        for line in difflib.unified_diff(b.splitlines(), a.splitlines(), fromfile="reviewed", tofile="o10f", n=3):
            print(line)
    return same


p, z, a, m, b = map(constants, (P, Z, A, M, B))
for path in (P, Z):
    raw = open(path, "rb").read()
    print("IDENTITY", os.path.basename(path), hashlib.md5(raw).hexdigest(), hashlib.sha256(raw).hexdigest())
assert hashlib.sha256(text(MS).encode()).hexdigest() == hashlib.sha256(text(M).encode()).hexdigest()

for name in ("_C1_CU", "_C1_DECL", "_SL_CU", "_SL_DECL", "_WV8_CU", "_WV8_DECL", "_WV9_CU", "_WV9_DECL", "_MT_CU", "_MT_DECL"):
    compare("attention " + name, p[name], a[name], show=name in ("_WV8_CU", "_WV9_CU"))

expected = m["CUDA_SRC"]
expected = expected.replace(
    "  const float* nw;           // SSQ epilogue: (1 + post_norm_w) fp32 [HD]\n",
    "  const __nv_bfloat16* nw;   // SSQ epilogue: post_norm_w as given (bf16 [HD]); 1 + w formed in FP32\n")
expected = expected.replace(
    "          const float z0 = acc[b][n][h] * gs * __ldg(a.nw + row);\n"
    "          const float z1 = acc[b][n][2 + h] * gs * __ldg(a.nw + row + 8);\n",
    "          const float z0 = acc[b][n][h] * gs * (1.f + __bfloat162float(a.nw[row]));\n"
    "          const float z1 = acc[b][n][2 + h] * gs * (1.f + __bfloat162float(a.nw[row + 8]));\n")
compare("MoE CUDA after documented dead-mega BF16 edit", p["_ms_CUDA_SRC"], expected)
compare("MoE CUDA raw", p["_ms_CUDA_SRC"], m["CUDA_SRC"], show=True)
expected_host = m["HOST_TMPL"].replace(
    "  a.nw = nw.data_ptr<float>();\n",
    "  TORCH_CHECK(nw.scalar_type() == at::kBFloat16, \"mega: post_expert_norm must be bf16\");\n"
    "  a.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());\n")
compare("MoE HOST_TMPL after documented dead-mega BF16 edit", p["_ms_HOST_TMPL"], expected_host)
compare("MoE PYBIND", p["_ms_PYBIND"], m["PYBIND"])
for bucket in (1, 8, 16, 32, 128, 256):
    dc = p["_ms_DEFAULTS"][bucket]
    mc = m["DEFAULTS"][bucket]
    if bucket == 16:
        assert dc[:4] == mc[:4] and dc[4] == 1 and mc[4] == 163 and dc[5:] == mc[5:]
        print("MoE table 16: only LAB13 pdl 163 -> 1 (DF off)")
    else:
        assert dc == mc, (bucket, dc, mc)
        print("MoE table", bucket, "IDENTICAL")
assert set(m["DEFAULTS"]) - set(p["_ms_DEFAULTS"]) == {512, 1024}

compare("cz CUDA vs reviewed cz7 final _LSK_SRC", z["_CZ_SRC"], b["_LSK_SRC"], show=True)
for name in ("_ms_CUDA_SRC", "_C1_CU", "_SL_CU", "_SL2_CU", "_WV8_CU", "_WV9_CU", "_MT_CU", "_LSK_SRC"):
    assert p[name] == z[name], name
print("PLAIN/CZ all attention, MoE, LSK source strings IDENTICAL")

pa = ast.parse(text(P))
za = ast.parse(text(Z))
def topmap(tree, source):
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            key = (type(node).__name__, node.name)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = ("Assign", node.targets[0].id)
        else:
            continue
        out[key] = ast.get_source_segment(source, node)
    return out
pm, zm = topmap(pa, text(P)), topmap(za, text(Z))
changed = []
for key in sorted(set(pm) & set(zm)):
    if pm[key] != zm[key]:
        changed.append(key)
print("PLAIN/CZ changed shared top-level definitions:", changed)
print("PLAIN/CZ appended top-level definitions:", sorted(set(zm) - set(pm)))
assert set(changed) == {("FunctionDef", "_no_lsk"), ("FunctionDef", "_gemm"), ("FunctionDef", "_shrink_stages"),
                        ("FunctionDef", "_fmt_choice"), ("FunctionDef", "prepare")}
print("SOURCE_COMPARE_OK")
