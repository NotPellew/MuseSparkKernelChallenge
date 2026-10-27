import collections
import os
import re

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/kimi_o10f_sass"
EXPECTED = {"ms": 15, "lsk_bnd": 11, "csl2": 12, "swv_mt": 14, "cz": 5}
LOAD = re.compile(r"\b(LDG(?:\.[A-Z0-9_:]+)*|LDGSTS(?:\.[A-Z0-9_:]+)*|LD\.E(?:\.[A-Z0-9_:]+)*)\b")


def functions(path):
    text = open(path).read()
    parts = re.split(r"\n\s*Function : (\S+)\n", text)
    out = {}
    for i in range(1, len(parts), 2):
        body = parts[i + 1]
        ins = re.findall(r"/\*[0-9a-f]{4,}\*/\s+(.*?)\s*;?\s*/\*", body)
        out[parts[i]] = ins
    return out


def ops(lines, pattern):
    return [i for i, line in enumerate(lines) if re.search(pattern, line)]


def loadops(lines):
    return [(i, m.group(1)) for i, line in enumerate(lines) if (m := LOAD.search(line))]


def summarize(name, lines):
    acq = ops(lines, "ACQBULK")
    loads = loadops(lines)
    boundary = acq[0] if acq else len(lines)
    pre = collections.Counter(op for i, op in loads if i < boundary)
    post_strong = sum("STRONG.GPU" in op for i, op in loads if i > boundary)
    red = ops(lines, "REDG")
    membar = ops(lines, "MEMBAR.ALL.GPU")
    return acq, loads, pre, post_strong, red, membar


def static_moe_load(op):
    return "NA.128" in op or ("CONSTANT" in op and ".128" not in op)


def check_moe(name, lines, arch):
    acq, loads, pre, post_strong, red, membar = summarize(name, lines)
    if "moe_combine" in name:
        if "ILb1E" in name:
            assert len(acq) == 1, (arch, name, acq)
            stores = ops(lines, r"\bSTG")
            assert any(i > acq[0] for i in stores), (arch, name, "missing reset")
            assert not any("STRONG.GPU" in op for i, op in loads if i < acq[0]), (arch, name, "hoisted combine load")
        else:
            assert not acq, (arch, name, acq)
        return
    assert "moe_gemm" in name
    dfl_k2 = "67127809" in name
    polls = [(i, op) for i, op in loads if "STRONG.GPU" in op and ".128" not in op]
    boundary = polls[0][0] if dfl_k2 else (acq[0] if acq else None)
    assert boundary is not None, (arch, name, "no wait/poll")
    early_bad = [(i, op) for i, op in loads if i < boundary and not static_moe_load(op)]
    assert not early_bad, (arch, name, "dependent load before acquire", early_bad[:8])
    if dfl_k2:
        assert ops(lines, "CCTL.IVALL"), (arch, name, "missing acquire invalidation")
        assert not any("LDGSTS.CONSTANT" in op for i, op in loads), (arch, name, "noncoherent inter cp.async")
    if "67110913" in name:
        assert acq and membar and red, (arch, name, "DFL release protocol missing", acq, membar, red)
        stores = ops(lines, r"\bSTG")
        for ri in red:
            prior_mb = [i for i in membar if i < ri]
            assert prior_mb and any(i < prior_mb[-1] for i in stores), (arch, name, "release not after stores/fence", ri)
            assert any(i < ri for i in acq), (arch, name, "release before PDL wait", ri)


def check_module(module, arch, funcs):
    assert len(funcs) == EXPECTED[module], (module, arch, len(funcs), list(funcs))
    for name, lines in funcs.items():
        assert not any("GLOBALTIMER" in x or "CLOCK64" in x for x in lines), (module, arch, name, "timing instruction")
        acq, loads, pre, post_strong, red, membar = summarize(name, lines)
        print(f"{arch} {module} {name[:102]} instr={len(lines)} acq={acq} pre={dict(pre)} "
              f"post_strong={post_strong} red={len(red)} membar={len(membar)}")
        if module == "ms":
            check_moe(name, lines, arch)
            continue
        if "wv9t" in name or "wv_merge" in name or "sl_merge" in name:
            assert len(acq) == 1, (arch, name, acq)
            assert not any("STRONG.GPU" in op for i, op in loads if i < acq[0]), (arch, name, "hoisted merge load")
            assert any("STRONG.GPU" in op for i, op in loads if i > acq[0]), (arch, name, "no nonhoistable partial load")
        if module == "cz":
            assert len(acq) == 1, (arch, name, acq)
            assert not [(i, op) for i, op in loads if i < acq[0]], (arch, name, "CZ load before wait")
            assert any(i > acq[0] and "CONSTANT" not in op for i, op in loads), (arch, name, "no coherent x load")
        if module == "lsk_bnd" and "lsk_kernel" in name:
            assert len(acq) == 2, (arch, name, acq)
            assert not [(i, op) for i, op in loads if i < acq[0]], (arch, name, "LSK load before first wait")
            between = [(i, op) for i, op in loads if acq[0] < i < acq[1]]
            assert all("CONSTANT" in op or "NA." in op for i, op in between), (arch, name, "x before mode-1 wait", between)
            assert any(i > acq[1] and "CONSTANT" not in op for i, op in loads), (arch, name, "no coherent x load")
        if module == "lsk_bnd" and "bnd" in name:
            assert len(acq) == 1, (arch, name, acq)
            assert not any("STRONG.GPU" in op for i, op in loads if i < acq[0]), (arch, name, "hoisted boundary load")
            assert any(i > acq[0] and "CONSTANT" not in op for i, op in loads), (arch, name, "no dependent boundary load")


all_funcs = {}
for module in EXPECTED:
    arches = ["sm_90a"] if module == "swv_mt" else ["sm_90", "sm_90a"]
    for arch in arches:
        path = os.path.join(ROOT, f"{module}.{arch}.sass")
        funcs = functions(path)
        check_module(module, arch, funcs)
        all_funcs[(module, arch)] = funcs
for module in ("ms", "lsk_bnd", "csl2", "cz"):
    a, b = all_funcs[(module, "sm_90")], all_funcs[(module, "sm_90a")]
    assert set(a) == set(b)
    different = [name for name in a if a[name] != b[name]]
    print("ARCH_COMPARE", module, "identical", len(a) - len(different), "different", len(different))
    assert not different, (module, different)
print("SASS_AUDIT_OK", sum(len(v) for v in all_funcs.values()), "kernel/architecture bodies")
