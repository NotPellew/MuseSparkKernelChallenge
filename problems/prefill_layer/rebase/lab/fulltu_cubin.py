#!/usr/bin/env python3
"""Whole-TU cubin diff: prefill base vs hard2b, judge nvcc, via load_inline.

Compiles the same translation unit prepare() compiles: _CUDA_SRC + GLUE, both
fast_scales values, with the candidate's own _build() flags. Extracts every
device function's SASS bytes and the ELF .text / .nv.constant / .nv.shared
sections. Does not call prepare() or kernel_fn(), and does not launch a
candidate kernel.

Writes problems/prefill_layer/rebase/sass13/fulltu_report.txt. Refuses to
write that report unless nvcc is release 13.0. --self-test only checks the
ELF parser against a local cubin and does not write the report.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REBASE = ROOT / "problems" / "prefill_layer" / "rebase"
BASE_PY = REBASE / "cand_vj_base.py"
H2B_PY = REBASE / "cand_vj_hard2b.py"
OUT = REBASE / "sass13"
WORK = Path("/tmp/pf_fulltu_work")
FUN_RE = re.compile(r"(_Z[A-Za-z0-9_]+)\.sm_([0-9a-z]+)\.elf\.bin$")

SHAPES = (
    ("b1_slide_753", 1, 753, True),
    ("b1_full_753", 1, 753, False),
    ("b4_slide_753", 4, 753, True),
    ("b4_full_753", 4, 753, False),
    ("b1_full_16384_c0", 1, 16384, False),
    ("b1_slide_16384", 1, 16384, True),
    ("b1_full_16384_c32", 1, 16384, False),
    ("b1_full_16384_c64", 1, 16384, False),
)
ATTN_LAUNCH = {
    8: "attn_fwd_kernel<3, 0, false>",
    43: "attn_fwd_kernel<3, 0, false, true, false, true>",
}
HOST_FNS = (
    "prepare", "_build", "_build_lt", "kernel_fn", "_moe_forward",
    "_attn_custom", "_attn_variant", "_attn_class", "_tune_lt", "_attn_prep_old",
)


def sha1_16(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def md5_bytes(blob: bytes) -> str:
    return hashlib.md5(blob).hexdigest()


def run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def elf_sections(blob: bytes) -> list[dict]:
    """ELF64 LE section headers. CUDA cubins are this form."""
    if blob[:4] != b"\x7fELF" or blob[4] != 2 or blob[5] != 1:
        raise SystemExit("cubin is not ELF64 little-endian")
    e_shoff = struct.unpack_from("<Q", blob, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", blob, 58)
    if e_shentsize < 64 or e_shoff == 0 or e_shnum == 0:
        raise SystemExit(f"cubin section headers unusable entsize={e_shentsize} num={e_shnum}")
    # 64-bit shdr: name u32, type u32, flags u64, addr u64, offset u64, size u64
    str_off = e_shoff + e_shstrndx * e_shentsize
    _name, _typ, _flags, _addr, str_offset, str_size = struct.unpack_from("<IIQQQQ", blob, str_off)
    names = blob[str_offset:str_offset + str_size]
    out = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", blob, off)
        end = names.find(b"\0", sh_name)
        name = names[sh_name:end].decode("ascii", "replace")
        data = blob[sh_offset:sh_offset + sh_size] if sh_type != 8 else b""  # NOBITS
        out.append({
            "name": name,
            "type": sh_type,
            "size": sh_size,
            "md5": md5_bytes(data) if sh_type != 8 else "",
        })
    return out


def interesting(name: str) -> str:
    if name.startswith(".text"):
        return "text"
    if name.startswith(".nv.constant"):
        return "constant"
    if name.startswith(".nv.shared"):
        return "shared"
    return ""


def self_test() -> int:
    cubin = Path("/tmp/sass_ord/pf_base/k.cubin")
    if not cubin.is_file():
        raise SystemExit(f"self-test cubin missing: {cubin}")
    sections = elf_sections(cubin.read_bytes())
    text = [s for s in sections if s["name"].startswith(".text.")]
    if len(text) != 1 or text[0]["size"] != 76544:
        raise SystemExit(f"self-test text sections unexpected: {[(s['name'], s['size']) for s in text]}")
    dest = Path("/tmp/pf_fulltu_selftest")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir()
    proc = run(["cuobjdump", "-xtext", "all", str(cubin)], cwd=dest)
    if proc.returncode != 0:
        raise SystemExit(proc.stdout)
    blobs = list(dest.glob("*.elf.bin"))
    if len(blobs) != 1:
        raise SystemExit(f"self-test xtext count {len(blobs)}")
    if md5_bytes(blobs[0].read_bytes()) != text[0]["md5"]:
        raise SystemExit("self-test: .text md5 != cuobjdump -xtext md5")
    print("SELF_TEST_OK", text[0]["name"], text[0]["size"], text[0]["md5"])
    return 0


def nvcc_identity() -> str:
    nvcc = os.environ.get("CUDA_HOME", "/usr/local/cuda") + "/bin/nvcc"
    if not os.path.isfile(nvcc):
        nvcc = shutil.which("nvcc") or ""
    if not nvcc:
        raise SystemExit("nvcc not found")
    proc = run([nvcc, "--version"])
    if "release 13.0" not in proc.stdout:
        raise SystemExit(f"refusing to write a 13.0 report from this compiler:\n{proc.stdout}")
    return proc.stdout.strip().replace("\n", " | ")


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def patch_verbose() -> None:
    import torch.utils.cpp_extension as ce
    orig = ce.load_inline

    def wrapped(name, *args, **kwargs):
        kwargs["verbose"] = True
        print(f"LOAD_INLINE_BEGIN {name}", flush=True)
        mod = orig(name, *args, **kwargs)
        print(f"LOAD_INLINE_END {name} file={getattr(mod, '__file__', '')}", flush=True)
        return mod

    ce.load_inline = wrapped


def ext_name(mod, fast: bool, arch: str) -> str:
    src = ("" if fast else "#define MOE_FAST_SCALE 0\n") + mod._CUDA_SRC + mod.GLUE
    return "okc_prefill_moe_" + sha1_16(src + mod.CPP + arch)


def lt_name(mod) -> str:
    return "okc_prefill_lt_" + sha1_16(mod.LT_GLUE + mod.LT_CPP)


def cuda_diff(a: str, b: str) -> str:
    lines = []
    sm = difflib.SequenceMatcher(a=a.splitlines(), b=b.splitlines(), autojunk=False)
    n = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        n += 1
        lines.append(f"CUDA {tag} base[{i1 + 1}:{i2}] hard2b[{j1 + 1}:{j2}]")
        for line in a.splitlines()[i1:i2][:30]:
            lines.append("- " + line[:220])
        for line in b.splitlines()[j1:j2][:30]:
            lines.append("+ " + line[:220])
    lines.append(f"CUDA_HUNKS {n}")
    return "\n".join(lines)


def host_fn_diff(base, h2b) -> tuple[bool, str]:
    import inspect
    lines = []
    same = True
    for name in HOST_FNS:
        sa = inspect.getsource(getattr(base, name))
        sb = inspect.getsource(getattr(h2b, name))
        if sa != sb:
            same = False
            lines.append(f"HOST_FN_DIFF {name}")
            lines.extend(difflib.unified_diff(sa.splitlines(), sb.splitlines(), lineterm="", n=2))
        else:
            lines.append(f"HOST_FN_SAME {name}")
    return same, "\n".join(lines)


def dispatch_table(mod) -> str:
    lines = ["SCORED_DISPATCH (from this module's constants; T = batch * q_len)"]
    lines.append(
        f"constants FINE_MIN_T={mod.FINE_MIN_T} MOE_LARGE_T={mod.MOE_LARGE_T} "
        f"MODE_SMALL={mod.MOE_MODE_SMALL} MODE_LARGE={mod.MOE_MODE_LARGE} "
        f"GATHER_PLAN={mod.GATHER_PLAN} CIT={mod.CIT} QK_PREP_CUDA={mod.QK_PREP_CUDA} "
        f"BND_RC_MIN_T={mod.BND_RC_MIN_T} BND_RECOMPUTE={mod.BND_RECOMPUTE} "
        f"BND_CUDA_MIN={mod.BND_CUDA_MIN} ATTN_SK={mod.ATTN_SK} ATTN_FIXED={mod.ATTN_FIXED} "
        f"PREP_SPLIT={mod.PREP_SPLIT} PREP_SPLIT_MAX_T={mod.PREP_SPLIT_MAX_T} "
        f"ROUTER_SERIAL_MAX={mod.ROUTER_SERIAL_MAX} ROUTER_SERIAL_MIN={mod.ROUTER_SERIAL_MIN} "
        f"SKINNY_TEST={mod.SKINNY_TEST} moe_flags_in_prepare=0"
    )
    for name, batch, q_len, sliding in SHAPES:
        T = batch * q_len
        fine = 1 if (mod.FINE_MIN_T and T >= mod.FINE_MIN_T) else 0
        large = T >= mod.MOE_LARGE_T
        mode = mod.MOE_MODE_LARGE if large else mod.MOE_MODE_SMALL
        rc = T >= mod.BND_CUDA_MIN and mod.BND_RECOMPUTE and T >= mod.BND_RC_MIN_T
        if rc:
            boundary = "boundary_rc"
        elif T >= mod.BND_CUDA_MIN:
            boundary = "boundary"
        else:
            boundary = "triton_boundary"
        if sliding:
            kind = "slide"
        elif T > 4096:
            kind = "full_long"
        elif batch > 1:
            kind = "full_batch"
        else:
            kind = "full_short"
        variant = mod.ATTN_FIXED[kind]
        split = T <= mod.PREP_SPLIT_MAX_T and mod.PREP_SPLIT.get("slide" if sliding else "full", False)
        serial = T <= mod.ROUTER_SERIAL_MAX or T >= mod.ROUTER_SERIAL_MIN
        lines.append(
            f"  {name} T={T} class={kind} attn={variant} {ATTN_LAUNCH.get(variant, '?')} "
            f"sk={mod.ATTN_SK[kind]} prep_split={split} qk={'cuda' if mod.QK_PREP_CUDA else 'triton'} "
            f"gather={'plan' if mod.GATHER_PLAN else 'separate'} moe={mode}<{fine}> "
            f"boundary={boundary} router_serial={serial} cit={mod.CIT}"
        )
    lines.append("attn_fwd_sk is off: ATTN_SK is 0 for every class. nsplit>1 still uses attn_combine.")
    return "\n".join(lines)


def fast_scales_decision() -> str:
    sys.path.insert(0, str(ROOT / "problems" / "prefill_layer"))
    import reference  # noqa: E402
    import torch
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    flags = []
    for key in ("w13_sf", "w2_sf"):
        raw = weights[key].view(torch.uint8)
        ok = bool(((raw >= 0x08) & (raw <= 0x7E)).all())
        flags.append(f"{key} numel={raw.numel()} min={int(raw.min())} max={int(raw.max())} fast_ok={ok}")
    fast = all("fast_ok=True" in row for row in flags)
    del weights
    torch.cuda.empty_cache()
    return "FAST_SCALES " + ("True" if fast else "False") + "\n  " + "\n  ".join(flags)


def ninja_nvcc(so: Path) -> str:
    hits = list(so.resolve().parent.rglob("build.ninja"))
    if not hits:
        return "build.ninja missing"
    text = hits[0].read_text(encoding="utf-8", errors="replace")
    kept = [ln.strip() for ln in text.splitlines() if "nvcc" in ln or "gencode" in ln or "MOE_FAST" in ln]
    body = "\n".join(kept)
    return body[:12000]


def extract_kernels(cubin: Path, dest: Path) -> dict:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    proc = run(["cuobjdump", "-xtext", "all", str(cubin)], cwd=dest)
    if proc.returncode != 0:
        raise SystemExit(f"cuobjdump -xtext failed for {cubin}:\n{proc.stdout[-2000:]}")
    kernels = {}
    for path in dest.glob("*.elf.bin"):
        m = FUN_RE.search(path.name)
        if not m:
            raise SystemExit(f"unexpected text extract name {path.name}")
        blob = path.read_bytes()
        kernels[m.group(1)] = {"sm": m.group(2), "md5": md5_bytes(blob), "bytes": len(blob)}
    usage = run(["cuobjdump", "-res-usage", str(cubin)])
    sections = elf_sections(cubin.read_bytes())
    grouped = {"text": {}, "constant": {}, "shared": {}}
    for sec in sections:
        kind = interesting(sec["name"])
        if kind:
            grouped[kind][sec["name"]] = {"md5": sec["md5"], "size": sec["size"]}
    return {
        "cubin_md5": md5_bytes(cubin.read_bytes()),
        "cubin_bytes": cubin.stat().st_size,
        "kernels": kernels,
        "sections": grouped,
        "res_usage": usage.stdout.strip(),
    }


def compile_variant(mod, label: str, fast: bool, arch: str) -> dict:
    expect = ext_name(mod, fast, arch)
    print(f"BUILD {label} fast_scales={fast} expect={expect}", flush=True)
    ext = mod._build(fast_scales=fast)
    so = Path(ext.__file__).resolve()
    if expect not in so.name and expect not in str(so):
        raise SystemExit(f"{label} fast={fast}: built {so} but expected name {expect}")
    elf_dir = WORK / f"{label}_{'fast' if fast else 'slow'}_elf"
    if elf_dir.exists():
        shutil.rmtree(elf_dir)
    elf_dir.mkdir(parents=True)
    proc = run(["cuobjdump", "-xelf", "all", str(so)], cwd=elf_dir)
    if proc.returncode != 0:
        raise SystemExit(f"cuobjdump -xelf failed:\n{proc.stdout[-2000:]}")
    cubins = sorted(elf_dir.glob("*.cubin"))
    if not cubins:
        raise SystemExit(f"no cubin extracted from {so}\n{proc.stdout[-2000:]}")
    per = {}
    for cubin in cubins:
        info = extract_kernels(cubin, WORK / f"{label}_{'fast' if fast else 'slow'}_{cubin.stem}_text")
        info["path"] = str(cubin)
        per[cubin.name] = info
    return {
        "name": expect,
        "so": str(so),
        "so_md5": md5_bytes(so.read_bytes()),
        "nvcc_lines": ninja_nvcc(so),
        "cubins": per,
    }


def kernel_rows(left: dict, right: dict) -> tuple[list[str], bool]:
    """Compare one cubin record. Returns lines and whether code+const+shared match."""
    lines = []
    same = True
    lk, rk = left["kernels"], right["kernels"]
    names = sorted(set(lk) | set(rk))
    lines.append(f"kernels base={len(lk)} hard2b={len(rk)}")
    for name in names:
        a, b = lk.get(name), rk.get(name)
        if a is None or b is None:
            same = False
            lines.append(f"  ONLY {'base' if b is None else 'hard2b'} {name}")
            continue
        mark = "SAME" if a["md5"] == b["md5"] and a["bytes"] == b["bytes"] else "DIFF"
        if mark != "SAME":
            same = False
        lines.append(f"  {mark} {name} sm={a['sm']} bytes {a['bytes']}/{b['bytes']} {a['md5']} {b['md5']}")
    for kind in ("text", "constant", "shared"):
        ls, rs = left["sections"][kind], right["sections"][kind]
        for name in sorted(set(ls) | set(rs)):
            a, b = ls.get(name), rs.get(name)
            if a is None or b is None or a != b:
                same = False
                lines.append(f"  SECTION_DIFF {kind} {name} base={a} hard2b={b}")
    if left["res_usage"] != right["res_usage"]:
        same = False
        lines.append("  RES_USAGE_DIFF")
    return lines, same


def sass_snippet(cubin: Path, fun: str) -> str:
    proc = run(["cuobjdump", "-sass", "-fun", fun, str(cubin)])
    if proc.returncode != 0:
        return f"sass dump failed for {fun}: {proc.stdout[-400:]}"
    text = proc.stdout
    if len(text) > 4000:
        return text[:2000] + "\n...\n" + text[-2000:]
    return text


def recompare() -> int:
    """Diff the cubins job 0366 already extracted. Filenames differ; pair by sm_90a."""
    pairs = (
        ("fast", WORK / "base_fast_elf", WORK / "hard2b_fast_elf"),
        ("slow", WORK / "base_slow_elf", WORK / "hard2b_slow_elf"),
    )
    report = [
        "MEASURED. Recompare of job 0366 cubins. nvcc was release 13.0 V13.0.88.",
        "The first report's CUBIN_SET_DIFF is the extension hash in the cubin filename, not a missed kernel compare.",
    ]
    code_same = True
    for tag, left_dir, right_dir in pairs:
        lefts = sorted(left_dir.glob("*.cubin")) if left_dir.is_dir() else []
        rights = sorted(right_dir.glob("*.cubin")) if right_dir.is_dir() else []
        if len(lefts) != 1 or len(rights) != 1:
            raise SystemExit(f"{tag}: expected one cubin in {left_dir} and {right_dir}, got {lefts} {rights}")
        report.append(f"===== {tag} {lefts[0].name} ({lefts[0].stat().st_size} bytes) vs {rights[0].name} ({rights[0].stat().st_size} bytes) =====")
        left = extract_kernels(lefts[0], WORK / f"re_{tag}_base_text")
        right = extract_kernels(rights[0], WORK / f"re_{tag}_h2b_text")
        left["path"] = str(lefts[0])
        right["path"] = str(rights[0])
        rows, same = kernel_rows(left, right)
        code_same = code_same and same
        report.append(f"file_md5 {left['cubin_md5']} vs {right['cubin_md5']}")
        report.extend(rows)
        report.append(f"VARIANT_CODE_IDENTICAL {tag} {int(same)}")
        if not same:
            diff_names = [row.split()[1] for row in rows if row.startswith("  DIFF ")]
            report.append("RES_USAGE base:")
            report.append(left["res_usage"])
            report.append("RES_USAGE hard2b:")
            report.append(right["res_usage"])
            for fun in diff_names[:8]:
                report.append(f"SASS_BASE {fun}")
                report.append(sass_snippet(lefts[0], fun))
                report.append(f"SASS_HARD2B {fun}")
                report.append(sass_snippet(rights[0], fun))
        report.append("")
    report.append(f"FULLTU_CODE_IDENTICAL {int(code_same)}")
    if code_same:
        report.append("ANSWER: every device function and every .text/.nv.constant/.nv.shared section matches.")
    else:
        report.append("ANSWER: at least one device function or section differs. See DIFF lines above.")
    text = "\n".join(report) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "fulltu_recompare.txt"
    dest.write_text(text, encoding="utf-8")
    print(text, flush=True)
    print("WROTE", dest, flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--recompare", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.recompare:
        return recompare()

    ident = nvcc_identity()
    print("NVCC", ident, flush=True)
    patch_verbose()
    import torch
    import torch.utils.cpp_extension as ce
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] == 9 else "")
    print(f"ARCH {arch} torch.version.cuda={torch.version.cuda} CUDA_HOME={ce.CUDA_HOME}", flush=True)
    base = load_mod(BASE_PY, "pf_fulltu_base")
    h2b = load_mod(H2B_PY, "pf_fulltu_h2b")
    host_same, host_txt = host_fn_diff(base, h2b)
    cuda_txt = cuda_diff(base._CUDA_SRC, h2b._CUDA_SRC)
    glue_same = base.GLUE == h2b.GLUE
    cpp_same = base.CPP == h2b.CPP
    lt_same = base.LT_GLUE == h2b.LT_GLUE and base.LT_CPP == h2b.LT_CPP
    names = {
        "base_fast": ext_name(base, True, arch),
        "base_slow": ext_name(base, False, arch),
        "h2b_fast": ext_name(h2b, True, arch),
        "h2b_slow": ext_name(h2b, False, arch),
        "lt_base": lt_name(base),
        "lt_h2b": lt_name(h2b),
    }
    print("NAMES", json.dumps(names), flush=True)
    print(dispatch_table(base), flush=True)
    scales = fast_scales_decision()
    print(scales, flush=True)

    built = {}
    for fast in (True, False):
        built[("base", fast)] = compile_variant(base, "base", fast, arch)
        built[("hard2b", fast)] = compile_variant(h2b, "hard2b", fast, arch)

    report = []
    report.append("MEASURED. Whole prefill TU, load_inline _build(), no kernel launch.")
    report.append(f"nvcc: {ident}")
    report.append(f"arch={arch} torch.version.cuda={torch.version.cuda} CUDA_HOME={ce.CUDA_HOME}")
    report.append("flags are the candidate _build extra_cuda_cflags plus whatever load_inline adds. See NVCC_LINES.")
    report.append("")
    report.append("EXTENSION NAMES (sha1 of the source _build hashes)")
    for key, value in names.items():
        report.append(f"  {key} {value}")
    report.append(f"moe names differ fast={names['base_fast'] != names['h2b_fast']} slow={names['base_slow'] != names['h2b_slow']}")
    report.append(f"lt names differ={names['lt_base'] != names['lt_h2b']}")
    report.append(f"GLUE identical={glue_same} CPP identical={cpp_same} LT source identical={lt_same}")
    report.append(f"HOST_FN_IDENTICAL={host_same}")
    report.append(host_txt)
    report.append("")
    report.append(cuda_txt)
    report.append("")
    report.append(dispatch_table(base))
    report.append(dispatch_table(h2b).replace("SCORED_DISPATCH", "SCORED_DISPATCH_HARD2B"))
    report.append("")
    report.append(scales)
    report.append("")

    code_same = True
    summary = {}
    for fast in (True, False):
        tag = "fast" if fast else "slow"
        left = built[("base", fast)]
        right = built[("hard2b", fast)]
        report.append(f"===== variant {tag} =====")
        report.append(f"extension {left['name']} vs {right['name']}")
        report.append(f"so md5 {left['so_md5']} vs {right['so_md5']}")
        report.append("NVCC_LINES base:")
        report.append(left["nvcc_lines"])
        report.append("NVCC_LINES hard2b:")
        report.append(right["nvcc_lines"])
        def by_arch(info: dict) -> dict:
            grouped = {}
            for cname, rec in info["cubins"].items():
                arch_name = "sm_90a" if "sm_90a" in cname else cname
                if arch_name in grouped:
                    raise SystemExit(f"two cubins for {arch_name}: {cname}")
                grouped[arch_name] = (cname, rec)
            return grouped

        lb, rb = by_arch(left), by_arch(right)
        if set(lb) != set(rb):
            code_same = False
            report.append(f"CUBIN_ARCH_DIFF base={sorted(lb)} hard2b={sorted(rb)}")
        variant_same = set(lb) == set(rb)
        report.append(f"cubin files base={sorted(left['cubins'])} hard2b={sorted(right['cubins'])}")
        for arch_name in sorted(set(lb) & set(rb)):
            cname, lc = lb[arch_name]
            rcname, rc = rb[arch_name]
            rows, same = kernel_rows(lc, rc)
            variant_same = variant_same and same
            report.append(f"cubin {cname} vs {rcname} file_md5 {lc['cubin_md5']} vs {rc['cubin_md5']}")
            report.extend(rows)
            if not same:
                report.append("RES_USAGE base:")
                report.append(lc["res_usage"])
                report.append("RES_USAGE hard2b:")
                report.append(rc["res_usage"])
                diff_names = []
                for row in rows:
                    if row.startswith("  DIFF "):
                        diff_names.append(row.split()[1])
                for fun in diff_names[:8]:
                    report.append(f"SASS_BASE {fun}")
                    report.append(sass_snippet(Path(lc["path"]), fun))
                    report.append(f"SASS_HARD2B {fun}")
                    report.append(sass_snippet(Path(rc["path"]), fun))
        code_same = code_same and variant_same
        summary[tag] = variant_same
        report.append(f"VARIANT_CODE_IDENTICAL {tag} {int(variant_same)}")
        report.append("")

    report.append(f"FULLTU_CODE_IDENTICAL {int(code_same)}")
    report.append(f"FULLTU_HOST_FN_IDENTICAL {int(host_same)}")
    report.append(f"FULLTU_NAMES_DIFFER {int(names['base_fast'] != names['h2b_fast'])}")
    if code_same:
        report.append("ANSWER: every extracted device function and every .text/.nv.constant/.nv.shared section matches.")
        report.append("The timed-graph gap is not a SASS difference in this TU. Next measurement is base vs base-renamed.")
    else:
        report.append("ANSWER: at least one device function or section differs. See DIFF lines above.")
    text = "\n".join(report) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fulltu_report.txt").write_text(text, encoding="utf-8")
    slim = {
        "arch": arch,
        "names": names,
        "code_identical": code_same,
        "host_fn_identical": host_same,
        "variants": summary,
        "scales": scales,
    }
    (OUT / "fulltu_summary.json").write_text(json.dumps(slim, indent=2) + "\n", encoding="utf-8")
    print(text, flush=True)
    print("WROTE", OUT / "fulltu_report.txt", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
