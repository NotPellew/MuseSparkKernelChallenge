#!/usr/bin/env python3
"""Seal ev1 (stdlib only, local): prove every claim the packet makes against its sources, then write PINS_ev1.md5 (every
file the box reads, repo-relative) and MD5SUMS_ev1 (every packet file except MD5SUMS_ev1, REPORT.md, DECISIONS.log.t3,
REVIEW*.md and tests/out/), verify both and print the three seal md5s.
  python3 -I -B serving/m0e_20261112_ev4/tools/seal_ev1.py [--check]
--check writes nothing: it re-proves every claim and requires PINS_ev1.md5, MD5SUMS_ev1 and tools/ev1_vs_v23.diff on disk to
equal what a seal would write (tests/seal_nc_ev1.py mutates a private copy and requires --check to refuse).
Claims proven (each a refusal when false):
  P1 patch.diff is v2c's (75f5bab8, byte-identical, and so listed in the v2c packet's MD5SUMS)
  P2 v23's seals still verify (its PINS from the repo root, its MD5SUMS from its packet): v23 is unchanged
  P3 the files named V23_SAME are v23's bytes
  P4 the files derived from v23 differ from it only as stated: session.py and detached.sh by their paths; stop_plan.py
     only in LAUNCH_WINDOW (every other module-level value and every function identical by AST); remote_preflight.sh and
     check_pins.template.sh by their listed replacements; tools/ev1_vs_v23.diff is the regenerated diff of every derived file
  P5 the companion: 7 files the reshape packet's bytes; the quantization file = the reshape packet's with exactly lines 24
     and 353 ported and the 6 fixture lines added; test/pytest.ini is 297e54fd's (1bbb1cdb); manifest/companion_tests.md5
     lists exactly these 9 files; the inventories hold 141 / 72 / 47 node ids, the NC's exactly the GPU file's SC6 cases
  P6 manifest/nc_mutation.diff changes one line of one file, and manifest/nc_tree.md5 is tree_m0e.md5 with exactly that
     file's line changed
  P7 (ev4) gone with the memory part (it checked the fetch plan)
  P8 the constants agree across files: the patch md5, the clean and NC CUDA sha256s, the companion caps (launcher vs
     parser), LAUNCH_WINDOW (launcher vs stop plan)
  P9 the sync list expands to exactly MD5SUMS_ev1's files plus MD5SUMS_ev1 and REPORT.md (no tests/out)
  P10 PREREG_ev1.md carries the GO's terms (ev4: carried over under the standing rule) and the memory part's scope
  P11 (ev4) every packet file is ev3's after the packet name's rename (m0e_20261112_ev4 -> m0e_20261112_ev3), except the
      files EV2_CHANGED names (each must differ); every file ev3 sealed is here, except the EV4_REMOVED memory files,
      each of which must be absent
  P12 (ev2, T3's umask lesson) every packet file is o+r and every packet directory o+rx; a seal (not --check) first runs
      chmod a+r on every file and a+rX on every directory of the packet
  P13 (ev4) nothing memory-related remains: no packet file, no sync-set entry and no pin names a memory file or the fetch
      (MEMORY_NAMES), and no code line (comments aside) of the launcher, the flow or the summary names a memory step
      (MEMORY_TOKENS)
"""
import ast
import difflib
import hashlib
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV1 = HERE.parent
REPO = EV1.parents[1]
V23 = REPO / "serving/m0e_20261111_v23"
V2C = REPO / "serving/m0e_v2c_20261111"
COMP_SRC = REPO / "serving/m0e_reshape_20261109_v4_companion/test"
REL = EV1.relative_to(REPO)
EV1_PKT = REPO / "serving/m0e_20261112_ev3"   # ev4's base (sealed e36e8b3e; never edited); the variable name is ev2's code's
# ev4 (Yannic, 2026-11-12 ~12:05 UTC): the memory part removed; these files changed only because of that (REPORT.md section 1)
EV2_CHANGED = {"box/run_ev1.sh", "box/flow.sh", "box/ev1_summary.py", "box/operator/SYNC_FILES.txt", "box/operator/SESSION_DIFF.md",
               "PREREG_ev1.md", "tests/dryrun_flow_ev1.py", "tests/launcher_parts_local.py", "tests/test_helper_cleanup.py",
               "tests/test_stop_plan.py", "tests/seal_nc_ev1.py", "tools/seal_ev1.py", "tools/run_tests_ev1.sh", "tools/make_mirror.sh",
               "tools/ev1_vs_v23.diff"}
EV2_NEW = set()   # ev4 adds no file
EV4_REMOVED = {"box/ev1_mem.py", "box/ev1_mem_score.py", "box/realprobe_297e54fd.py", "manifest/fetch_plan_ev1.json",
               "tools/make_plan_ev1.py", "tests/fixtures_mem_score.py", "tests/mutation_mem_score.py", "tests/test_meter.py",
               "tests/mem_dryrun_local.py", "tests/fixtures/real_mem_stock_dryrun_sm120.json",
               "tests/fixtures/real_mem_patched_dryrun_sm120.json"}
MEMORY_NAMES = ("ev1_mem", "mem_score", "realprobe_297e54fd", "fetch_plan", "make_plan", "mutation_mem", "test_meter", "mem_dryrun",
                "real_mem_", "hfrange", "m0_20261104_realprobe/manifest")
MEMORY_TOKENS = ("ev1_mem", "hfrange", "fetch_plan", "50_memory", "mem_run", "mem_arm", "mem_handoff", "MEM_STOCK", "MEM_PATCHED",
                 "FETCH_CAP", "memory_score", "RP_SCRATCH")
PATCH_MD5 = "75f5bab8c5508f7b3e2645d2ce5fa42a"
V23_SAME = ["box/idle_guard.py", "box/stage2b_handoff.py", "box/operator/host_memory.sh",
            "box/operator/paths.template.json", "manifest/297e54fd_files.txt", "manifest/297e54fd_symlinks.tsv",
            "manifest/base_297e54fd.md5", "manifest/tree_m0e.md5", "manifest/image/config_f3a303d4.json",
            "manifest/image/index_f832b5c3.json", "manifest/image/amd64_manifest_f7876bef.json", "patch.diff", "tests/make_tree.sh"]
DERIVED = {"box/run_ev1.sh": "box/run_m0e.sh", "box/flow.sh": "box/flow.sh", "box/detached.sh": "box/detached.sh",
           "box/operator/session.py": "box/operator/session.py", "box/operator/stop_plan.py": "box/operator/stop_plan.py",
           "box/operator/remote_preflight.sh": "box/operator/remote_preflight.sh",
           "box/operator/check_pins.template.sh": "box/operator/check_pins.template.sh",
           "box/operator/SYNC_FILES.txt": "box/operator/SYNC_FILES.txt", "tests/test_helper_cleanup.py": "tests/test_helper_cleanup.py",
           "tests/test_stop_plan.py": "tests/test_stop_plan.py", "tests/test_idle_guard.py": "tests/test_idle_guard.py",
           "tests/test_operator_paths.py": "tests/test_operator_paths.py",
           "box/operator/SESSION_DIFF.md": "box/operator/SESSION_DIFF.md"}
PATH_SUBS = [("serving/m0e_20261111_v23/box/idle_guard.py", "serving/m0e_20261112_ev4/box/idle_guard.py"),
             ("bash serving/m0e_20261111_v23/box/detached.sh", "bash serving/m0e_20261112_ev4/box/detached.sh")]
DETACHED_SUBS = [("serving/m0e_20261111_v23/box/detached.sh", "serving/m0e_20261112_ev4/box/detached.sh"),
                 ("bash serving/m0e_20261111_v23/box/run_m0e.sh", "bash serving/m0e_20261112_ev4/box/run_ev1.sh"),
                 ("# Start the M0e launcher DETACHED", "# Start the ev1 launcher DETACHED")]
EXTERNAL_PINS = ["serving/m0_20261104_realprobe/box/rp_lib.sh"]   # ev4: the fetcher and the realprobe manifest went with the memory part
SEAL_EXCLUDE = {"MD5SUMS_ev1", "REPORT.md", "DECISIONS.log.t3"}
FIXTURE_LINES = ["        # The model configuration the hook's online-update policy (_fast_moe_eligible) reads, as",
                 "        # MuseSpark1xFp4Experts sets it for Muse Spark at EP8; the tensors below stay small.",
                 "        self.num_local_experts, self.top_k = 32, 8",
                 "        self.hidden_size, self.intermediate_size_per_partition = 4096, 4096",
                 "        self.params_dtype = torch.bfloat16",
                 "        self.moe_runner_config = types.SimpleNamespace(is_gated=True)"]
FAIL = []


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def claim(name: str, ok: bool, detail="") -> None:
    print(f"{'OK  ' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail and not ok else ""), flush=True)
    if not ok:
        FAIL.append(name.split(" ", 1)[0])


def md5sum_c(manifest: Path, cwd: Path) -> bool:
    return subprocess.run(["md5sum", "-c", "--quiet", str(manifest)], cwd=cwd, capture_output=True).returncode == 0


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def packet_files() -> list:
    out = []
    for p in sorted(EV1.rglob("*")):
        r = p.relative_to(EV1).as_posix()
        if not p.is_file() or "__pycache__" in r or r.startswith("tests/out/") or r in SEAL_EXCLUDE or re.match(r"REVIEW.*\.md$", r):
            continue
        out.append(r)
    return out


def pin_files() -> list:
    rels = ["PREREG_ev1.md", "patch.diff"] + [p.relative_to(EV1).as_posix() for d in ("box", "companion", "manifest")
                                             for p in sorted((EV1 / d).rglob("*")) if p.is_file() and "__pycache__" not in p.parts]
    return [f"{REL}/{r}" for r in rels] + EXTERNAL_PINS


def ast_values(src: str) -> tuple:
    t = ast.parse(src)
    vals, funcs = {}, {}
    for n in t.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            vals[n.targets[0].id] = ast.dump(n.value)
        elif isinstance(n, ast.FunctionDef):
            funcs[n.name] = ast.dump(ast.Module(body=[n] if not ast.get_docstring(n) else [ast.FunctionDef(
                name=n.name, args=n.args, body=n.body[1:], decorator_list=n.decorator_list, returns=n.returns, type_params=[])],
                type_ignores=[]))
    return vals, funcs


def derived_diff() -> str:
    out = []
    for new, old in DERIVED.items():
        a = (V23 / old).read_text().splitlines(keepends=True)
        b = (EV1 / new).read_text().splitlines(keepends=True)
        out += difflib.unified_diff(a, b, f"v23/{old}", f"ev1/{new}")
    return "".join(out)


def prove() -> dict:
    patch = EV1 / "patch.diff"
    v2c_sums = (V2C / "MD5SUMS").read_text()
    claim("P1 patch.diff is v2c's 75f5bab8, byte-identical, listed in the v2c packet's MD5SUMS",
          md5(patch) == PATCH_MD5 and patch.read_bytes() == (V2C / "patch.diff").read_bytes()
          and re.search(rf"^{PATCH_MD5}  (\./)?patch\.diff$", v2c_sums, re.M) is not None)
    claim("P2 v23's seals verify (PINS_m0e.md5 from the repo root, MD5SUMS_m0e from its packet)",
          md5sum_c(V23 / "PINS_m0e.md5", REPO) and md5sum_c(V23 / "MD5SUMS_m0e", V23))
    diff = [f for f in V23_SAME if (EV1 / f).read_bytes() != (V23 / f).read_bytes()]
    claim(f"P3 {len(V23_SAME)} files are v23's bytes", not diff, diff)
    s_new, s_old = (EV1 / "box/operator/session.py").read_text(), (V23 / "box/operator/session.py").read_text()
    back = s_new
    for a, b in PATH_SUBS:
        back = back.replace(b, a)
    claim("P4a session.py = v23's with exactly its two paths re-pointed (detached.sh, idle_guard.py)",
          back == s_old and all(s_new.count(b) == 1 for _, b in PATH_SUBS))
    d_new, d_old = (EV1 / "box/detached.sh").read_text(), (V23 / "box/detached.sh").read_text()
    back = d_new
    for a, b in DETACHED_SUBS:
        back = back.replace(b, a)
    claim("P4b detached.sh = v23's with its launcher path and name re-pointed", back == d_old)
    vn, fn = ast_values((EV1 / "box/operator/stop_plan.py").read_text())
    vo, fo = ast_values((V23 / "box/operator/stop_plan.py").read_text())
    changed = sorted(k for k in set(vn) | set(vo) if vn.get(k) != vo.get(k))
    claim("P4c stop_plan.py differs from v23's only in LAUNCH_WINDOW (every other value and every function body by AST)",
          changed == ["LAUNCH_WINDOW"] and fn == fo and vn["LAUNCH_WINDOW"] == ast.dump(ast.Constant(990)), changed)
    pre_subs = [("serving/m0e_20261112_ev4/manifest/image/config_f3a303d4.json", "serving/m0e_20261111_v23/manifest/image/config_f3a303d4.json"),
                ("IMAGE_ABSENT_THE_LAUNCHER_REFUSES", "IMAGE_ABSENT_THE_LAUNCHER_PULLS_IT")]
    r_new = (EV1 / "box/operator/remote_preflight.sh").read_text()
    code_new = [ln for ln in r_new.splitlines() if not ln.lstrip().startswith("#")]
    code_old = [ln for ln in (V23 / "box/operator/remote_preflight.sh").read_text().splitlines() if not ln.lstrip().startswith("#")]
    back = "\n".join(code_new)
    for a, b in pre_subs:
        back = back.replace(a, b)
    claim("P4d remote_preflight.sh: its code lines are v23's but the image-config path and the absent-image marker",
          back == "\n".join(code_old))
    c_new = (EV1 / "box/operator/check_pins.template.sh").read_text()
    back = c_new.replace("serving/m0e_20261112_ev4", "serving/m0e_20261111_v23").replace("PREREG_ev1.md", "PREREG_m0e.md") \
        .replace("PINS_ev1.md5", "PINS_m0e.md5").replace("MD5SUMS_ev1", "MD5SUMS_m0e")
    claim("P4e check_pins.template.sh: v23's with the packet and seal names re-pointed",
          back == (V23 / "box/operator/check_pins.template.sh").read_text())
    dd = derived_diff()
    stored = (EV1 / "tools/ev1_vs_v23.diff").read_text() if (EV1 / "tools/ev1_vs_v23.diff").exists() else None
    names = sorted(set(V23_SAME) | set(DERIVED))
    for f in names:
        if not (EV1 / f).exists():
            claim(f"P4f {f} exists", False)
    # P5 the companion
    comp = EV1 / "companion/test"
    files = sorted(p.relative_to(comp).as_posix() for p in comp.rglob("*") if p.is_file())
    q = "registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py"
    same = [f for f in files if f not in (q, "pytest.ini")]
    claim("P5a 7 companion files are the reshape packet's bytes", len(same) == 7
          and all((comp / f).read_bytes() == (COMP_SRC / f).read_bytes() for f in same), same)
    orig = (COMP_SRC / q).read_text().splitlines()
    want = list(orig)
    assert want[23] == "from sglang.srt.layers.quantization import muse_spark_nvfp4_moe as hook"
    assert want[352] == "    from sglang.srt.layers import muse_spark_fp4_moe"
    want[23] = "from sglang.srt.layers.muse_spark import muse_spark_nvfp4_moe as hook"
    want[352] = "    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe"
    k = want.index("        self.global_num_experts = 256")
    want[k + 1:k + 1] = FIXTURE_LINES
    claim("P5b the quantization file = the reshape packet's with lines 24 and 353 ported and the 6 fixture lines added",
          (comp / q).read_text().splitlines() == want)
    claim("P5c test/pytest.ini is 297e54fd's (1bbb1cdb)", md5(comp / "pytest.ini") == "1bbb1cdb2872e5c27083f565e2a8743e")
    listed = sorted(ln.split("  ", 1)[1] for ln in (EV1 / "manifest/companion_tests.md5").read_text().splitlines())
    claim("P5d manifest/companion_tests.md5 lists exactly the 9 files with their md5s",
          listed == sorted(f"test/{f}" for f in files) and md5sum_c(EV1 / "manifest/companion_tests.md5", EV1 / "companion"))
    inv = {r: (EV1 / f"manifest/companion_{r}_cases.txt").read_text().splitlines() for r in ("gpu", "cpu", "nc")}
    claim("P5e inventories: 141 / 72 / 47 unique ids; the NC's = the GPU file's SC6 cases, in order",
          [len(set(inv[r])) for r in ("gpu", "cpu", "nc")] == [141, 72, 47] and inv["nc"] == [i for i in inv["gpu"] if "[sc6" in i])
    # P6 the NC mutation
    nd = (EV1 / "manifest/nc_mutation.diff").read_text().splitlines()
    minus = [ln for ln in nd if ln.startswith("-") and not ln.startswith("---")]
    plus = [ln for ln in nd if ln.startswith("+") and not ln.startswith("+++")]
    tm = (EV1 / "manifest/tree_m0e.md5").read_text().splitlines()
    nt = (EV1 / "manifest/nc_tree.md5").read_text().splitlines()
    dl = [i for i, (a, b) in enumerate(zip(tm, nt)) if a != b]
    f_cuh = "python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_common.cuh"
    claim("P6 nc_mutation.diff: one line of wgs_common.cuh (r0's sign bits); nc_tree.md5 = tree_m0e.md5 but that file's line",
          sum(ln.startswith("+++ ") for ln in nd) == 1 and minus == ["-  r0 = q & M;"] and len(plus) == 1
          and plus[0].startswith("+  r0 = (q & M) ^ 0x80008000u;") and len(tm) == len(nt) == 14 and len(dl) == 1
          and tm[dl[0]].endswith(f"  {f_cuh}") and nt[dl[0]].endswith(f"  {f_cuh}"))
    # P8 constants
    sh = (EV1 / "box/run_ev1.sh").read_text()
    comp_p = load("ev1_companion", EV1 / "box/ev1_companion.py")
    caps = {k: int(v) for k, v in re.findall(r"\b(COMP_CPU|COMP_GPU|COMP_NC)=(\d+)\b", sh)}
    sp = load("stop_plan", EV1 / "box/operator/stop_plan.py")
    claim("P8 constants agree: patch md5, CUDA / NC sha256 (launcher = parser), companion caps (launcher = parser), "
          "LAUNCH_WINDOW (launcher = stop plan)",
          comp_p.PATCH_MD5 == PATCH_MD5 and f"CUDA_SHA={comp_p.CUDA_SHA256}" in sh and f"NC_CUDA_SHA={comp_p.NC_CUDA_SHA256}" in sh
          and caps == {"COMP_CPU": comp_p.RUNS["cpu"]["cap_max"], "COMP_GPU": comp_p.RUNS["gpu"]["cap_max"], "COMP_NC": comp_p.RUNS["nc"]["cap_max"]}
          and f"LAUNCH_WINDOW={sp.LAUNCH_WINDOW}" in sh, caps)
    # P10 the GO's terms
    pre = " ".join((EV1 / "PREREG_ev1.md").read_text().split())   # ev4: terms may wrap across lines
    claim("P10 PREREG_ev1.md carries the GO's terms (Yannic 2026-11-12 ~08:08 UTC, one start, Sol CLEAN, operator prep, spot "
          "< $3, cap 45 GPU-min, report only)",
          all(t in pre for t in ("Yannic, 2026-11-12 ~08:08 UTC", "ONE H200 start", "Sol's review of the sealed ev4 job is CLEAN",
                                 "the operator prep passes", "under $3/GPU-h", "Cap 45 GPU-min", "Report only",
                                 "carried over to ev4 under the standing rule", "75f5bab8c5508f7b3e2645d2ce5fa42a",
                                 "out of scope for ev4", "stage 4 result shows whether the judge reports or enforces GPU memory")))
    # P11 ev2 against ev1
    ren = (REL.name.encode(), b"m0e_20261112_ev3")   # the packet's name, with or without its serving/ prefix
    ev1_sealed = [ln.split("  ", 1)[1] for ln in (EV1_PKT / "MD5SUMS_ev1").read_text().splitlines()]
    bad = []
    for f in packet_files():
        if f in ("PINS_ev1.md5",):
            continue
        if f in EV2_NEW:
            bad += [f"{f}: listed new but in ev1"] if (EV1_PKT / f).exists() else []
        elif not (EV1_PKT / f).exists():
            bad.append(f"{f}: not in ev1 and not listed new")
        elif f in EV2_CHANGED:
            bad += [f"{f}: listed changed but equal to ev1's"] if (EV1 / f).read_bytes().replace(*ren) == (EV1_PKT / f).read_bytes() else []
        elif (EV1 / f).read_bytes().replace(*ren) != (EV1_PKT / f).read_bytes():
            bad.append(f"{f}: differs from ev1's beyond the packet path")
    bad += [f"{f}: sealed in ev3, missing here" for f in ev1_sealed if not (EV1 / f).exists() and f != "PINS_ev1.md5"
            and f not in EV4_REMOVED]   # a seal writes PINS; the memory files are removed on purpose
    bad += [f"{f}: a removed memory file is present" for f in EV4_REMOVED if (EV1 / f).exists()]
    bad += [f"{f}: listed removed but not sealed in ev3" for f in EV4_REMOVED if f not in ev1_sealed]
    claim("P11 ev4 = ev3 after the packet name's rename, except the listed changed files and the removed memory files",
          md5sum_c(EV1_PKT / "MD5SUMS_ev1", EV1_PKT) and not bad, bad[:6])
    # P12 permissions
    loose = [p.relative_to(EV1).as_posix() for p in [EV1] + sorted(EV1.rglob("*")) if "__pycache__" not in p.parts
             and not p.relative_to(EV1).as_posix().startswith("tests/out") and ((p.is_file() and not p.stat().st_mode & 0o004) or (p.is_dir() and (p.stat().st_mode & 0o005) != 0o005))]
    claim("P12 every packet file o+r and every packet directory o+rx", not loose, loose[:6])
    # P13 nothing memory-related remains (ev4)
    files = packet_files()
    hits = [f for f in files if any(m in f for m in MEMORY_NAMES)]
    hits += [f"sync:{x}" for x in sync_expansion() if any(m in x for m in MEMORY_NAMES)]
    sync_lines = [ln.strip() for ln in (EV1 / "box/operator/SYNC_FILES.txt").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    hits += [f"sync line:{ln}" for ln in sync_lines if any(m in ln for m in MEMORY_NAMES)]
    hits += [f"pin:{x}" for x in pin_files() if any(m in x for m in MEMORY_NAMES)]
    for f in ("box/run_ev1.sh", "box/flow.sh", "box/ev1_summary.py"):
        code = [ln for ln in (EV1 / f).read_text().splitlines() if not ln.lstrip().startswith("#")
                and not (f.endswith(".py") and ln.lstrip().startswith(('"', "'")))]
        hits += [f"{f}:{t}" for t in MEMORY_TOKENS if any(t in ln for ln in code)]
    claim("P13 nothing memory-related in the packet, the sync set, the pins or the launcher / flow / summary code", not hits, hits[:8])
    return {"derived_diff": dd, "stored_diff": stored}


def sync_expansion() -> set:
    """The packet files the sync list names. A line naming tests/out, or a path that does not exist (bar MD5SUMS_ev1, which
    a seal writes last), is itself a refusal: it adds "BAD:<line>" (tests/seal_nc_ev1.py N3)."""
    out = set()
    for ln in (EV1 / "box/operator/SYNC_FILES.txt").read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or not ln.startswith(f"{REL}/"):
            continue
        p = REPO / ln
        if "tests/out" in ln or (not p.exists() and ln != f"{REL}/MD5SUMS_ev1"):
            out.add(f"BAD:{ln}")
            continue
        if ln.endswith("/"):
            out |= {x.relative_to(EV1).as_posix() for x in p.rglob("*") if x.is_file() and "__pycache__" not in x.parts}
        else:
            out.add(p.relative_to(EV1).as_posix())
    return out


def chmod_packet() -> None:
    """a+r on every file (exec bits kept), a+rX on every directory: the operator's permission step (T3, ev1)."""
    for p in [EV1] + sorted(EV1.rglob("*")):
        if "__pycache__" in p.parts:
            continue
        m = p.stat().st_mode
        p.chmod(m | (0o555 if p.is_dir() else 0o444))


def main() -> int:
    check = sys.argv[1:] == ["--check"]
    dpath = EV1 / "tools/ev1_vs_v23.diff"
    if not check:
        chmod_packet()
        dpath.write_text(derived_diff())   # first: P11 then sees the regenerated record
    r = prove()
    claim("P4f tools/ev1_vs_v23.diff equals the regenerated diff of every derived file", r["stored_diff"] == r["derived_diff"])
    pins = "".join(f"{md5(REPO / f)}  {f}\n" for f in pin_files())
    if not check and not FAIL:
        (EV1 / "PINS_ev1.md5").write_text(pins)   # a packet file itself: written before MD5SUMS_ev1 is computed
    files = packet_files()
    sums = "".join(f"{md5(EV1 / f)}  {f}\n" for f in files)
    exp = sync_expansion()
    claim("P9 the sync list expands to exactly MD5SUMS_ev1's files plus MD5SUMS_ev1 and REPORT.md (no tests/out)",
          exp == set(files) | {"MD5SUMS_ev1", "REPORT.md"} and not any(x.startswith(("tests/out/", "BAD:")) for x in exp),
          (sorted(exp - set(files) - {"MD5SUMS_ev1", "REPORT.md"})[:5], sorted(set(files) - exp)[:5]))
    if check:
        claim("S1 PINS_ev1.md5 on disk = what a seal writes", (EV1 / "PINS_ev1.md5").exists() and (EV1 / "PINS_ev1.md5").read_text() == pins)
        claim("S2 MD5SUMS_ev1 on disk = what a seal writes", (EV1 / "MD5SUMS_ev1").exists() and (EV1 / "MD5SUMS_ev1").read_text() == sums)
    if FAIL:
        print(f"SEAL REFUSED: {','.join(FAIL)}")
        return 1
    if not check:
        (EV1 / "MD5SUMS_ev1").write_text(sums)
    ok = md5sum_c(EV1 / "PINS_ev1.md5", REPO) and md5sum_c(EV1 / "MD5SUMS_ev1", EV1)
    if not ok:
        print("SEAL REFUSED: the written manifests do not verify")
        return 1
    print(f"{'CHECKED' if check else 'SEALED'} {__import__('time').strftime('%Y-%m-%dT%H:%M:%SZ', __import__('time').gmtime())}: "
          f"PREREG {md5(EV1 / 'PREREG_ev1.md')}  PINS {md5(EV1 / 'PINS_ev1.md5')} ({len(pin_files())} lines)  "
          f"MD5SUMS {md5(EV1 / 'MD5SUMS_ev1')} ({len(packet_files())} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
