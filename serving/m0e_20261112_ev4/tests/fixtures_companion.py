#!/usr/bin/env python3
"""Fixtures for box/ev1_companion.py (stdlib only, no Docker, no GPU): results directories laid out as box/run_ev1.sh
writes them, from REAL pytest 9.2 JUnit files recorded in the judge image (tests/fixtures/: the CPU companion passing
72/72 on v2c with the fixture port, the same CPU run with only the import port failing 6, the GPU file and the NC
selection with every case skipped, as on a GPU without SM90), transformed where an H200 result is needed (skips
removed for an all-pass GPU run; the CLAIMED 33 failures inserted for a caught NC). Each case states the verdict it must
get. FF cases run companion v3's parser (serving/m0e_companion_20261109_v3/tools/desk_companion.py) on Sol's three
reproductions (outer totals, a <failure> nested in <system-out>, a UTF-16 internal-entity DTD) in its own layout: it
must say PASS (the defect Sol found), while ev1's parser says INCOMPLETE on the same mutation.
  python3 -I -B serving/m0e_20261112_ev4/tests/fixtures_companion.py        (also imported by tests/mutation_companion.py)
"""
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV1 = HERE.parent
REPO = EV1.parents[1]
FX = HERE / "fixtures"
V3 = REPO / "serving/m0e_companion_20261109_v3"
spec = importlib.util.spec_from_file_location("ev1_companion", EV1 / "box/ev1_companion.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
NAME = "m0e2b_4242_1794470000"
NC_FAIL = re.compile(r"test_kernel_matches_the_reference\[sc6-(?!1\])\d+\]|test_decode_widths_with_live_local_routes\[sc6-|"
                     r"test_negative_control_corrupted_bank\[sc6\]")
RESULTS, FAILED = [], []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    if not cond:
        FAILED.append(name.split(" ", 1)[0])
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def all_pass(xml: str) -> str:
    """A real all-skipped run as it reads when every case passed: the <skipped> children gone, skipped="0"."""
    x = re.sub(r'<testcase ([^>]*)><skipped [^>]*>.*?</skipped></testcase>', r'<testcase \1 />', xml, flags=re.S)
    assert "<skipped" not in x
    return re.sub(r'(<testsuite name="pytest" errors="0" failures="0") skipped="\d+"', r'\1 skipped="0"', x, count=1)


def nc_caught(xml: str) -> tuple:
    """The NC run as CLAIMED for the broken decode: 33 reference cases fail, 14 pass (T=1 and the graph cases)."""
    x = all_pass(xml)
    n = 0

    def fail(m):
        nonlocal n
        if NC_FAIL.search(m.group(1)):
            n += 1
            return (f'<testcase {m.group(1)}><failure message="assert 0.9375 &lt; 0.0625">registered/kernels/ops/moe/'
                    f'test_muse_spark_wgs.py:185: in test_kernel_matches_the_reference\n    assert stat &lt; st.MIXED_BOUND\n'
                    f'E   assert 0.9375 &lt; 0.0625</failure></testcase>')
        return m.group(0)

    x = re.sub(r'<testcase ([^>]*) />', fail, x)
    x = re.sub(r'(<testsuite name="pytest" errors="0") failures="0"', rf'\1 failures="{n}"', x, count=1)
    return x, n


def layout(td: Path, runs: dict, *, extra=None) -> Path:
    """A results directory as run_ev1.sh leaves it after a clean session; runs = {run: (xml_text_or_bytes, exitcode)}."""
    r = td / "res"
    (r / "40_companion").mkdir(parents=True)
    (r / "patch_md5.txt").write_text(C.PATCH_MD5 + "\n")
    (r / "cuda_sha256.txt").write_text(C.CUDA_SHA256 + "\n")
    (r / "nc_cuda_sha256.txt").write_text(C.NC_CUDA_SHA256 + "\n")
    (r / "companion_tests.md5").write_text((EV1 / "manifest/companion_tests.md5").read_text())
    (r / "batch_env.txt").write_text(f"utc=20261112T120000Z\nstart_epoch=1794470000\ncontainer_2b={NAME}\ncontainer=m0e_4242_1794470700\n")
    t = "2026-11-12T12:00:0"
    (r / "create_state.txt").write_text(
        f"none {t}0Z session\npending {t}1Z helper {NAME}\nresolved {t}2Z helper {NAME}\npending {t}3Z helper {NAME}\n"
        f"resolved {t}4Z helper {NAME}\npending {t}5Z companion {NAME}\nresolved {t}6Z companion {NAME}\n"
        f"pending {t}7Z memory m0e_4242_1794470700\nresolved {t}8Z memory m0e_4242_1794470700\n")
    (r / "cleanup_receipt.json").write_text(json.dumps({"verified": True, "by": "launcher", "container": "m0e_4242_1794470700"}) + "\n")
    d = r / "40_companion"
    (d / "container_name.txt").write_text(NAME + "\n")
    (d / "container_id.txt").write_text("ab" * 32 + "\n")
    (d / "container_run.rc").write_text("0\n")
    (d / "container_final.txt").write_text("absent\n")
    (d / "container_rm.txt").write_text("gone\n")
    for run, (xml, rc) in runs.items():
        (d / run).mkdir()
        (d / run / "cap").write_text({"cpu": "120\n", "gpu": "600\n", "nc": "240\n"}[run])
        (d / run / "exitcode").write_text(f"{rc}\n")
        (d / run / f"{run}.log").write_text(f"pytest log of {run} (attached, not parsed)\n")
        (d / run / f"{run}_companion.xml").write_bytes(xml if isinstance(xml, bytes) else xml.encode())
    if extra:
        extra(r)
    return r


def base_runs() -> dict:
    gpu = all_pass((FX / "real_gpu_skipped.xml").read_text())
    nc, n = nc_caught((FX / "real_nc_skipped.xml").read_text())
    assert n == 33, n
    return {"cpu": ((FX / "real_cpu_pass.xml").read_text(), 0), "gpu": (gpu, 0), "nc": (nc, 1)}


def judge(runs: dict, extra=None) -> dict:
    with tempfile.TemporaryDirectory() as td:
        return C.judge(layout(Path(td), runs, extra=extra))


# Sol's three companion-v3 reproductions, as text transforms of one JUnit document
def outer_totals(x: str) -> str:
    return x.replace('<testsuites name="pytest tests">', '<testsuites name="pytest tests" failures="1">', 1)


def nested_failure(x: str) -> str:
    return re.sub(r'<testcase ([^>]*) />', r'<testcase \1><system-out><failure>failed</failure></system-out></testcase>', x, count=1)


def utf16_dtd(x: str) -> bytes:
    body = x.replace('<?xml version="1.0" encoding="utf-8"?>', '', 1)
    doc = '<?xml version="1.0" encoding="utf-16"?><!DOCTYPE testsuites [<!ENTITY e "x">]>' + body
    return doc.encode("utf-16")


def v3_layout(td: Path, xmls: dict) -> Path:
    r = td / "res"
    (r / "40_companion").mkdir(parents=True)
    (r / "patch_md5.txt").write_text("8c74d628c594bf6cc44854312005b360\n")
    (r / "cuda_sha256.txt").write_text(C.CUDA_SHA256 + "\n")
    (r / "companion_tests.md5").write_text((V3 / "manifest/companion_tests.md5").read_text())
    (r / "cleanup_receipt.json").write_text('{"verified": true}\n')
    for run, xml in xmls.items():
        d = r / "40_companion" / run
        d.mkdir()
        (d / "cap").write_text("120\n")
        (d / "exitcode").write_text("0\n")
        (d / f"{run}.log").write_text("log\n")
        (d / f"{run}_companion.xml").write_bytes(xml if isinstance(xml, bytes) else xml.encode())
    return r


def v3_xml(cases_file: Path) -> str:
    ids = cases_file.read_text().splitlines()
    tcs = "".join(f'<testcase classname="{p.removeprefix("test/").removesuffix(".py").replace("/", ".")}" name="{n}" time="0.001" />'
                  for p, n in (i.split("::", 1) for i in ids))
    return ('<?xml version="1.0" encoding="utf-8"?><testsuites name="pytest tests"><testsuite name="pytest" errors="0" failures="0" '
            f'skipped="0" tests="{len(ids)}" time="1.000" timestamp="2026-11-12T00:00:00.000000+00:00" hostname="h">{tcs}</testsuite></testsuites>')


def main() -> int:
    b = base_runs()
    rep = judge(b)
    check("F1 the H200 shape: cpu real PASS 72, gpu all 141 passed, nc 33 failed / 14 passed: Part 1 PASS, exit 0",
          rep["verdict"] == "PASS" and rep["exit"] == 0 and rep["runs"]["cpu"]["headline"] == "cpu: PASS, 72 passed"
          and rep["runs"]["gpu"]["headline"] == "gpu: PASS, 141 passed" and rep["runs"]["nc"]["status"] == "CAUGHT"
          and rep["runs"]["nc"]["counts"] == {"passed": 14, "failed": 33, "errors": 0, "skipped": 0} and not rep["findings"],
          [v["headline"] for v in rep["runs"].values()])
    rep = judge({**b, "gpu": ((FX / "real_gpu_skipped.xml").read_text(), 0)})
    check("F2 the REAL GPU run without SM90 (141 skipped, exit 0): gpu INCOMPLETE (K), Part 1 INCOMPLETE, exit 3, no count",
          rep["runs"]["gpu"]["status"] == "INCOMPLETE" and any(r.startswith("K:") for r in rep["runs"]["gpu"]["reasons"])
          and rep["exit"] == 3 and "passed" not in rep["runs"]["gpu"]["headline"], rep["runs"]["gpu"]["reasons"][:2])
    rep = judge({**b, "cpu": ((FX / "real_cpu_fail6_importonly.xml").read_text(), 1)})
    check("F3 the REAL CPU run with the import port only (6 failed, exit 1): cpu FAIL, Part 1 FAIL, exit 1",
          rep["runs"]["cpu"]["status"] == "FAIL" and rep["runs"]["cpu"]["counts"]["failed"] == 6 and rep["verdict"] == "FAIL"
          and rep["exit"] == 1, rep["runs"]["cpu"]["headline"])
    rep = judge({**b, "nc": (all_pass((FX / "real_nc_skipped.xml").read_text()), 0)})
    check("F4 the broken decode passes all 47 (exit 0): nc NOT_CAUGHT, Part 1 FAIL", rep["runs"]["nc"]["status"] == "NOT_CAUGHT"
          and rep["verdict"] == "FAIL", rep["runs"]["nc"]["headline"])
    errs = re.sub(r'<failure message="([^"]*)">', r'<error message="\1">', b["nc"][0]).replace("</failure>", "</error>")
    errs = errs.replace('errors="0" failures="33"', 'errors="33" failures="0"', 1)
    rep = judge({**b, "nc": (errs, 1)})
    check("F5 the control's cases only ERROR (33 errors, no failure): nc INCOMPLETE (its kernel may never have run)",
          rep["runs"]["nc"]["status"] == "INCOMPLETE" and rep["verdict"] == "INCOMPLETE", rep["runs"]["nc"]["reasons"])
    for cid, label, f in (("F6", "Sol's outer totals (failures=\"1\" on <testsuites>)", outer_totals),
                          ("F7", "Sol's <failure> nested in a passing case's <system-out>", nested_failure),
                          ("F8", "Sol's UTF-16 internal-entity DTD", utf16_dtd)):
        rep = judge({**b, "gpu": (f(b["gpu"][0]), 0)})
        check(f"{cid} {label}: gpu INCOMPLETE (J), no passed count, Part 1 INCOMPLETE",
              rep["runs"]["gpu"]["status"] == "INCOMPLETE" and "passed" not in rep["runs"]["gpu"]["headline"]
              and any(r.startswith("J:") for r in rep["runs"]["gpu"]["reasons"]) and rep["exit"] == 3, rep["runs"]["gpu"]["reasons"][:1])
    dtd8 = b["gpu"][0].replace('<?xml version="1.0" encoding="utf-8"?>', '<?xml version="1.0" encoding="utf-8"?><!DOCTYPE testsuites [<!ENTITY e "x">]>', 1)
    rep = judge({**b, "gpu": (dtd8, 0)})
    check("F9 a UTF-8 internal-entity DTD after pytest's declaration: INCOMPLETE (expat refuses the DOCTYPE)",
          rep["runs"]["gpu"]["status"] == "INCOMPLETE", rep["runs"]["gpu"]["reasons"][:1])
    cases = [
        ("F10 batch_env.txt names another companion container: every run INCOMPLETE (C)",
         lambda r: (r / "batch_env.txt").write_text((r / "batch_env.txt").read_text().replace(NAME, "m0e2b_1_2"))),
        ("F11 create_state.txt lacks the companion start's resolved line: INCOMPLETE (C)",
         lambda r: (r / "create_state.txt").write_text((r / "create_state.txt").read_text().replace(f"resolved 2026-11-12T12:00:06Z companion {NAME}\n", ""))),
        ("F12 a second companion start recorded: INCOMPLETE (C)",
         lambda r: (r / "create_state.txt").write_text((r / "create_state.txt").read_text() + "pending 2026-11-12T12:00:09Z companion m0e2b_9_9\n")),
        ("F13 container_run.rc 1: INCOMPLETE (C)", lambda r: (r / "40_companion/container_run.rc").write_text("1\n")),
        ("F14 the CUDA identity is not b3a158ce: cpu and gpu INCOMPLETE (ID)", lambda r: (r / "cuda_sha256.txt").write_text("0" * 64 + "\n")),
        ("F15 the patch md5 is 79ee7d9d's: INCOMPLETE (ID)", lambda r: (r / "patch_md5.txt").write_text("79ee7d9dc2b7e5e4b5a7d0d1b9b3e3c1\n")),
        ("F16 companion_tests.md5 is not this packet's: INCOMPLETE (ID)",
         lambda r: (r / "companion_tests.md5").write_text((r / "companion_tests.md5").read_text().replace("efe49e9d", "26bdf855"))),
        ("F17 the gpu run's skipped marker: INCOMPLETE (E)", lambda r: (r / "40_companion/gpu/skipped").write_text("skipped\n")),
        ("F18 the gpu run's log empty: INCOMPLETE (L)", lambda r: (r / "40_companion/gpu/gpu.log").write_text("")),
        ("F19 the gpu cap 601 > its 600 nominal: INCOMPLETE (E)", lambda r: (r / "40_companion/gpu/cap").write_text("601\n")),
        ("F20 40_companion/not_run present: every run INCOMPLETE (E)", lambda r: (r / "40_companion/not_run").write_text("x\n")),
    ]
    for name, extra in cases:
        rep = judge(b, extra)
        st = {k: v["status"] for k, v in rep["runs"].items()}
        check(name, rep["verdict"] == "INCOMPLETE" and rep["exit"] == 3, st)
    rep = judge(b, lambda r: (r / "40_companion/nc_cuda_sha256.txt").unlink(missing_ok=True) or (r / "nc_cuda_sha256.txt").write_text(C.CUDA_SHA256 + "\n"))
    check("F21 the NC tree's CUDA identity equals the clean one (the mutation was not applied): nc INCOMPLETE (ID)",
          rep["runs"]["nc"]["status"] == "INCOMPLETE" and rep["runs"]["gpu"]["status"] == "PASS", rep["runs"]["nc"]["reasons"][:1])
    rep = judge(b, lambda r: (r / "cleanup_receipt.json").write_text('{"verified": false}\n'))
    check("F22 cleanup receipt not verified: the runs keep their status (PASS), the finding is listed",
          rep["verdict"] == "PASS" and any("cleanup receipt" in f for f in rep["findings"]), rep["findings"])
    rep = judge({**b, "gpu": (b["gpu"][0], 1)})
    check("F23 exit 1 with every case passed: gpu INCOMPLETE (R)", rep["runs"]["gpu"]["status"] == "INCOMPLETE"
          and any(r.startswith("R:") for r in rep["runs"]["gpu"]["reasons"]))
    # fail-first: companion v3's parser on Sol's reproductions (its layout, identity and inventories) says PASS
    if (V3 / "tools/desk_companion.py").exists():
        g3, c3 = v3_xml(V3 / "manifest/companion_gpu_cases.txt"), v3_xml(V3 / "manifest/companion_cpu_cases.txt")
        for cid, label, f in (("FF1", "outer totals", outer_totals), ("FF2", "nested failure", nested_failure), ("FF3", "UTF-16 DTD", utf16_dtd)):
            with tempfile.TemporaryDirectory() as td:
                r = v3_layout(Path(td), {"gpu": f(g3), "cpu": c3})
                p = subprocess.run([sys.executable, "-I", "-B", str(V3 / "tools/desk_companion.py"), "--results", str(r), "--out",
                                    str(Path(td) / "out")], capture_output=True, text=True)
            check(f"{cid} fail-first: companion v3's parser reads Sol's {label} case as PASS (exit 0); ev1's refuses it (F6-F8)",
                  p.returncode == 0 and "gpu: PASS" in p.stdout, (p.returncode, p.stdout.strip().splitlines()[:1]))
        with tempfile.TemporaryDirectory() as td:
            r = v3_layout(Path(td), {"gpu": g3, "cpu": c3})
            p = subprocess.run([sys.executable, "-I", "-B", str(V3 / "tools/desk_companion.py"), "--results", str(r), "--out",
                                str(Path(td) / "out")], capture_output=True, text=True)
        check("FF0 control: companion v3's parser reads the unmutated v3-layout fixture as PASS", p.returncode == 0, p.stdout.strip()[:120])
    n = sum(RESULTS)
    print(f"EV1_COMPANION_FIXTURES {n}/{len(RESULTS)} OK" + (f" failed={','.join(FAILED)}" if FAILED else ""))
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
