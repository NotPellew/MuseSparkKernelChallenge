#!/usr/bin/env python3
"""Fabricated stage 2b records for box/stage2b_score.py: one clean run that must PASS, and every case that must FAIL.
The expected outcome and the finding it must name are written here, never taken from the scorer. Standard library only,
no GPU, no network. Condition 2 follows serving/tools/STAGES.md md5 423953bf: patched against the FIRST stock run, at least
stock against stock; stock matching itself on no turn = NOT INFORMATIVE, never a pass on agreement. Yannic's decisions of
2026-11-06 (AskUserQuestion), asserted here: stage 2b PASSES on its other conditions while condition 2 is NOT INFORMATIVE,
with the label on the verdict (Z0, Z1); NOT INFORMATIVE is exactly 0 stock self-matches, and from 1 up patched below stock
is FAIL as written, even by chance (CF, CF1).   python3 -I -B serving/m0e_20261116_v30/tests/fixtures_stage2b.py  -> tests/out/fixtures_stage2b.log
v7: the clean records are producer-complete (every key box/stage2b_arm.py, box/make_overlay_m0e.py and box/stage2b_handoff.py
write; rehearsal 3's real records have exactly these keys), because the v7 scorer checks each record against its producer's
strict schema. M0E_SCORER_PACKET=<packet dir> runs the same fixtures against another packet's scorer (fail-first on v6).
v17 (base 297e54fd, image f832b5c3, patch 79ee7d9d): the literals below are the new pins (the 297e54fd tiny-model tools,
297e54fd's three base files) and the health limit is Yannic's 900 s (2026-11-10 19:14 UTC); every boundary case moved with
it (H1-H11, N1) and V17a-V17c are added. Against v16's scorer (M0E_SCORER_PACKET=serving/m0e_20261109_v16) these fixtures
must fail: the v16 pins are refused (tools/run_tests_v17.sh, fail-first)."""
import importlib.util
import json
import os
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
PACKET = Path(os.environ.get("M0E_SCORER_PACKET") or M0E)
spec = importlib.util.spec_from_file_location("s2b", PACKET / "box/stage2b_score.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
RESULTS = []
IMG = "/sgl-workspace/sglang/python/sglang"
OVL = "/var/tmp/m0e_weights_abc123/stage2b/overlay/python/sglang"
SO = {"srt/mem_cache/rust_tree_core/rust_tree_core.cpython-312-x86_64-linux-gnu.so": "1" * 32}
TOOLS = {  # literal (v17): serving/tools/tiny_muse_297e54fd/MD5SUMS of 2026-11-10; client.py unchanged since 2026-11-06
    "serving/tools/tiny_muse_297e54fd/make_tiny.py": "f1b882799ca7582aae2b4dcfefddbe0d",
    "serving/tools/tiny_muse_297e54fd/st_io.py": "539a6f4bce55e4dce42498f91f6804c2",
    "serving/tools/tiny_muse_297e54fd/verify_tiny.py": "b9ff570a87cc619f7eff5ee577c6f5b6",
    "serving/tools/tiny_muse_297e54fd/launch_tiny.sh": "8992c58901069dd24332dd80dc7eca00",
    "serving/tools/tiny_muse/client.py": "9d00f2b16c7a908e235ef6e8e4b593c2"}
LAUNCH = "serving/tools/tiny_muse_297e54fd/launch_tiny.sh"
LAYER = "[fast-moe] experts@0: stock Marlin (AdmissionRejected: 32 global experts: the self-test needs experts outside the rank)"
SUMMARY = "[fast-moe] EP rank 0 of 1: 2 experts layers prepared: 0 fast, 2 stock Marlin (reasons: precondition: 2)"
BASE3 = {  # v29: 297e54fd's md5s of every base file the patch modifies (manifest/base_297e54fd.md5; tools/repin_v29.py)
         "srt/environ.py": "6a95b0468100af02be6bdc4f011c0509",
         "srt/layers/muse_spark/muse_spark_fp4_moe.py": "3800ab7c0086a0d76f2e24748b2cd983",
         "srt/layers/muse_spark/muse_spark_nvfp4_moe.py": "6d1485fb472a4ebdc251bd040b5ab474",
         "srt/managers/scheduler.py": "f135314ef93971662bd89cbebe8b9298",
         "srt/models/muse_spark.py": "b78b5898ba116da155317bf6f63663a6"}
NVFP4 = "srt/layers/muse_spark/muse_spark_nvfp4_moe.py"   # v17: the quantization hook's new path (was layers/quantization/)
TINY8 = {"config.json", "generation_config.json", "hf_quant_config.json", "processor_config.json", "special_tokens_map.json",
         "tokenizer.json", "tokenizer_config.json", "model.safetensors"}   # v17 literal: make_tiny.py 297e54fd, no --draft


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def tree():
    out = {}
    for line in (M0E / "manifest/tree_m0e.md5").read_text().splitlines():
        h, rel = line.split("  ", 1)
        out[rel.split("python/sglang/", 1)[1]] = h
    return out


def ids_for(load):
    c = {"c1": 1, "c4": 4}[load]
    rng = random.Random(1234)
    return {f"{i}.{t}": [rng.randrange(8192) for _ in range(220)] for i in range(c) for t in range(3)}


def client_out(load, *, bad_line=None, n_tokens=None, summary=None):
    c = {"c1": 1, "c4": 4}[load]
    n = c * 3
    lines = ["server ok: HTTP 200, 0 B"]
    for i in range(c):
        for t in range(3):
            if bad_line and bad_line[0] == (i, t):
                lines.append(f"  req {i} turn {t}: {bad_line[1]}")
                continue
            tok = n_tokens.get((i, t), 220) if n_tokens else 220
            lines.append(f"  req {i} turn {t}: tokens {tok:3d}  ttft    5.1 ms  wall    300.0 ms  itl  1.34 ms  ids-only")
    lines.append("")
    lines.append(summary or f"{n} of {n} turns ok, 0 bad, {n * 220} tokens in 1.0s (660.0 tok/s aggregate, 660.0 tok/s/user)")
    return "\n".join(lines) + "\n"


LIBS = sorted(["/usr/bin/python3.12", "/usr/lib/x86_64-linux-gnu/libc.so.6",  # non-package files every real process maps
               "/opt/sglang/lib/python3.12/site-packages/PIL/_imaging.cpython-312-x86_64-linux-gnu.so"])   # producer: sorted(set)


def processes(root, pp):
    """Real-shaped session processes, as rehearsal 3's arm.json records them (2026-11-06, MEASURED there): the launcher's
    python and its resource_tracker carry the arm's PYTHONPATH; the renamed workers show None (setproctitle overwrites the
    environ area: tests/out/setproctitle_image_probe/); only the scheduler maps the package's TreeCore .so."""
    return [{"pid": 101, "cmdline": "python3 -m sglang.launch_server --model-path /var/tmp/m0e_w/stage2b/tiny --port 30000",
             "pythonpath": pp, "mapped": list(LIBS)},
            {"pid": 142, "cmdline": "/opt/sglang/bin/python3 -c from multiprocessing.resource_tracker import main;main(8)",
             "pythonpath": pp, "mapped": LIBS[:2]},
            {"pid": 143, "cmdline": "sglang::scheduler", "pythonpath": None,
             "mapped": sorted(LIBS + [f"{root}/{k}" for k in SO] + ["/usr/local/cuda/lib64/libcudart.so.13"])},
            {"pid": 144, "cmdline": "sglang::detokenizer", "pythonpath": None, "mapped": list(LIBS)}]


def arm_record(d, arm):
    a = d / arm
    patched = arm == "patched"
    root = OVL if patched else IMG
    t = tree()
    files = {sub: ({"image": BASE3.get(sub), "overlay": h} if patched else {"image": BASE3.get(sub)}) for sub, h in t.items()}
    return {"arm": arm, "started_utc": "2026-11-06T01:00:00Z", "ended_utc": "2026-11-06T01:08:00Z", "server_pid": 101,
            "launcher": LAUNCH, "launcher_md5": TOOLS[LAUNCH],
            "client_md5": TOOLS["serving/tools/tiny_muse/client.py"], "port": 30000,
            "pythonpath_given": str(Path(OVL).parent) if patched else None,
            "caps": {"health_s": 900.0, "client_s": 60.0, "stop_s": 90.0}, "before": {"port_open": False, "gpu_used_mib": 4},
            "health_s": 87.0 if arm != "stock_a" else 385.0,
            "clients": {load: {"cmd": ["python3", "-I", "serving/tools/tiny_muse/client.py", "--concurrency", str(c), "--turns", "3",
                                       "--save-ids", str(a / f"ids_{load}.json")], "rc": 0, "seconds": 1.2, "server_alive_after": True}
                        for load, c in (("c1", 1), ("c4", 4))},
            "proof": {"roots": {"image": IMG, **({"overlay": OVL} if patched else {})},
                      "processes": processes(root, str(Path(OVL).parent) if patched else None),
                      "mapped_package_files": [{"path": f"{root}/{k}", "md5": v} for k, v in SO.items()],
                      "tree_m0e_files": files},
            "stop": {"term_sent": True, "killed": False, "left": [], "seconds": 6.0, "server_rc": 0},
            "after": {"port_open": False, "health_after_stop": False, "gpu_used_mib": 4, "gpu_wait_s": 0.0}}


def build(root: Path):
    """A complete, clean stage 2b record set; returns a dict of the editable parts."""
    d = root / "02b_tiny"
    d.mkdir(parents=True)
    w = {"tools": dict(TOOLS), "rc": {k: "0" for k in ("container_run", "image_pkg", "make_tiny", "verify_tiny", "overlay")},
         "verify_log": "  [ok  ] ...\nverify_tiny: PASS\n",
         "tiny_before": {n: "2" * 32 for n in TINY8}, "tiny_after": None,
         "overlay": {"ok": True, "patch": "/home/okc/MuseSparkKernelChallenge/serving/m0e_20261116_v30/patch.diff",
                     "patch_md5": "8c6df265b37694a37d33a1cb352248d0", "compare_errors": [], "compare_error_count": 0, "image_pkg": IMG,
                     "image_root": str(Path(IMG).parents[1]), "overlay_pkg": OVL,
                     "so_image": dict(SO), "so_overlay": dict(SO),
                     "import_line": f"IMPORTS_OK {OVL}/__init__.py {OVL}/srt/mem_cache/rust_tree_core/extension.py "
                                    f"{OVL}/srt/layers/moe/muse_spark_wgs/admission.py True"},
         "handoff": {"utc": "2026-11-06T01:30:00Z", "container_present": False, "sglang_processes": [], "gpu_used_mib": 4,
                     "gpu_compute_apps": [], "mem_available_mib": 198000, "scratch_present": False, "dev_shm": [], "dev_shm_new": [],
                     "problems": [], "clean": True},
         "arms": {}, "image_pkg": IMG}
    for arm in S.ARMS:
        w["arms"][arm] = {"rec": arm_record(d, arm), "out": {ld: client_out(ld) for ld in ("c1", "c4")},
                          "ids": {ld: ids_for(ld) for ld in ("c1", "c4")},
                          "log": "[2026-11-06 01:00:00] server_args=...\n" + (f"[2026-11-06 01:00:20] {LAYER}\n" * 2 +
                                                                             f"[2026-11-06 01:00:21] {SUMMARY}\n" if arm == "patched" else "")
                                 + "[2026-11-06 01:01:00] The server is fired up and ready to roll!\n",
                          "not_run": None}
    return d, w


def write(d: Path, w: dict):
    (d / "tools_md5.txt").write_text("".join(f"{h}  {n}\n" for n, h in w["tools"].items()))
    for k, v in w["rc"].items():
        (d / f"{k}.rc").write_text(f"{v}\n")
    (d / "verify_tiny.log").write_text(w["verify_log"])
    (d / "tiny_md5_before.txt").write_text("".join(f"{h}  {n}\n" for n, h in sorted(w["tiny_before"].items())))
    after = w["tiny_after"] if w["tiny_after"] is not None else w["tiny_before"]
    (d / "tiny_md5_after.txt").write_text("".join(f"{h}  {n}\n" for n, h in sorted(after.items())))
    (d / "image_pkg.txt").write_text(w["image_pkg"] + "\n")
    (d / "overlay.json").write_text(json.dumps(w["overlay"]))
    if w["handoff"] is not None:
        (d / "handoff.json").write_text(json.dumps(w["handoff"]))
    for arm, x in w["arms"].items():
        a = d / arm
        a.mkdir()
        if x["not_run"]:
            (a / "not_run").write_text(x["not_run"] + "\n")
            continue
        if x["rec"] is not None:
            (a / "arm.json").write_text(json.dumps(x["rec"]))
        for ld in ("c1", "c4"):
            if x["out"].get(ld) is not None:
                (a / f"client_{ld}.out").write_text(x["out"][ld])
            if x["ids"].get(ld) is not None:
                (a / f"ids_{ld}.json").write_text(json.dumps(x["ids"][ld]))
        (a / "server.log").write_text(x["log"])


def run_case(name, want, edit=None, *, need=None, agreement=None, summary_has=(), status=None, label=None, post=None):
    """want = None: the overall verdict is NOT asserted (the rule text leaves it open); it is printed as observed.
    post(d): an edit of the written files (v7: raw-JSON cases such as a duplicate key)."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        d, w = build(root)
        if edit:
            edit(w, d)
        write(d, w)
        if post:
            post(d)
        try:
            rc = S.final(root)
        except Exception as exc:  # v6: a scorer crash is recorded as this case failing, never as a pass
            check(f"{name}: want {want or 'verdict not asserted'}" + (f" naming '{need}'" if need else ""), False,
                  f"the scorer raised {type(exc).__name__}: {str(exc)[:160]}")
            return
        score = json.loads((d / "score.json").read_text())
        got = score["verdict"]
        text = " | ".join(f"{k}: {v}" for k, v in score["findings"])
        ok = want is None or (got == want and rc == (0 if want == "STAGE 2 PASS" else 1))
        summary = (d / "SUMMARY_2b.md").read_text()
        ok = ok and all(x in summary for x in summary_has)
        if status is not None:
            ok = ok and score.get("agreement_status") == status
        if label is not None:
            ok = ok and score.get("verdict_label") == label and summary.startswith(f"# M0e stage 2b (tiny model): {label}")
        if need:
            ok = ok and need in text
        if agreement:
            ok = ok and all(score["agreement"].get(ld, {}).get(k) == v for ld, kv in agreement.items() for k, v in kv.items())
        check(f"{name}: want {want or 'verdict not asserted'}" + (f" naming '{need}'" if need else ""), ok,
              f"got {got} rc {rc}, output match {score.get('agreement_status')}: {text[:260]}")


def proc(w, arm, cmd):
    return next(q for q in w["arms"][arm]["rec"]["proof"]["processes"] if q["cmdline"].startswith(cmd))


def v4_cases():
    """Sol's v3 harness review B2 and T3's accepted rule (a)-(f) plus its additions (2026-11-06). Expected outcomes from
    STAGES.md's package condition (each server's own maps under its arm's package, never the other; PYTHONPATH as given)
    and the accepted rule: every process readable; stock carries no PYTHONPATH anywhere; a renamed worker's environment
    is unreadable after setproctitle, so None there is not evidence, but any other wrong value is; exactly one scheduler,
    whose own maps hold the arm's TreeCore .so; the aggregate equals the raw maps; mapped .so md5s are the image's."""
    tc = next(iter(SO))
    run_case("K1 Sol: the patched scheduler's PYTHONPATH /wrong/python", "STAGE 2 FAIL",
             lambda w, d: proc(w, "patched", "sglang::scheduler").update(pythonpath="/wrong/python"), need="PYTHONPATH '/wrong/python'")
    run_case("K2 Sol: the patched scheduler's maps unreadable", "STAGE 2 FAIL",
             lambda w, d: proc(w, "patched", "sglang::scheduler").update(maps="unreadable", mapped=[]), need="maps unreadable")
    run_case("K3 Sol: a stock arm's mapped TreeCore md5 wrong", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["stock_a"]["rec"]["proof"]["mapped_package_files"][0].update(md5="0" * 32),
             need="is not the image's")
    run_case("K4 T3: a stock renamed worker carrying the overlay PYTHONPATH", "STAGE 2 FAIL",
             lambda w, d: proc(w, "stock_b", "sglang::scheduler").update(pythonpath=str(Path(OVL).parent)), need="stock must have none")
    run_case("K4b T3: a stock detokenizer carrying any PYTHONPATH", "STAGE 2 FAIL",
             lambda w, d: proc(w, "stock_a", "sglang::detokenizer").update(pythonpath="/somewhere"), need="stock must have none")
    run_case("K5 the aggregate claims the overlay .so but no process maps it", "STAGE 2 FAIL",
             lambda w, d: proc(w, "patched", "sglang::scheduler").update(
                 mapped=[m for m in proc(w, "patched", "sglang::scheduler")["mapped"] if not m.startswith(OVL)]),
             need="aggregate")

    def raw_has_image(w, d):  # the patched scheduler also maps the image's .so, which the aggregate omits
        q = proc(w, "patched", "sglang::scheduler")
        q["mapped"] = sorted(q["mapped"] + [f"{IMG}/{tc}"])   # v7: kept sorted, as the producer writes it (sorted(set))
    run_case("K5b a raw map the aggregate omits (the patched scheduler also maps the image's .so)", "STAGE 2 FAIL", raw_has_image,
             need="aggregate")

    def no_scheduler(w, d):
        ps = w["arms"]["stock_b"]["rec"]["proof"]["processes"]
        ps[:] = [q for q in ps if q["cmdline"] != "sglang::scheduler"]
        q = w["arms"]["stock_b"]["rec"]["proof"]["processes"][0]
        q["mapped"] = sorted(q["mapped"] + [f"{IMG}/{tc}"])  # the aggregate stays consistent (v7: sorted, as the producer)
    run_case("K6 no sglang::scheduler process (its .so mapped by the launcher process instead)", "STAGE 2 FAIL", no_scheduler,
             need="sglang::scheduler")

    def two_schedulers(w, d):
        ps = w["arms"]["patched"]["rec"]["proof"]["processes"]
        ps.append({**proc(w, "patched", "sglang::scheduler"), "pid": 145})
    run_case("K6b two sglang::scheduler processes", "STAGE 2 FAIL", two_schedulers, need="sglang::scheduler")
    run_case("K7 a process whose command line was unreadable", "STAGE 2 FAIL",
             lambda w, d: proc(w, "stock_a", "sglang::detokenizer").update(cmdline=None), need="command line unreadable")
    run_case("K7b a process whose environment was unreadable", "STAGE 2 FAIL",
             lambda w, d: proc(w, "patched", "sglang::detokenizer").update(pythonpath="unreadable"), need="environment unreadable")

    def sched_maps_image(w, d):  # the patched scheduler runs the image's package; the aggregate agrees with the raw maps
        q = proc(w, "patched", "sglang::scheduler")
        q["mapped"] = sorted(m.replace(OVL, IMG) for m in q["mapped"])   # v7: sorted, as the producer writes it
        w["arms"]["patched"]["rec"]["proof"]["mapped_package_files"] = [{"path": f"{IMG}/{tc}", "md5": SO[tc]}]
    run_case("K9 the patched scheduler maps the image's TreeCore (raw maps and aggregate agree)", "STAGE 2 FAIL", sched_maps_image,
             need="sglang::scheduler")
    run_case("K8 control: a patched renamed worker whose environment does show the overlay path", "STAGE 2 PASS",
             lambda w, d: proc(w, "patched", "sglang::scheduler").update(pythonpath=str(Path(OVL).parent)))


def v5_cases():
    """Kimi's v4 harness review, blocker 2, and the absent-field sweep (2026-11-06). The producer always writes these keys
    (box/stage2b_arm.py: proc_record sets pythonpath on every process, main sets pythonpath_given, package_proof records an
    image md5 for every tree file, None meaning absent), so a missing key is an incomplete record, never the recorded None
    the accepted rule allows. The scheduler's own maps must hold the arm's TreeCore .so (the rule's (d), PREREG section 2),
    not just any bundled library."""
    tc = next(iter(SO))
    other = "srt/rust_extensions/_server.cpython-312-x86_64-linux-gnu.so"
    run_case("K10 Kimi: the stock_b scheduler's pythonpath key absent (not an explicit null)", "STAGE 2 FAIL",
             lambda w, d: proc(w, "stock_b", "sglang::scheduler").pop("pythonpath") and None, need="no pythonpath field")
    run_case("K11 Kimi: the patched scheduler's pythonpath key absent (not the recorded None)", "STAGE 2 FAIL",
             lambda w, d: proc(w, "patched", "sglang::scheduler").pop("pythonpath") and None, need="no pythonpath field")

    def other_so(w, d):  # Kimi: the patched scheduler maps another bundled .so with the image's md5, and no TreeCore .so
        w["overlay"]["so_image"][other] = w["overlay"]["so_overlay"][other] = "2" * 32
        q = proc(w, "patched", "sglang::scheduler")
        q["mapped"] = [f"{OVL}/{other}" if m == f"{OVL}/{tc}" else m for m in q["mapped"]]
        w["arms"]["patched"]["rec"]["proof"]["mapped_package_files"] = [{"path": f"{OVL}/{other}", "md5": "2" * 32}]
    run_case("K12 Kimi: the scheduler maps another bundled .so but no TreeCore .so", "STAGE 2 FAIL", other_so,
             need="TreeCore")

    def other_so_too(w, d):  # control: another bundled .so mapped beside the TreeCore .so is fine
        w["overlay"]["so_image"][other] = w["overlay"]["so_overlay"][other] = "2" * 32
        q = proc(w, "patched", "sglang::scheduler")
        q["mapped"] = sorted(q["mapped"] + [f"{OVL}/{other}"])   # v7: sorted, as the producer writes it
        w["arms"]["patched"]["rec"]["proof"]["mapped_package_files"].append({"path": f"{OVL}/{other}", "md5": "2" * 32})
    run_case("K12b control: another bundled .so mapped beside the TreeCore .so", "STAGE 2 PASS", other_so_too)
    run_case("K13 sweep: a tree file's image md5 key absent (it would read as 'the image lacks the new file')", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["stock_a"]["rec"]["proof"]["tree_m0e_files"]["srt/layers/moe/muse_spark_wgs/admission.py"]
             .pop("image") and None, need="no image md5 field")
    run_case("K14 sweep: a stock arm record without its pythonpath_given key", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["stock_b"]["rec"].pop("pythonpath_given") and None, need="no pythonpath_given field")
    run_case("K15 control: explicit None pythonpath on every stock process and on the patched renamed workers", "STAGE 2 PASS",
             lambda w, d: [q.update(pythonpath=None) for q in w["arms"]["stock_a"]["rec"]["proof"]["processes"]] and None)


def v6_cases():
    """Kimi's narrow re-check of v5 (2026-11-08), finding 3, and the v6 truthiness sweep. The producer's types:
    box/stage2b_arm.py writes pythonpath_given as the --pythonpath string or None, and each process's pythonpath as a
    str, None or "unreadable"; box/make_overlay_m0e.py writes ok as a bool and so_image / so_overlay as dicts. Rule
    (PREREG section 2, condition 4 (b) and (g)): the patched arm records exactly the overlay path, a stock arm exactly
    None; anything else is a package finding, never a pass and never a crash."""
    ovp = str(Path(OVL).parent)
    run_case("K16 Kimi: the patched arm's pythonpath_given is False", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["patched"]["rec"].update(pythonpath_given=False), need="PYTHONPATH given")
    run_case("K17 Kimi: the patched arm's pythonpath_given is an empty string", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["patched"]["rec"].update(pythonpath_given=""), need="PYTHONPATH given")
    run_case("K18 the patched arm's pythonpath_given is a list holding the overlay path (not a str)", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["patched"]["rec"].update(pythonpath_given=[ovp]), need="PYTHONPATH given")
    run_case("K19 control: a stock arm's pythonpath_given is an empty string", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["stock_a"]["rec"].update(pythonpath_given=""), need="PYTHONPATH given")
    run_case("K20 sweep: a patched python process records its PYTHONPATH as a list (not a str)", "STAGE 2 FAIL",
             lambda w, d: proc(w, "patched", "python3 -m sglang.launch_server").update(pythonpath=[ovp]), need="PYTHONPATH")
    run_case("K21 sweep: the overlay record's ok is the string 'false' (truthy, not True)", "STAGE 2 FAIL",
             lambda w, d: w["overlay"].update(ok="false"), need="overlay not OK")

    def so_lists(w, d):  # equal, non-empty, but lists: not the image's {rel: md5} record
        w["overlay"]["so_image"] = w["overlay"]["so_overlay"] = sorted(SO)
    run_case("K22 sweep: so_image and so_overlay are equal lists, not {path: md5} dicts", "STAGE 2 FAIL", so_lists,
             need="bundled .so")


def dup_key(path: Path, key: str):
    """Rewrite a JSON object with `key` written twice (a decoy first, then the real value): strict JSON rejects it."""
    rec = json.loads(path.read_text())
    path.write_text("{" + json.dumps(key) + ": " + json.dumps(rec[key]) + ", " + json.dumps(rec)[1:])


def v7_cases():
    """v7 (Yannic 2026-11-08, decision B): strict schemas at load. First Sol's v6 review, finding 5 (exact reproductions;
    PREREG condition 4(f): every mapped bundled .so has the image's md5; STAGES.md pass 1: every client exits 0; hygiene:
    GPU memory back at or under 1,024 MiB), then the strict-load rules (the producers' keys and types, duplicate keys).
    Every one is STAGE 2 FAIL: in stage 2b any finding fails the stage (PREREG section 2)."""
    tc = next(iter(SO))

    def unlisted(md5):
        def edit(w, d):
            m = OVL + "/srt/rust_extensions/unlisted.so"
            mpf = w["arms"]["patched"]["rec"]["proof"]["mapped_package_files"]
            mpf[:] = sorted(mpf + [{"path": m} if md5 == "absent" else {"path": m, "md5": md5}], key=lambda x: x["path"])
            q = proc(w, "patched", "sglang::scheduler")
            q["mapped"] = sorted(q["mapped"] + [m])
        return edit
    run_case("J1 Sol v6-5 unlisted_so_missing_md5: an unlisted .so mapped by the patched scheduler, its md5 key absent",
             "STAGE 2 FAIL", unlisted("absent"), need="md5")
    run_case("J1b the same unlisted .so with md5 null (the producer's None for an unreadable file)", "STAGE 2 FAIL",
             unlisted(None), need="not in the image's .so inventory")
    run_case("J1c the same unlisted .so with a valid md5 (still not in the image's .so inventory)", "STAGE 2 FAIL",
             unlisted("7" * 32), need="not in the image's .so inventory")

    def digest_missing(w, d):
        w["overlay"]["so_image"][tc] = w["overlay"]["so_overlay"][tc] = None
        for ar in w["arms"].values():
            for x in ar["rec"]["proof"]["mapped_package_files"]:
                x["md5"] = None
    run_case("J2 Sol v6-5 so_digest_missing: the TreeCore digest null in both setup inventories and every mapped record",
             "STAGE 2 FAIL", digest_missing, need="bundled .so")
    run_case("J3 Sol v6-5 client_rc_boolean: the patched c1 client rc is false", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["patched"]["rec"]["clients"]["c1"].update(rc=False), need="client exit")
    run_case("J4 Sol v6-5 overlay_count_boolean: the overlay's compare_error_count is false", "STAGE 2 FAIL",
             lambda w, d: w["overlay"].update(compare_error_count=False), need="compare_error_count")
    run_case("J5 Sol v6-5 negative_gpu_memory: the patched arm's post-stop GPU memory is -1 MiB", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["patched"]["rec"]["after"].update(gpu_used_mib=-1), need="gpu_used_mib")
    run_case("J6 a duplicate JSON key in an arm record", "STAGE 2 FAIL", post=lambda d: dup_key(d / "stock_b/arm.json", "pythonpath_given"),
             need="duplicate JSON key")
    run_case("J7 a duplicate JSON key in the overlay record", "STAGE 2 FAIL", post=lambda d: dup_key(d / "overlay.json", "ok"),
             need="duplicate JSON key")
    run_case("J8 a duplicate JSON key in an ids file", "STAGE 2 FAIL", post=lambda d: dup_key(d / "patched/ids_c4.json", "1.1"),
             need="duplicate JSON key")
    run_case("J9 a duplicate JSON key in the handoff record", "STAGE 2 FAIL", post=lambda d: dup_key(d / "handoff.json", "scratch_present"),
             need="duplicate JSON key")
    run_case("J10 a key the producer does not write, in an arm record", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["stock_a"]["rec"].update(ok=True), need="unexpected field")
    run_case("J11 a tools_md5.txt line that is not md5sum output", "STAGE 2 FAIL",
             post=lambda d: (d / "tools_md5.txt").write_text((d / "tools_md5.txt").read_text() + "OK all tools pinned\n"), need="malformed line")
    run_case("J12 a tiny model listing that names a file twice", "STAGE 2 FAIL",
             post=lambda d: (d / "tiny_md5_before.txt").write_text((d / "tiny_md5_before.txt").read_text()
                                                                  + (d / "tiny_md5_before.txt").read_text().splitlines()[0] + "\n"),
             need="listed twice")
    run_case("J13 a token id written as true in an ids file", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["stock_a"]["ids"]["c1"]["0.0"].__setitem__(0, True), need="token ids")
    run_case("J14 a process pid of 0", "STAGE 2 FAIL", lambda w, d: proc(w, "stock_b", "sglang::detokenizer").update(pid=0), need="pid")
    run_case("J15 health_s written as the int 87 (the producer writes round(seconds, 1), a float)", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["stock_b"]["rec"].update(health_s=87), need="health_s")
    run_case("J16 the handoff's gpu_used_mib false (the producer writes an int or null)", "STAGE 2 FAIL",
             lambda w, d: w["handoff"].update(gpu_used_mib=False), need="gpu_used_mib")
    run_case("J17 a process's maps not sorted and unique (the producer writes sorted(set))", "STAGE 2 FAIL",
             lambda w, d: proc(w, "patched", "sglang::scheduler")["mapped"].append(LIBS[0]), need="not sorted and unique")
    run_case("J18 the overlay's so_image digest is an uppercase md5", "STAGE 2 FAIL",
             lambda w, d: w["overlay"]["so_image"].update({tc: "A" * 32}), need="bundled .so")
    run_case("J19 the patched arm's tree record lacks its overlay md5 key", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["patched"]["rec"]["proof"]["tree_m0e_files"]["srt/environ.py"].pop("overlay") and None,
             need="no overlay md5 field")
    run_case("J20 an arm record with health_s null but no reason (neither an exit nor the health window)", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["stock_a"]["rec"].update(health_s=None), need="never_healthy_within_s")


def v9_cases():
    """v9 (Sol's v8 review, finding 3) and the limit sweep: an arm's limits are the launcher's, sealed in the scorer
    (HEALTH_MAX_S 900 in v17, was 600; HEALTH_MIN_S 60, CLIENT_S 60, STOP_S 90; box/run_m0e.sh S2B_HEALTH / S2B_CLIENT /
    S2B_STOP and its 60-s minimum), never a value read from the record. Rule: STAGES.md / PREREG section 2, "a server not
    healthy within the window (v17: 900 s) fails the arm"; the window may be clipped lower by the launcher, never raised.
    v17: every boundary case is v16's moved from 600 to 900 s (Yannic's decision, 2026-11-10 19:14 UTC)."""
    def arm_caps(health, cap, arm="patched", **caps):
        def edit(w, d):
            r = w["arms"][arm]["rec"]
            r["health_s"] = health
            r["caps"]["health_s"] = cap
            r["caps"].update(caps)
        return edit
    run_case("H1 Sol v8-3: healthy at 901 s with the record's own cap 902 s (above the sealed 900 s)", "STAGE 2 FAIL",
             arm_caps(901.0, 902.0), need="caps.health_s")
    run_case("H2 control: healthy at 901 s with cap 900 s", "STAGE 2 FAIL", arm_caps(901.0, 900.0), need="never healthy within 900")
    run_case("H3 control: healthy at 87 s with cap 900 s", "STAGE 2 PASS", arm_caps(87.0, 900.0))
    run_case("H4 control: a launcher-clipped window, healthy at 59 s with cap 60 s", "STAGE 2 PASS", arm_caps(59.0, 60.0))
    run_case("H5 control: a launcher-clipped window, healthy at 61 s with cap 60 s", "STAGE 2 FAIL", arm_caps(61.0, 60.0),
             need="never healthy within 60")
    run_case("H6 a cap of 59 s (below the launcher's 60-s minimum), healthy at 50 s", "STAGE 2 FAIL", arm_caps(50.0, 59.0),
             need="caps.health_s")
    run_case("H7 a cap of 899.5 s (not the launcher's whole seconds), healthy at 87 s", "STAGE 2 FAIL", arm_caps(87.0, 899.5),
             need="whole number")
    run_case("H8 a cap of 1000 s, healthy at 950 s", "STAGE 2 FAIL", arm_caps(950.0, 1000.0), need="caps.health_s")
    run_case("H9 the record's client cap 61 s (the launcher passes 60)", "STAGE 2 FAIL", arm_caps(87.0, 900.0, client_s=61.0),
             need="client_s")
    run_case("H10 the record's stop cap 91 s (the launcher passes 90)", "STAGE 2 FAIL", arm_caps(87.0, 900.0, stop_s=91.0),
             need="stop_s")
    run_case("H11 a stock arm healthy at 901 s with cap 902 s (every arm, not only patched)", "STAGE 2 FAIL",
             arm_caps(901.0, 902.0, arm="stock_a"), need="caps.health_s")
    # v17: the range Yannic's 900 s opens, and its edges
    run_case("V17a a cold stock_a healthy at 700 s with cap 900 s (above v16's 600, inside v17's 900)", "STAGE 2 PASS",
             arm_caps(700.0, 900.0, arm="stock_a"))
    run_case("V17b healthy at exactly 900 s with cap 900 s", "STAGE 2 PASS", arm_caps(900.0, 900.0, arm="stock_a"))
    run_case("V17c a launcher-clipped window: healthy at 700 s with cap 650 s", "STAGE 2 FAIL", arm_caps(700.0, 650.0, arm="stock_a"),
             need="never healthy within 650")
    # the sealed constants are the launcher's (a source check, so they cannot drift apart)
    sh = (M0E / "box/run_m0e.sh").read_text()
    ok = ("S2B_HEALTH=900 S2B_CLIENT=60 S2B_PROOF=30 S2B_STOP=90" in sh
          and "(( s >= S2B_ARM_MARGIN + 2 * S2B_CLIENT + S2B_PROOF + S2B_STOP + 60 ))" in sh
          and (S.HEALTH_MAX_S, S.HEALTH_MIN_S, S.CLIENT_S, S.STOP_S) == (900.0, 60.0, 60.0, 90.0)) \
        if hasattr(S, "HEALTH_MAX_S") else False
    check("H12 (source) the scorer's sealed limits equal run_m0e.sh's S2B_HEALTH / S2B_CLIENT / S2B_STOP and its 60-s minimum",
          ok)
    # other limit sites of the sweep: each a sealed constant already (one fixture each where none existed)
    run_case("L1 a client run on port 30001 (the scorer's sealed PORT is 30000)", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["stock_b"]["rec"].update(port=30001), need="port")
    run_case("L2 a token id 8192 (the sealed vocabulary is [0, 8192))", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["stock_a"]["ids"]["c1"]["0.0"].__setitem__(5, 8192), need="token ids in [0, 8192)")
    run_case("L3 GPU memory 1,025 MiB before a server starts (sealed limit 1,024)", "STAGE 2 FAIL",
             lambda w, d: w["arms"]["stock_b"]["rec"]["before"].update(gpu_used_mib=1025), need="not started fresh")
    run_case("L4 the overlay built from another patch md5 (the sealed PATCH_MD5)", "STAGE 2 FAIL",
             lambda w, d: w["overlay"].update(patch_md5="0" * 32), need="overlay built from patch")
    run_case("L4b v23: the overlay built from the v22 job's patch 79ee7d9d", "STAGE 2 FAIL",
             lambda w, d: w["overlay"].update(patch_md5="79ee7d9d931d8658f699fa49fed5a5e9"), need="overlay built from patch")
    run_case("L4e v29: the overlay built from the v28 job's patch eaeb7407 (v2e)", "STAGE 2 FAIL",
             lambda w, d: w["overlay"].update(patch_md5="eaeb74070b41fcbaa84061d684799290"), need="overlay built from patch")
    run_case("L4d v26: the overlay built from the v25 job's patch 11cb23e8 (v2d)", "STAGE 2 FAIL",
             lambda w, d: w["overlay"].update(patch_md5="11cb23e8d49abd6c166fbf2f553a08b0"), need="overlay built from patch")
    run_case("L4c v24: the overlay built from the v23 job's patch 75f5bab8 (v2c)", "STAGE 2 FAIL",
             lambda w, d: w["overlay"].update(patch_md5="75f5bab8c5508f7b3e2645d2ce5fa42a"), need="overlay built from patch")


def main() -> int:
    run_case("P0 a complete clean run (stock deterministic, all 15 turns identical in every pair)", "STAGE 2 PASS",
             agreement={"c1": {"stock_a_vs_stock_b": 3, "patched_vs_stock_a": 3, "status": "pass"},
                        "c4": {"stock_a_vs_stock_b": 12, "patched_vs_stock_b_report_only": 12, "status": "pass"}},
             summary_has=("Stage 2b is not agreement evidence",), status="c1 pass; c4 pass")

    def nondet_ok(w, d):  # stock_a vs stock_b differ in 2 of 12 turns at c4; patched equals stock_a on all and stock_b on 10
        b = w["arms"]["stock_b"]["ids"]["c4"]
        for k in ("1.2", "3.0"):
            b[k] = b[k][:100] + [(b[k][100] + 1) % 8192] + b[k][101:]
    run_case("P1 stock-vs-stock mismatch recorded correctly (10 of 12); patched vs stock_a 12 >= 10: PASS", "STAGE 2 PASS", nondet_ok,
             agreement={"c4": {"stock_a_vs_stock_b": 10, "patched_vs_stock_a": 12, "patched_vs_stock_b_report_only": 10,
                               "status": "pass"}}, summary_has=("Stage 2b is not agreement evidence",))

    def nondet_bad(w, d):  # stock_a == stock_b everywhere; patched differs from both on 4 turns at c4: 8 + 8 < 2 x 12
        p = w["arms"]["patched"]["ids"]["c4"]
        for k in ("0.0", "1.1", "2.2", "3.1"):
            p[k] = p[k][:7] + [(p[k][7] + 3) % 8192] + p[k][8:]
    run_case("N7 patched below stock's self-agreement (vs stock_a 8 < 12): FAIL, counts recorded", "STAGE 2 FAIL", nondet_bad,
             need="patched-vs-stock_a 8 < stock-vs-stock 12",
             agreement={"c4": {"stock_a_vs_stock_b": 12, "patched_vs_stock_a": 8, "patched_vs_stock_b_report_only": 8,
                               "status": "FAIL"}})

    # ---- STAGES.md 423953bf condition 2 on random weights (expected outcomes from its text; see the module docstring)
    def bump(ids, keys, at=0):
        for k in keys:
            ids[k] = ids[k][:at] + [(ids[k][at] + 1) % 8192] + ids[k][at + 1:]

    def zero_zero(w, d):  # the measured local input: stock never matches itself, patched never matches stock_a
        for ld in ("c1", "c4"):
            keys = list(w["arms"]["stock_a"]["ids"][ld])
            bump(w["arms"]["stock_b"]["ids"][ld], keys)
            bump(w["arms"]["patched"]["ids"][ld], keys, at=5)
    run_case("Z0 0 >= 0 (stock 0 of 3 and 0 of 12, patched 0): STAGE 2 PASS on the other conditions, labelled NOT INFORMATIVE "
             "at both loads and not agreement evidence; both counts recorded", "STAGE 2 PASS", zero_zero, status="not informative",
             label="STAGE 2 PASS (output match: not informative; not agreement evidence)",
             agreement={"c1": {"stock_a_vs_stock_b": 0, "patched_vs_stock_a": 0, "status": "not informative"},
                        "c4": {"stock_a_vs_stock_b": 0, "patched_vs_stock_a": 0, "status": "not informative"}},
             summary_has=("Condition 2 (output match): NOT INFORMATIVE.", "Stage 2b is not agreement evidence",
                          "c1: stock_a vs stock_b 0 of 3; patched vs stock_a 0", "c4: stock_a vs stock_b 0 of 12; patched vs stock_a 0"))

    def zero_more(w, d):  # stock 0 of 12 at c4, yet patched equals stock_a on 5: still no evidence
        keys = list(w["arms"]["stock_a"]["ids"]["c4"])
        bump(w["arms"]["stock_b"]["ids"]["c4"], keys)
        bump(w["arms"]["patched"]["ids"]["c4"], keys[5:], at=3)
    run_case("Z1 stock 0 of 12 but patched matches stock_a on 5: still NOT INFORMATIVE at c4; STAGE 2 PASS, labelled", "STAGE 2 PASS",
             zero_more, label="STAGE 2 PASS (output match: c1 pass; c4 not informative; not agreement evidence)",
             agreement={"c4": {"stock_a_vs_stock_b": 0, "patched_vs_stock_a": 5, "status": "not informative"},
                        "c1": {"stock_a_vs_stock_b": 3, "status": "pass"}}, status="c1 pass; c4 not informative")

    def chance(w, d):  # stock 3 of 12; patched, like a third stock draw, matches stock_a on 2: the rule text says FAIL
        keys = list(w["arms"]["stock_a"]["ids"]["c4"])
        bump(w["arms"]["stock_b"]["ids"]["c4"], keys[3:])
        bump(w["arms"]["patched"]["ids"]["c4"], keys[2:], at=9)
    run_case("CF a chance failure (stock 3 of 12, patched vs stock_a 2): FAIL as written, both counts recorded", "STAGE 2 FAIL",
             chance, need="patched-vs-stock_a 2 < stock-vs-stock 3 (of 12 turns)",
             agreement={"c4": {"stock_a_vs_stock_b": 3, "patched_vs_stock_a": 2, "status": "FAIL"}}, status="FAIL")

    def one_match(w, d):  # the boundary: stock matches itself on exactly 1 turn, patched on none -> FAIL, not 'not informative'
        keys = list(w["arms"]["stock_a"]["ids"]["c4"])
        bump(w["arms"]["stock_b"]["ids"]["c4"], keys[1:])
        bump(w["arms"]["patched"]["ids"]["c4"], keys, at=11)
    run_case("CF1 stock 1 of 12, patched vs stock_a 0: FAIL as written (not informative is exactly 0)", "STAGE 2 FAIL", one_match,
             need="patched-vs-stock_a 0 < stock-vs-stock 1 (of 12 turns)",
             agreement={"c4": {"stock_a_vs_stock_b": 1, "patched_vs_stock_a": 0, "status": "FAIL"}}, status="FAIL",
             label="STAGE 2 FAIL (output match: FAIL; not agreement evidence)")

    def never_healthy(w, d):
        r = w["arms"]["stock_a"]["rec"]
        r.update(health_s=None, never_healthy_within_s=900.0, clients={})
        r.pop("proof")
        w["arms"]["stock_a"]["out"] = {}
        w["arms"]["stock_a"]["ids"] = {}
    run_case("N1 a server that never gets healthy", "STAGE 2 FAIL", never_healthy, need="never healthy within 900")

    def exited(w, d):
        r = w["arms"]["stock_b"]["rec"]
        r.update(health_s=None, server_exit_before_healthy=1, clients={})
        r.pop("proof")
    run_case("N1b a server that exits before it is healthy", "STAGE 2 FAIL", exited, need="exited with 1 before it was healthy")

    def dropped(w, d):
        x = w["arms"]["stock_b"]
        x["out"]["c4"] = client_out("c4", bad_line=((2, 1), "RemoteDisconnected: Remote end closed connection without response"),
                                    summary="11 of 12 turns ok, 1 bad, 2420 tokens in 1.3s (1861.5 tok/s aggregate)")
        x["rec"]["clients"]["c4"]["rc"] = 1
        del x["ids"]["c4"]["2.1"]
    run_case("N2 a dropped connection", "STAGE 2 FAIL", dropped, need="RemoteDisconnected")

    def eleven(w, d):  # an inconsistent record: exit 0 but only 11 of 12 turns (the scorer must not trust the exit code)
        x = w["arms"]["patched"]
        x["out"]["c4"] = client_out("c4", summary="11 of 12 turns ok, 0 bad, 2420 tokens in 1.3s (x)").replace(
            "  req 3 turn 2: tokens 220  ttft    5.1 ms  wall    300.0 ms  itl  1.34 ms  ids-only\n", "")
    run_case("N3 11 of 12 turns (with exit 0)", "STAGE 2 FAIL", eleven, need="completed turns")

    def short_turn(w, d):
        x = w["arms"]["stock_a"]
        x["out"]["c1"] = client_out("c1", n_tokens={(0, 1): 219})
        x["ids"]["c1"]["0.1"] = x["ids"]["c1"]["0.1"][:219]
    run_case("N4 a wrong turn length (219 tokens)", "STAGE 2 FAIL", short_turn, need="turns not of 220 tokens")

    def short_ids_only(w, d):  # the client line says 220 but the saved ids are 219 long
        w["arms"]["stock_b"]["ids"]["c4"]["0.0"] = w["arms"]["stock_b"]["ids"]["c4"]["0.0"][:219]
    run_case("N4b saved ids shorter than 220 although the client line says 220", "STAGE 2 FAIL", short_ids_only,
             need="is not 220 token ids")

    def no_ids(w, d):
        w["arms"]["patched"]["ids"]["c1"] = None
    run_case("N5 a missing ids file", "STAGE 2 FAIL", no_ids, need="ids file missing")

    def patched_is_stock(w, d):
        r = w["arms"]["patched"]["rec"]
        r["proof"]["mapped_package_files"] = [{"path": f"{IMG}/{k}", "md5": v} for k, v in SO.items()]
    run_case("N6 the patched arm actually running stock code (its server maps the image's package)", "STAGE 2 FAIL",
             patched_is_stock, need="mapped no file of its expected package")

    def overlay_stock_bytes(w, d):
        r = w["arms"]["patched"]["rec"]
        r["proof"]["tree_m0e_files"][NVFP4]["overlay"] = BASE3[NVFP4]
    run_case("N6b the overlay holds 297e54fd's (stock) bytes of a patched file", "STAGE 2 FAIL", overlay_stock_bytes,
             need=f"overlay {NVFP4} md5")

    def stock_maps_overlay(w, d):
        r = w["arms"]["stock_b"]["rec"]
        r["proof"]["mapped_package_files"].append({"path": f"{OVL}/{next(iter(SO))}", "md5": "1" * 32})
    run_case("N6c a stock arm that maps the overlay", "STAGE 2 FAIL", stock_maps_overlay, need="files of the other package")

    def stock_pythonpath(w, d):
        w["arms"]["stock_a"]["rec"]["proof"]["processes"][0]["pythonpath"] = str(Path(OVL).parent)
    run_case("N6d a stock server with the overlay on PYTHONPATH", "STAGE 2 FAIL", stock_pythonpath, need="stock must have none")

    def third_package(w, d):  # a server that maps files of a third sglang install (neither the image's nor the overlay)
        mpf = w["arms"]["stock_b"]["rec"]["proof"]["mapped_package_files"]
        mpf[:] = sorted(mpf + [{"path": "/opt/sglang/lib/python3.12/site-packages/sglang/srt/mem_cache/x.so", "md5": "6" * 32}],
                        key=lambda x: x["path"])   # v7: sorted by path, as the producer writes it
    run_case("N6f a server mapping a third sglang package", "STAGE 2 FAIL", third_package, need="another sglang package")

    def image_has_new_file(w, d):
        w["arms"]["stock_a"]["rec"]["proof"]["tree_m0e_files"]["srt/layers/moe/muse_spark_wgs/admission.py"]["image"] = "3" * 32
    run_case("N6e the image package already holds M0e's new files", "STAGE 2 FAIL", image_has_new_file, need="has the new file")

    def no_summary(w, d):
        w["arms"]["patched"]["log"] = w["arms"]["patched"]["log"].replace(f"[2026-11-06 01:00:21] {SUMMARY}\n", "")
    run_case("N8 a missing summary line", "STAGE 2 FAIL", no_summary, need="want exactly one per-rank summary")

    def dup_summary(w, d):
        w["arms"]["patched"]["log"] += f"[2026-11-06 01:00:22] {SUMMARY}\n"
    run_case("N8b a duplicated summary line", "STAGE 2 FAIL", dup_summary, need="want exactly one per-rank summary")

    def surprise_fast(w, d):
        x = w["arms"]["patched"]
        x["log"] = ("[2026-11-06 01:00:00] server_args=...\n"
                    "[2026-11-06 01:00:20] [fast-moe] experts@0: fast path, prmt=1 sc6=1, build 84.0s, repack+verify 0.20s, checks 0.30s, ok\n"
                    f"[2026-11-06 01:00:20] {LAYER}\n"
                    "[2026-11-06 01:00:21] [fast-moe] EP rank 0 of 1: 2 experts layers prepared: 1 fast, 1 stock Marlin "
                    "(reasons: precondition: 1)\n")
    run_case("N9 a surprise fast layer", "STAGE 2 FAIL", surprise_fast, need="SURPRISE FAST LAYER")

    def wrong_reason(w, d):
        w["arms"]["patched"]["log"] = w["arms"]["patched"]["log"].replace(
            "32 global experts: the self-test needs experts outside the rank", "needs an SM90 device (the WGS build is sm_90a wgmma)")
    run_case("N10 every layer stock, but for another reason than _check_ep", "STAGE 2 FAIL", wrong_reason,
             need="want 2 per-layer refusals by _check_ep")

    def import_failed(w, d):
        w["arms"]["patched"]["log"] += "[2026-11-06 01:00:19] [fast-moe] import failed; stock Marlin\n"
    run_case("N10b an M0e import failure in the patched log", "STAGE 2 FAIL", import_failed, need="unexpected [fast-moe] lines")

    def stock_has_fastmoe(w, d):
        w["arms"]["stock_b"]["log"] += f"[2026-11-06 01:00:21] {SUMMARY}\n"
    run_case("N11 a stock server printing [fast-moe] lines", "STAGE 2 FAIL", stock_has_fastmoe, need="it ran patched code")

    def verify_fail(w, d):
        w["verify_log"] = "verify_tiny: 2 FAILED\n"
        w["rc"]["verify_tiny"] = "1"
    run_case("N12 verify_tiny not PASS", "STAGE 2 FAIL", verify_fail, need="verify_tiny")

    def overlay_refused(w, d):
        w["overlay"].update(ok=False, error="RuntimeError: overlay != reviewed tree", compare_error_count=3)
        w["rc"]["overlay"] = "1"
    run_case("N13 the overlay refused (image package differs from 297e54fd)", "STAGE 2 FAIL", overlay_refused, need="overlay not OK")

    def so_differ(w, d):
        w["overlay"]["so_overlay"] = {k: "9" * 32 for k in SO}
    run_case("N13b the overlay's .so files are not the image's", "STAGE 2 FAIL", so_differ, need="bundled .so")

    def tool_changed(w, d):
        w["tools"]["serving/tools/tiny_muse/client.py"] = "b" * 32
    run_case("N14 client.py is not the pinned bytes", "STAGE 2 FAIL", tool_changed, need="client.py md5")

    def model_changed(w, d):
        w["tiny_after"] = {**w["tiny_before"], "model.safetensors": "4" * 32}
    run_case("N15 the tiny model changed during stage 2b", "STAGE 2 FAIL", model_changed, need="tiny model changed")

    def extra_model_file(w, d):
        w["tiny_before"]["extra.bin"] = "5" * 32
    run_case("N15b the tiny model dir has an unplanned file", "STAGE 2 FAIL", extra_model_file, need="tiny model files")

    for label, field, value, need in (("GPU memory still used after the teardown", "gpu_used_mib", 70000, "GPU not free"),
                                      ("the stage 2b container still present", "container_present", True, "container present"),
                                      ("an SGLang process still alive", "sglang_processes", [{"pid": 7, "cmdline": "sglang::scheduler"}],
                                       "SGLang processes alive"),
                                      ("host memory still held (a left-behind 133-GB host KV pool)", "mem_available_mib", 66000,
                                       "MemAvailable"),
                                      ("the tiny model and overlay still on disk", "scratch_present", True, "scratch")):
        def handoff(w, d, field=field, value=value):
            w["handoff"][field] = value
        run_case(f"N16 handoff: {label}", "STAGE 2 FAIL", handoff, need=need)

    def no_handoff(w, d):
        w["handoff"] = None
    run_case("N16b no handoff record", "STAGE 2 FAIL", no_handoff, need="no handoff record")

    def arm_skipped(w, d):
        w["arms"]["patched"]["not_run"] = "not run: arm stock_b failed its stage 2b checks"
    run_case("N17 an arm not run", "STAGE 2 FAIL", arm_skipped, need="not_run")

    def not_stopped(w, d):
        w["arms"]["stock_a"]["rec"]["stop"]["left"] = [4242]
    run_case("N18 a server not stopped (a process of its session left)", "STAGE 2 FAIL", not_stopped, need="server not stopped")

    def not_fresh(w, d):
        w["arms"]["stock_b"]["rec"]["before"]["port_open"] = True
    run_case("N18b a server not started fresh (port already answering)", "STAGE 2 FAIL", not_fresh, need="not started fresh")

    def client_timeout(w, d):
        w["arms"]["stock_a"]["rec"]["clients"]["c4"]["rc"] = "timeout"
        w["arms"]["stock_a"]["out"]["c4"] = ""
    run_case("N19 a client run killed by its timeout", "STAGE 2 FAIL", client_timeout, need="client exit timeout")

    def extra_key(w, d):
        w["arms"]["stock_b"]["ids"]["c4"]["4.0"] = w["arms"]["stock_b"]["ids"]["c4"]["0.0"]
    run_case("N20 an unplanned turn in the ids file", "STAGE 2 FAIL", extra_key, need="ids keys")

    def wrong_cmd(w, d):
        w["arms"]["stock_a"]["rec"]["clients"]["c1"]["cmd"][4] = "2"
    run_case("N21 a client command that is not STAGES.md's", "STAGE 2 FAIL", wrong_cmd, need="is not STAGES.md's")

    def fake_launcher(w, d):
        w["arms"]["patched"]["rec"]["launcher"] = "tests/fake_launch.sh"
    run_case("N22 a non-pinned launcher (the test-only option used in production)", "STAGE 2 FAIL", fake_launcher,
             need="not the pinned launch_tiny.sh")

    def patched_no_pythonpath(w, d):
        w["arms"]["patched"]["rec"]["pythonpath_given"] = None
    run_case("N23 the patched arm started without the overlay's PYTHONPATH", "STAGE 2 FAIL", patched_no_pythonpath,
             need="PYTHONPATH given")

    def no_record(w, d):
        w["arms"]["stock_a"]["rec"] = None
    run_case("N24 an arm with no record at all", "STAGE 2 FAIL", no_record, need="no arm record")

    v4_cases()
    v5_cases()
    v6_cases()
    v7_cases()
    v9_cases()
    n = sum(RESULTS)
    print(f"M0E_STAGE2B_FIXTURES {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
