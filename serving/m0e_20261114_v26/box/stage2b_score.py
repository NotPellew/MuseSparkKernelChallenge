#!/usr/bin/env python3
"""Fail-closed scorer for stage 2b (serving/tools/STAGES.md, pinned at md5 423953bf33c22c608fd038c094aba3ed;
PREREG_m0e.md section 2). Standard library only. Every expectation is written here from STAGES.md and the patch source,
never taken from a producer's conclusion.

  python3 -I stage2b_score.py arm   --results DIR --arm stock_a|stock_b|patched   per-arm gate (exit 0 clean, 1 not)
  python3 -I stage2b_score.py final --results DIR                                -> 02b_tiny/score.json, SUMMARY_2b.md

PASS needs all of:
  setup   the five tiny-model tools have the pinned md5s (v17: four of serving/tools/tiny_muse_297e54fd, client.py of
          serving/tools/tiny_muse); container 2b ran; make_tiny and verify_tiny exited 0 and
          verify_tiny printed "verify_tiny: PASS"; the model dir has exactly the files of TINY_FILES (v17: eight), unchanged
          after the three arms;
          the overlay is OK: this patch md5, no difference from the reviewed tree, its bundled .so files equal the image's,
          and the import check names the overlay.
  STAGES 1  every arm at both loads: client.py exit 0, "3 of 3" / "12 of 12" turns ok, 0 bad; every planned turn line
          "tokens 220" and nothing else; the ids file holds exactly the planned turns, 220 ids each.
  STAGES 2  at each load, as STAGES.md now words it: identical(patched, stock_a) ("patched against the first stock run")
          >= identical(stock_a, stock_b). Never a bare bit-identity bar. Both counts are always recorded, and
          identical(patched, stock_b) too, report only. If stock matched itself on no turn, the rule gives no evidence:
          that load is NOT INFORMATIVE (neither a pass nor a fail of this condition, never a pass on agreement).
          Yannic 2026-11-06 (AskUserQuestion): stage 2b may PASS on its other conditions while condition 2 is NOT
          INFORMATIVE, with that label on the verdict; NOT INFORMATIVE is exactly 0 stock self-matches; from 1 up, patched
          below stock is FAIL as written, even by chance, and goes to Yannic with no rerun.
          Random-weight stock has matched itself on 0 of 3 / 0 of 12 (RTX 5070 Ti) and 0 of 80 (H200) turns, MEASURED.
          No stage 2b verdict is agreement evidence (real output agreement is first evidenced at stage 4).
  STAGES 3  the patched log states the per-rank summary with fast and stock counts and reasons, and it is what M0e must do
          on tiny at TP1 / EP1: both experts layers stock, refused by _check_ep ("32 global experts: the self-test needs
          experts outside the rank"), 0 fast. A fast layer here is a FAIL to be explained, not a pass. Stock logs carry no
          [fast-moe] line at all.
  package each server's own mapped files (/proc/<pid>/maps) lie under the image's package for stock arms and under the
          overlay for the patched arm, never the other; the 17 patched files have tree_m0e.md5's bytes in the overlay; in
          the image the 5 modified ones have 297e54fd's bytes (v26; v16: a55ab7d5's) and the 12 new ones are absent;
          PYTHONPATH as given.
  hygiene every server started on a free port and an idle GPU, was stopped (no process of its session left, port closed,
          GPU memory back under 1,024 MiB); after the teardown the handoff record is clean (stage2b_handoff.py).
  schema  v7 (Yannic 2026-11-08, decision B): every JSON record the verdict reads (overlay.json, each arm.json, each ids
          file, handoff.json) is checked ONCE at load against the strict schema of its producer (box/strict_schema.py;
          box/make_overlay_m0e.py, box/stage2b_arm.py, serving/tools/tiny_muse/client.py, box/stage2b_handoff.py): duplicate
          keys, required keys, no unknown key, exact types (a bool is never an int), value domains. A violation is a
          finding (STAGE 2 FAIL) and the record is withheld: no decision reads it. The md5 listings are parsed strictly too.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
_spec = importlib.util.spec_from_file_location("m0e_strict_schema", HERE / "strict_schema.py")  # pinned beside this file
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)
REJ = SC.REJ
PATCH_MD5 = "eaeb74070b41fcbaa84061d684799290"   # v26: the v2e patch (v2d + the large-call path; host-side only)
# v17: the 297e54fd tiny-model tools (serving/tools/tiny_muse_297e54fd/MD5SUMS and REPORT.md section 6); client.py unchanged
TOOLS = {"serving/tools/tiny_muse_297e54fd/make_tiny.py": "f1b882799ca7582aae2b4dcfefddbe0d",
         "serving/tools/tiny_muse_297e54fd/st_io.py": "539a6f4bce55e4dce42498f91f6804c2",
         "serving/tools/tiny_muse_297e54fd/verify_tiny.py": "b9ff570a87cc619f7eff5ee577c6f5b6",
         "serving/tools/tiny_muse_297e54fd/launch_tiny.sh": "8992c58901069dd24332dd80dc7eca00",
         "serving/tools/tiny_muse/client.py": "9d00f2b16c7a908e235ef6e8e4b593c2"}
LAUNCHER = "serving/tools/tiny_muse_297e54fd/launch_tiny.sh"
ARMS = ("stock_a", "stock_b", "patched")
LOADS = {"c1": 1, "c4": 4}
TURNS, TOKENS, VOCAB, PORT = 3, 220, 8192, 30000
TINY_FILES = {"config.json", "generation_config.json", "hf_quant_config.json", "processor_config.json",  # v17: make_tiny 297e54fd
              "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"}
GPU_FREE_MIB, MEM_AVAILABLE_MIB = 1024, 180000
# v9 (Sol's v8 review, finding 3): the arm's limits are SEALED here, never read from a record. box/run_m0e.sh passes the
# driver --health-s = its clipped health window, at most S2B_HEALTH = 900 and at least 60 (the launcher runs no arm with
# less: `(( s >= S2B_ARM_MARGIN + 2 * S2B_CLIENT + S2B_PROOF + S2B_STOP + 60 ))`), always a whole number of seconds;
# --client-s S2B_CLIENT = 60 and --stop-s S2B_STOP = 90 (tests/fixtures_stage2b.py H12 checks these against run_m0e.sh).
# v17: 900 s (was 600; Yannic 2026-11-10 19:14 UTC: the new image runs a FlashInfer autotune before graph capture)
HEALTH_MAX_S, HEALTH_MIN_S, CLIENT_S, STOP_S = 900.0, 60.0, 60.0, 90.0
LAYER_LINE = "[fast-moe] experts@0: stock Marlin (AdmissionRejected: 32 global experts: the self-test needs experts outside the rank)"
SUMMARY_LINE = "[fast-moe] EP rank 0 of 1: 2 experts layers prepared: 0 fast, 2 stock Marlin (reasons: precondition: 2)"
SUMMARY_RE = re.compile(r"\[fast-moe\] (.+?): (\d+) experts layers prepared: (\d+) fast, (\d+) stock Marlin \(reasons: (.*)\)")
BASE_MODIFIED = {  # v26: 297e54fd's md5s of the base files the patch modifies (manifest/tree_m0e.md5's paths present in
                 # manifest/base_297e54fd.md5; tools/repin_v26.py), v2e's five
                 "srt/environ.py": "6a95b0468100af02be6bdc4f011c0509",
                 "srt/layers/muse_spark/muse_spark_fp4_moe.py": "3800ab7c0086a0d76f2e24748b2cd983",
                 "srt/layers/muse_spark/muse_spark_nvfp4_moe.py": "6d1485fb472a4ebdc251bd040b5ab474",
                 "srt/managers/scheduler.py": "f135314ef93971662bd89cbebe8b9298",
                 "srt/models/muse_spark.py": "b78b5898ba116da155317bf6f63663a6"}
TURN_RE = re.compile(r"^  req (\d+) turn (\d+): (.*)$")
PKG_RE = re.compile(r"/(?:python|site-packages|dist-packages)/sglang/")  # the producer's own selection (stage2b_arm.py)
SCHEDULER = "sglang::scheduler"  # SGLang's setproctitle name for the worker that loads the model (scheduler.py:5882)
TREECORE = "srt/mem_cache/rust_tree_core"  # the bundled Rust TreeCore .so lives here (box/make_overlay_m0e.py TREECORE)
TOK_RE = re.compile(r"^tokens\s+(\d+)\s+ttft ")
SUM_RE = re.compile(r"^(\d+) of (\d+) turns ok, (\d+) bad, (\d+) tokens in ")
SO_REL = re.compile(r"(?!/)(?!\.\./)(?!.*/\.\./)[^\0]+\.so")   # a bundled .so, relative to its package root


def read_text(p: Path):
    try:
        return p.read_text(errors="replace")
    except OSError:
        return None


def tree_m0e() -> dict:
    out = {}
    for line in (M0E / "manifest/tree_m0e.md5").read_text().splitlines():
        h, rel = line.split("  ", 1)
        out[rel.split("python/sglang/", 1)[1]] = h
    return out


# ------------------------------------------------------------------------------------------------ v7 schemas (producers)
def overlay_schema():
    """box/make_overlay_m0e.py: rec = {patch, patch_md5, ok False}; then image_pkg, image_root; after the compare,
    compare_errors (<= 50) and compare_error_count; on success overlay_pkg, import_line, so_image, so_overlay and ok True;
    on any exception an error string instead (and ok stays False)."""
    so_map = SC.Map(SC.Str(pattern=SO_REL, desc="a .so path relative to the package", name="the overlay's bundled .so path"),
                    SC.Md5(name="the overlay's bundled .so md5"), min_n=1, name="the overlay's bundled .so files")
    common = {"patch": SC.Str(absolute=True), "patch_md5": SC.Md5()}
    ok = SC.Obj(req={**common, "ok": SC.Bool(const=True), "image_pkg": SC.Str(absolute=True), "image_root": SC.Str(absolute=True),
                     "compare_errors": SC.List(SC.Str(), n=0), "compare_error_count": SC.Int(lo=0, hi=0),
                     "overlay_pkg": SC.Str(absolute=True), "import_line": SC.Str(nonempty=True), "so_image": so_map,
                     "so_overlay": so_map})
    refused = SC.Obj(req={**common, "ok": SC.Bool(const=False), "error": SC.Str(nonempty=True)},
                     opt={"image_pkg": SC.Str(absolute=True), "image_root": SC.Str(absolute=True),
                          "compare_errors": SC.List(SC.Str(), max_n=50), "compare_error_count": SC.Int(lo=0)})
    return SC.Switch(lambda v: ok if v.get("ok") is True else refused)


def arm_schema(arm: str):
    """box/stage2b_arm.py main() and package_proof() (byte-identical since v3; rehearsal 3's real records have this shape)."""
    patched = arm == "patched"
    abspath = SC.Str(absolute=True)
    md5n = SC.OneOf(SC.Md5(), SC.Null())           # md5() returns None for an unreadable file
    proc = SC.Check(SC.Obj(req={"pid": SC.Int(lo=1), "cmdline": SC.OneOf(SC.Str(), SC.Null()),
                                "pythonpath": SC.OneOf(SC.Str(), SC.Null(), name="PYTHONPATH"),  # "unreadable" is a str
                                "mapped": SC.Check(SC.List(abspath),
                                                   lambda v: None if v == sorted(set(v)) else "not sorted and unique")},
                           opt={"maps": SC.Const("unreadable")}),
                    # a live process always maps its own executable: an empty list only beside maps "unreadable"
                    lambda q: None if q["mapped"] or q.get("maps") == "unreadable" else "no mapped file although maps were read")
    mpf = SC.Check(SC.List(SC.Obj(req={"path": abspath, "md5": md5n})),
                   lambda v: None if [x["path"] for x in v] == sorted({x["path"] for x in v}) else "paths not sorted and unique")
    tree_entry = SC.Obj(req={"image": SC.OneOf(SC.Md5(), SC.Null(), name="image md5", missing_name="image md5"),
                             **({"overlay": SC.OneOf(SC.Md5(), SC.Null(), name="overlay md5", missing_name="overlay md5")}
                                if patched else {})})
    proof = SC.Obj(req={"roots": SC.Obj(req={"image": abspath, **({"overlay": abspath} if patched else {})}),
                        "processes": SC.Check(SC.List(proc, min_n=1), lambda v: None if len({q.get("pid") for q in v}) == len(v)
                                              else "a pid recorded twice"), "mapped_package_files": mpf,
                        "tree_m0e_files": SC.Map(SC.Str(nonempty=True), tree_entry, min_n=1)})
    client = SC.Obj(req={"cmd": SC.List(SC.Str(), min_n=1), "rc": SC.OneOf(SC.Int(), SC.Const("timeout"), name="client exit"),
                         "seconds": SC.Float(lo=0.0), "server_alive_after": SC.Bool()})
    base = {"arm": SC.Const(arm), "started_utc": SC.Utc(), "ended_utc": SC.Utc(), "launcher": SC.Str(nonempty=True),
            "launcher_md5": md5n, "client_md5": md5n, "port": SC.Int(lo=1, hi=65535),
            "pythonpath_given": SC.OneOf(SC.Str(absolute=True), SC.Null(), name="PYTHONPATH given"),
            "caps": SC.Obj(req={"health_s": SC.Check(SC.Float(lo=HEALTH_MIN_S, hi=HEALTH_MAX_S),
                                                     lambda v: None if v.is_integer() else "not a whole number of seconds"),
                                "client_s": SC.Const(CLIENT_S), "stop_s": SC.Const(STOP_S)}),   # v9: the launcher's values
            "before": SC.Obj(req={"port_open": SC.Bool(), "gpu_used_mib": SC.OneOf(SC.Int(lo=0), SC.Null())}),
            "server_pid": SC.Int(lo=1),
            "stop": SC.Obj(req={"term_sent": SC.Bool(), "killed": SC.Bool(), "seconds": SC.Float(lo=0.0),
                                "left": SC.List(SC.Int(lo=1)), "server_rc": SC.OneOf(SC.Int(), SC.Null())}),
            "after": SC.Obj(req={"port_open": SC.Bool(), "health_after_stop": SC.Bool(),
                                 "gpu_used_mib": SC.OneOf(SC.Int(lo=0), SC.Null()), "gpu_wait_s": SC.Float(lo=0.0)})}
    # launch_tiny.sh execs python (exec "$PY" -m sglang.launch_server), so the session leader (server_pid) is the launcher
    # process itself and package_proof records it with the rest of the session (rehearsal 3: pid 262 / 890, MEASURED)
    leader = lambda v: None if any(q.get("pid") == v.get("server_pid") and "sglang.launch_server" in (q.get("cmdline") or "")  # noqa: E731
                                   for q in v["proof"]["processes"] if isinstance(q, dict)) \
        else "the session leader (server_pid) is not among the recorded processes as the sglang.launch_server process"
    healthy = SC.Check(SC.Obj(req={**base, "health_s": SC.Float(gt=0.0),
                                   "clients": SC.Obj(req={"c1": client, "c4": client}), "proof": proof}), leader)
    exited = SC.Obj(req={**base, "health_s": SC.Null(), "clients": SC.Obj(), "server_exit_before_healthy": SC.Int()})
    never = SC.Obj(req={**base, "health_s": SC.Null(), "clients": SC.Obj(), "never_healthy_within_s": SC.Float(gt=0.0)})
    return SC.Switch(lambda v: healthy if v.get("health_s") is not None else exited if "server_exit_before_healthy" in v
                     else never)


def ids_schema():
    """serving/tools/tiny_muse/client.py --save-ids: {"<req>.<turn>": output_ids} (json.dump, sort_keys); a turn's
    output_ids is the server's list of token ids, or null when the response had none."""
    return SC.Map(SC.Str(pattern=r"\d+\.\d+", desc="a '<req>.<turn>' key"),
                  SC.OneOf(SC.List(SC.Int(lo=0)), SC.Null(), name="token ids"))


def handoff_schema():
    """box/stage2b_handoff.py check: facts() plus dev_shm_new, problems and clean (its own conclusions, never trusted)."""
    nl = lambda node: SC.OneOf(node, SC.Null())  # noqa: E731  (a fact the producer could not read is None)
    return SC.Obj(req={"utc": SC.Utc(), "container_present": nl(SC.Bool()),
                       "sglang_processes": SC.List(SC.Obj(req={"pid": SC.Int(lo=1), "cmdline": SC.Str()})),
                       "gpu_used_mib": nl(SC.Int(lo=0)), "gpu_compute_apps": nl(SC.List(SC.Str(nonempty=True))),
                       "mem_available_mib": nl(SC.Int(lo=0)), "scratch_present": SC.Bool(), "dev_shm": nl(SC.List(SC.Str())),
                       "dev_shm_new": nl(SC.List(SC.Str())), "problems": SC.List(SC.Str()), "clean": SC.Bool()})


def load(p: Path, schema, label: str, problems: list, kind: str = "schema"):
    """ONE strict load: None if the file is absent, REJ if it is unreadable, not JSON, has a duplicate key or violates
    its producer's schema (each violation is a finding), else the validated value."""
    status, v, why = SC.load_json(p)
    if status == "missing":
        return None
    if status != "ok":
        problems.append((kind, f"{label}: unreadable or not strict JSON ({why})"))
        return REJ
    bad = schema.validate(v)
    if bad:
        problems += [(kind, f"{label}: {path}: {msg}" if path else f"{label}: {msg}") for _, path, msg, _ in bad]
        return REJ
    return v


def md5_listing(text, label: str, problems: list) -> dict:
    """md5sum output, strictly (v7): every nonblank line '<32 hex>  <name>', no name twice; anything else is a finding."""
    out = {}
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r"([0-9a-f]{32})  (\S(?:.*\S)?)", line)
        if not m:
            problems.append(("listing", f"{label}: malformed line {line[:100]!r}"))
        elif m.group(2) in out:
            problems.append(("listing", f"{label}: {m.group(2)} listed twice"))
        else:
            out[m.group(2)] = m.group(1)
    return out


def rc_text(d: Path, step: str) -> str:
    return (read_text(d / f"{step}.rc") or "missing").strip()


# ------------------------------------------------------------------------------------------------ setup
def setup(d: Path) -> tuple:
    """(problems, facts): facts carry the two package roots and the overlay's .so md5s for the arm checks."""
    p, f = [], {}
    tools = md5_listing(read_text(d / "tools_md5.txt"), "tools_md5.txt", p)
    for name, want in TOOLS.items():
        if tools.get(name) != want:
            p.append(("setup", f"{name} md5 {tools.get(name)} is not the pinned {want}"))
    if set(tools) - set(TOOLS):
        p.append(("setup", f"tools_md5.txt lists unplanned files {sorted(set(tools) - set(TOOLS))}"))
    for step in ("container_run", "image_pkg", "make_tiny", "verify_tiny", "overlay"):
        rc = rc_text(d, step)
        if rc != "0":
            p.append(("setup", f"{step} exit {rc}"))
    if "verify_tiny: PASS" not in (read_text(d / "verify_tiny.log") or "").splitlines():
        p.append(("setup", "verify_tiny did not print 'verify_tiny: PASS'"))
    before = md5_listing(read_text(d / "tiny_md5_before.txt"), "tiny_md5_before.txt", p)
    if set(before) != TINY_FILES:
        p.append(("model", f"tiny model files {sorted(before)} != {sorted(TINY_FILES)}"))
    f["tiny_md5_before"] = before
    image_pkg = (read_text(d / "image_pkg.txt") or "").strip()
    if not (image_pkg.startswith("/") and "\n" not in image_pkg):
        p.append(("setup", f"image package {image_pkg!r} is not one absolute path"))
    ov = load(d / "overlay.json", overlay_schema(), "overlay not OK: overlay.json", p)
    opkg, si = "", {}
    if ov is None:
        p.append(("setup", "overlay not OK: no overlay record"))
    elif ov is not REJ:
        if ov["ok"] is not True:
            p.append(("setup", f"overlay not OK: {ov['error']}"))
        if ov["patch_md5"] != PATCH_MD5:
            p.append(("setup", f"overlay built from patch {ov['patch_md5']}, not {PATCH_MD5}"))
        if ov["ok"] is True:
            if ov["image_pkg"] != image_pkg:
                p.append(("setup", f"image package {image_pkg!r} vs overlay record {ov['image_pkg']!r}"))
            if ov["image_root"] != os.path.dirname(os.path.dirname(ov["image_pkg"])):   # make_overlay_m0e.py: <root>/python/sglang
                p.append(("setup", f"overlay record's image root {ov['image_root']!r} is not its package's repo root"))
            opkg = ov["overlay_pkg"]
            if opkg == image_pkg or opkg.startswith(image_pkg + "/") or image_pkg.startswith(opkg + "/"):
                p.append(("setup", f"overlay package {opkg!r} is not a separate absolute root"))
            if ov["so_image"] != ov["so_overlay"]:
                p.append(("setup", "the overlay's bundled .so files are not exactly the image's"))
            else:
                si = ov["so_image"]
            line = ov["import_line"]
            if not (line.startswith("IMPORTS_OK ") and len(line.split()) > 1 and line.split()[1].startswith(opkg + "/")
                    and line.endswith(" True")):
                p.append(("setup", f"overlay import check {line[:160]!r} does not resolve to the overlay"))
    f.update(image_pkg=image_pkg, overlay_pkg=opkg, so_image=si)
    return p, f


# ------------------------------------------------------------------------------------------------ one arm
def client_problems(arm: str, load_: str, out_text, rc, ids) -> list:
    c = LOADS[load_]
    planned = {(i, t) for i in range(c) for t in range(TURNS)}
    p = []
    if not (type(rc) is int and rc == 0):   # v7: exactly the int 0 (the producer writes an int or "timeout")
        p.append(("client", f"{arm} {load_}: client exit {rc}"))
    lines = (out_text or "").splitlines()
    if not lines or not lines[0].startswith("server ok: HTTP 200"):
        p.append(("client", f"{arm} {load_}: no 'server ok: HTTP 200' line"))
    seen = {}
    for ln in lines:
        m = TURN_RE.match(ln)
        if not m:
            continue
        k = (int(m.group(1)), int(m.group(2)))
        t = TOK_RE.match(m.group(3))
        if t is None:
            p.append(("turns", f"{arm} {load_}: turn {k}: {m.group(3)[:120]}"))
            continue
        if k in seen:
            p.append(("turns", f"{arm} {load_}: turn {k} reported twice"))
        seen[k] = int(t.group(1))
    if set(seen) != planned:
        p.append(("turns", f"{arm} {load_}: completed turns {sorted(seen)} != the planned {len(planned)}"))
    bad_len = {k: v for k, v in seen.items() if v != TOKENS}
    if bad_len:
        p.append(("turns", f"{arm} {load_}: turns not of {TOKENS} tokens: {bad_len}"))
    sums = [SUM_RE.match(ln) for ln in lines if SUM_RE.match(ln)]
    want = (len(planned), len(planned), 0, len(planned) * TOKENS)
    if len(sums) != 1 or tuple(int(x) for x in sums[0].groups()) != want:
        got = [s.group(0) for s in sums]
        p.append(("client", f"{arm} {load_}: summary {got} != '{want[0]} of {want[1]} turns ok, 0 bad, {want[3]} tokens'"))
    if ids is None:
        p.append(("ids", f"{arm} {load_}: ids file missing or not a JSON object"))
    elif ids is not REJ:  # a rejected ids file is already a schema finding
        keys = {f"{i}.{t}" for i, t in planned}
        if set(ids) != keys:
            p.append(("ids", f"{arm} {load_}: ids keys {sorted(ids)} != {sorted(keys)}"))
        for k, v in ids.items():
            if not (isinstance(v, list) and len(v) == TOKENS and all(0 <= x < VOCAB for x in v)):
                p.append(("ids", f"{arm} {load_}: turn {k} is not {TOKENS} token ids in [0, {VOCAB})"))
    return p


def log_problems(arm: str, log) -> list:
    if log is None:
        return [("log", f"{arm}: no server log")]
    fm = [ln for ln in log.splitlines() if "[fast-moe]" in ln]
    if arm != "patched":
        return [("log", f"{arm}: a stock server printed [fast-moe] lines (it ran patched code): {fm[:2]}")] if fm else []
    p = []
    fast = [ln for ln in fm if "fast path" in ln]
    sums = [SUMMARY_RE.search(ln) for ln in fm if SUMMARY_RE.search(ln)]
    if fast or any(int(s.group(3)) > 0 for s in sums):
        p.append(("log", "SURPRISE FAST LAYER on tiny: M0e cannot take the fast path here (_check_ep refuses 32 global "
                         f"experts); this is a failure to explain, not a pass: {(fast or [s.group(0) for s in sums])[:2]}"))
    layer_lines = [ln for ln in fm if LAYER_LINE in ln]
    summary_lines = [ln for ln in fm if SUMMARY_LINE in ln]
    if len(summary_lines) != 1 or len(sums) != 1:
        p.append(("log", f"patched: want exactly one per-rank summary '{SUMMARY_LINE}', found {[s.group(0) for s in sums]}"))
    if len(layer_lines) != 2:
        p.append(("log", f"patched: want 2 per-layer refusals by _check_ep, found {len(layer_lines)}"))
    other = [ln for ln in fm if LAYER_LINE not in ln and SUMMARY_LINE not in ln]
    if other:
        p.append(("log", f"patched: unexpected [fast-moe] lines (another reason, an import or preparation failure): {other[:3]}"))
    return p


def proof_problems(arm: str, rec: dict, f: dict) -> list:
    """rec is the arm record (validated by arm_schema in arm_problems); every type below is the producer's."""
    pr = rec["proof"]
    p = []
    img, ov = f["image_pkg"], f["overlay_pkg"]
    files = pr["mapped_package_files"]
    under = lambda root: [x for x in files if root and x["path"].startswith(root + "/")]  # noqa: E731
    want, other = (ov, img) if arm == "patched" else (img, ov)
    if not under(want):
        p.append(("package", f"{arm}: the server mapped no file of its expected package {want}"))
    if under(other):
        p.append(("package", f"{arm}: the server mapped files of the other package {other}: {[x['path'] for x in under(other)][:2]}"))
    stray = [x["path"] for x in files if not any(r and x["path"].startswith(r + "/") for r in (img, ov))]
    if stray:
        p.append(("package", f"{arm}: the server mapped files of another sglang package (neither root): {stray[:2]}"))
    so_image = f["so_image"]
    for x in files:  # v4 (f): every mapped bundled .so under either root has the image's md5, in both arms
        root = next((r for r in (img, ov) if r and x["path"].startswith(r + "/")), None)
        rel = x["path"][len(root) + 1:] if root else ""
        # v7 (Sol's v6 review, 5): the .so must be LISTED in the image's inventory and carry its own md5 string equal to
        # the listed one; an unlisted .so with no md5 no longer matches a missing expectation (None == None)
        if rel.endswith(".so") and (rel not in so_image or x["md5"] is None or x["md5"] != so_image[rel]):
            p.append(("package", f"{arm}: mapped {rel} md5 {x['md5']} is not the image's"
                                 + ("" if rel in so_image else " (not in the image's .so inventory)")))
    # v7: the recorded roots are the driver's own arguments (stage2b_arm.py package_proof: realpath of --image-pkg and
    # --overlay-pkg, which the launcher takes from image_pkg.txt and the overlay): they must name the setup's roots
    want_roots = {"image": img, **({"overlay": ov} if arm == "patched" else {})}
    if pr["roots"] != want_roots:
        p.append(("package", f"{arm}: the proof's package roots {pr['roots']} are not the setup's {want_roots}"))
    procs = pr["processes"]
    want_pp = str(Path(ov).parent) if arm == "patched" else None
    roots = [str(r) for r in (img, ov, *pr["roots"].values()) if r]
    raw = set()
    for q in procs:
        pid, cmd, pp = q["pid"], q["cmdline"], q["pythonpath"]
        # v4 (a): process evidence must be readable; an unreadable process proves nothing, so the arm fails closed
        if not cmd:
            p.append(("package", f"{arm}: process {pid}: command line unreadable"))
        if pp == "unreadable":
            p.append(("package", f"{arm}: process {pid}: environment unreadable"))
        if q.get("maps") == "unreadable":
            p.append(("package", f"{arm}: process {pid}: maps unreadable"))
        raw |= {m for m in q["mapped"] if any(m.startswith(r + "/") for r in roots) or PKG_RE.search(m)}
        if pp == "unreadable":
            continue
        cmd = cmd or ""
        if arm != "patched":
            if pp is not None:  # v4, T3's addition: a stock arm carries no PYTHONPATH on ANY process
                p.append(("package", f"{arm}: process {pid} ({cmd[:40]}) has PYTHONPATH {pp!r} (stock must have none)"))
        elif cmd.startswith("sglang::"):
            # v4 (c): a renamed SGLang worker. setproctitle overwrites the process's environ area, so /proc/<pid>/environ
            # cannot show its environment after the rename (MEASURED in the judge image, tests/out/setproctitle_image_probe/;
            # the worker's own os.environ keeps PYTHONPATH). None therefore means "not readable after the rename" and is no
            # evidence either way; the scheduler's package is proven by its own maps (d). Any other wrong value is a finding.
            if pp is not None and os.path.realpath(pp) != os.path.realpath(want_pp):
                p.append(("package", f"patched: renamed worker {pid} ({cmd[:40]}) PYTHONPATH {pp!r} != {want_pp!r}"))
        elif "python" in cmd or pp is not None:  # (b) python processes as in v3; any other process may carry only the overlay's
            if pp is None or os.path.realpath(pp) != os.path.realpath(want_pp):
                p.append(("package", f"patched: process {pid} PYTHONPATH {pp!r} != {want_pp!r}"))
    if not [q for q in procs if "python" in (q["cmdline"] or "")]:
        p.append(("package", f"{arm}: no python process in the server's session"))
    # v4 (e): the aggregate list is exactly the package files of the processes' own raw maps (the producer's selection)
    agg = {x["path"] for x in files}
    if agg != raw:
        p.append(("package", f"{arm}: the aggregate mapped_package_files disagree with the raw maps: only in the aggregate "
                             f"{sorted(agg - raw)[:2]}, only in the maps {sorted(raw - agg)[:2]}"))
    # v4 (d): exactly one scheduler, whose own maps hold the arm's TreeCore .so under the arm's root and nothing of the other
    sched = [q for q in procs if (q["cmdline"] or "").startswith(SCHEDULER)]
    if len(sched) != 1:
        p.append(("package", f"{arm}: want exactly one {SCHEDULER} process, found {len(sched)}"))
    else:
        own = sched[0]["mapped"]
        so_rel = {r for r in so_image if r.startswith(TREECORE + "/") and r.endswith(".so")}
        if not any(m.startswith(want + "/") and m[len(want) + 1:] in so_rel for m in own if want):  # v5 (Kimi 2b)
            p.append(("package", f"{arm}: the {SCHEDULER} process maps no TreeCore .so ({TREECORE}) of its expected "
                                 f"package {want}"))
        if other and any(m.startswith(other + "/") for m in own):
            p.append(("package", f"{arm}: the {SCHEDULER} process maps files of the other package {other}"))
    t = pr["tree_m0e_files"]
    tm = tree_m0e()
    if set(t) != set(tm):
        p.append(("package", f"{arm}: tree_m0e file inventory {len(t)} != {len(tm)}"))
    for sub, h in tm.items():
        got = t.get(sub)
        if got is None:
            continue   # the inventory finding above
        if arm == "patched" and got["overlay"] != h:
            p.append(("package", f"patched: overlay {sub} md5 {got['overlay']} != tree_m0e {h}"))
        if sub in BASE_MODIFIED:
            if got["image"] != BASE_MODIFIED[sub]:
                p.append(("package", f"{arm}: image {sub} md5 {got['image']} is not 297e54fd's {BASE_MODIFIED[sub]}"))
        elif got["image"] is not None:
            p.append(("package", f"{arm}: the image package has the new file {sub} (stock must not)"))
    return p


def arm_problems(d: Path, arm: str, f: dict) -> list:
    a = d / arm
    if (a / "not_run").exists():
        return [("not_run", f"{arm}: {(read_text(a / 'not_run') or '').strip()[:160]}")]
    p = []
    rec = load(a / "arm.json", arm_schema(arm), f"{arm}: arm.json", p, kind="package")
    if rec is None:
        return [("server", f"{arm}: no arm record (driver exit {(read_text(d / f'{arm}.driver.rc') or 'missing').strip()})")]
    p += log_problems(arm, read_text(a / "server.log"))
    if rec is REJ:
        return p   # the schema findings above; nothing of this record is read
    if rec["launcher"] != LAUNCHER or rec["launcher_md5"] != TOOLS[LAUNCHER]:
        p.append(("server", f"{arm}: launcher {rec['launcher']} {rec['launcher_md5']} is not the pinned launch_tiny.sh"))
    if rec["client_md5"] != TOOLS["serving/tools/tiny_muse/client.py"] or rec["port"] != PORT:
        p.append(("server", f"{arm}: client md5 {rec['client_md5']} / port {rec['port']} not the pinned ones"))
    want_pp = str(Path(f["overlay_pkg"] or "/").parent) if arm == "patched" else None
    given = rec["pythonpath_given"]
    # v6 (Kimi's v5 re-check, 3): explicit, never truthiness. The patched arm records exactly the overlay path (a str whose
    # realpath is the overlay's); a stock arm records exactly None. v7: the schema admits only an absolute str or None.
    if not (given is None if want_pp is None else given is not None and os.path.realpath(given) == os.path.realpath(want_pp)):
        p.append(("package", f"{arm}: PYTHONPATH given {given!r}, want {want_pp!r}"))
    b = rec["before"]
    if b["port_open"] is not False or not (b["gpu_used_mib"] is not None and b["gpu_used_mib"] <= GPU_FREE_MIB):
        p.append(("hygiene", f"{arm}: not started fresh: port open {b['port_open']}, GPU used {b['gpu_used_mib']} MiB"))
    h = rec["health_s"]
    if "server_exit_before_healthy" in rec:
        p.append(("server", f"{arm}: the server exited with {rec['server_exit_before_healthy']} before it was healthy"))
    elif not (h is not None and 0 < h <= rec["caps"]["health_s"] and h <= HEALTH_MAX_S):
        # v9: the recorded window may be the launcher's clipped one (schema: [60, 900]); the sealed 900 s bounds it anyway
        p.append(("server", f"{arm}: never healthy within {min(rec['caps']['health_s'], HEALTH_MAX_S)} s "
                            f"(sealed maximum {HEALTH_MAX_S:.0f} s)"))
    clients = rec["clients"]
    for load_, c in LOADS.items():
        cr = clients.get(load_)
        if cr is None:
            p.append(("client", f"{arm} {load_}: client not run"))
            continue
        want_cmd = ["python3", "-I", "serving/tools/tiny_muse/client.py", "--concurrency", str(c), "--turns", str(TURNS),
                    "--save-ids", str(a / f"ids_{load_}.json")]
        if cr["cmd"] != want_cmd:
            p.append(("client", f"{arm} {load_}: command {cr['cmd']} is not STAGES.md's"))
        if cr["server_alive_after"] is not True:
            p.append(("server", f"{arm} {load_}: the server died during the client run"))
        ids = load(a / f"ids_{load_}.json", ids_schema(), f"{arm} {load_}: ids_{load_}.json", p, kind="ids")
        p += client_problems(arm, load_, read_text(a / f"client_{load_}.out"), cr["rc"], ids)
    if "proof" in rec:
        p += proof_problems(arm, rec, f)
    else:
        p.append(("package", f"{arm}: no package proof (server never reached the clients?)"))
    st, af = rec["stop"], rec["after"]
    if st["term_sent"] is not True or st["left"] != []:
        p.append(("hygiene", f"{arm}: server not stopped: {st}"))
    if af["port_open"] is not False or af["health_after_stop"] is not False:
        p.append(("hygiene", f"{arm}: port still answering after the stop"))
    if not (af["gpu_used_mib"] is not None and af["gpu_used_mib"] <= GPU_FREE_MIB):
        p.append(("hygiene", f"{arm}: GPU memory after the stop {af['gpu_used_mib']} MiB"))
    return p


# ------------------------------------------------------------------------------------------------ final
def identical(a: dict, b: dict) -> tuple:
    keys = sorted(set(a) | set(b))
    same = sum(a.get(k) is not None and a.get(k) == b.get(k) for k in keys)
    return same, len(keys)


NOT_EVIDENCE = ("Stage 2b is not agreement evidence: on random weights stock has matched itself on 0 of 3 / 0 of 12 turns "
                "(RTX 5070 Ti) and 0 of 80 (H200); real output agreement is first evidenced at stage 4 (STAGES.md).")


def agreement(d: Path) -> tuple:
    """STAGES.md condition 2 per load: 'pass', 'FAIL' or 'not informative' (stock matched itself on no turn). Reads only
    ids files that passed their schema (a rejected one is a finding of its arm's checks)."""
    p, out = [], {}
    for load_ in LOADS:
        ids = {arm: load(d / arm / f"ids_{load_}.json", ids_schema(), f"{arm} {load_}", [], kind="ids") for arm in ARMS}
        if not all(isinstance(v, dict) for v in ids.values()):
            p.append(("agreement", f"{load_}: an ids file is missing or malformed; no comparison"))
            continue
        s, n = identical(ids["stock_a"], ids["stock_b"])
        xa, _ = identical(ids["patched"], ids["stock_a"])
        xb, _ = identical(ids["patched"], ids["stock_b"])
        if s == 0:
            status = "not informative"
        elif xa >= s:
            status = "pass"
        else:
            status = "FAIL"
            p.append(("agreement", f"{load_}: patched-vs-stock_a {xa} < stock-vs-stock {s} (of {n} turns)"))
        out[load_] = {"turns": n, "stock_a_vs_stock_b": s, "patched_vs_stock_a": xa, "patched_vs_stock_b_report_only": xb,
                      "rule": "patched_vs_stock_a >= stock_a_vs_stock_b; stock_a_vs_stock_b == 0: not informative "
                              "(STAGES.md 423953bf)", "status": status}
    return p, out


def agreement_status(agr: dict) -> str:
    st = [a["status"] for a in agr.values()]
    if "FAIL" in st:
        return "FAIL"
    if len(st) < len(LOADS):
        return "no comparison"
    if all(x == "not informative" for x in st):
        return "not informative"
    return "; ".join(f"{ld} {a['status']}" for ld, a in agr.items())


def handoff_problems(d: Path) -> list:
    p = []
    h = load(d / "handoff.json", handoff_schema(), "handoff: handoff.json", p, kind="handoff")
    if h is None:
        return [("handoff", "no handoff record after the teardown")]
    if h is REJ:
        return p
    if h["container_present"] is not False:
        p.append(("handoff", f"stage 2b container present or unknown: {h['container_present']}"))
    if h["sglang_processes"] != []:
        p.append(("handoff", f"SGLang processes alive after the teardown: {h['sglang_processes']}"))
    if not (h["gpu_used_mib"] is not None and h["gpu_used_mib"] <= GPU_FREE_MIB) or h["gpu_compute_apps"] != []:
        p.append(("handoff", f"GPU not free: {h['gpu_used_mib']} MiB, apps {h['gpu_compute_apps']}"))
    if not (h["mem_available_mib"] is not None and h["mem_available_mib"] >= MEM_AVAILABLE_MIB):
        p.append(("handoff", f"MemAvailable {h['mem_available_mib']} MiB < {MEM_AVAILABLE_MIB}"))
    if h["scratch_present"] is not False:
        p.append(("handoff", "the stage 2b scratch (tiny model, overlay) is still present"))
    return p


def final(results: Path) -> int:
    d = results / "02b_tiny"
    p, f = setup(d)
    arms = {}
    for arm in ARMS:
        ap = arm_problems(d, arm, f)
        arms[arm] = [x[1] for x in ap]
        p += ap
    ap, agr = agreement(d)
    p += ap
    after = md5_listing(read_text(d / "tiny_md5_after.txt"), "tiny_md5_after.txt", p)
    if after != f.get("tiny_md5_before") or not after:
        p.append(("model", "the tiny model changed (or was not listed) between the first arm and the teardown"))
    p += handoff_problems(d)
    # Condition 2 'not informative' adds no finding, so the verdict follows the other conditions (Yannic 2026-11-06);
    # the output-match status always travels with the verdict, and no verdict is agreement evidence.
    verdict = "STAGE 2 PASS" if not p else "STAGE 2 FAIL"
    ast_ = agreement_status(agr)
    label = f"{verdict} (output match: {ast_}; not agreement evidence)"
    rec = {"verdict": verdict, "verdict_label": label, "stage": "2b", "patch_md5": PATCH_MD5, "findings": p, "agreement": agr,
           "agreement_status": ast_, "agreement_note": NOT_EVIDENCE, "arms": arms,
           "stages_md5": "423953bf33c22c608fd038c094aba3ed"}
    (d / "score.json").write_text(json.dumps(rec, indent=1) + "\n")
    lines = [f"# M0e stage 2b (tiny model): {label}", "", f"patch md5 {PATCH_MD5}", "",
             f"Condition 2 (output match): {ast_.upper() if ast_ in ('not informative', 'FAIL') else ast_}.", NOT_EVIDENCE, ""]
    for load_, a in agr.items():
        lines.append(f"- {load_}: stock_a vs stock_b {a['stock_a_vs_stock_b']} of {a['turns']}; patched vs stock_a "
                     f"{a['patched_vs_stock_a']} (vs stock_b {a['patched_vs_stock_b_report_only']}, report only): {a['status']}")
    lines += [""] + ([f"- {k}: {why}" for k, why in p] or ["- no finding"])
    (d / "SUMMARY_2b.md").write_text("\n".join(lines) + "\n")
    print(label)
    return 0 if not p else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("arm", "final"))
    ap.add_argument("--results", required=True)
    ap.add_argument("--arm", choices=ARMS)
    a = ap.parse_args()
    results = Path(a.results)
    if a.cmd == "final":
        return final(results)
    if not a.arm:
        raise SystemExit("arm needs --arm")
    d = results / "02b_tiny"
    p, f = setup(d)
    p += arm_problems(d, a.arm, f)
    # beside the arm dir, not in it: the arm dir is created by the driver as root inside the container
    (d / f"{a.arm}.gate.json").write_text(json.dumps({"arm": a.arm, "findings": p}, indent=1) + "\n")
    for k, why in p:
        print(f"GATE {k}: {why}")
    print(f"GATE {a.arm} {'PASS' if not p else 'FAIL'}")
    return 0 if not p else 1


if __name__ == "__main__":
    sys.exit(main())
