#!/usr/bin/env python3
"""Fail-closed scorer for stage 2b (serving/tools/STAGES.md, pinned at md5 423953bf33c22c608fd038c094aba3ed;
PREREG_m0e.md section 2). Standard library only. Every expectation is written here from STAGES.md and the patch source,
never taken from a producer's conclusion.

  python3 -I stage2b_score.py arm   --results DIR --arm stock_a|stock_b|patched   per-arm gate (exit 0 clean, 1 not)
  python3 -I stage2b_score.py final --results DIR                                -> 02b_tiny/score.json, SUMMARY_2b.md

PASS needs all of:
  setup   the five tiny_muse tools have the pinned md5s; container 2b ran; make_tiny and verify_tiny exited 0 and
          verify_tiny printed "verify_tiny: PASS"; the model dir has exactly the five files, unchanged after the three arms;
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
          overlay for the patched arm, never the other; the 14 patched files have tree_m0e.md5's bytes in the overlay; in
          the image the 3 modified ones have a55ab7d5's bytes and the 11 new ones are absent; PYTHONPATH as given.
  hygiene every server started on a free port and an idle GPU, was stopped (no process of its session left, port closed,
          GPU memory back under 1,024 MiB); after the teardown the handoff record is clean (stage2b_handoff.py).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
PATCH_MD5 = "6afbe2f6bdd6579f4c71f4873abf3877"
TOOLS = {"serving/tools/tiny_muse/make_tiny.py": "a7bb80bd4f40d614bdb6f389384008be",
         "serving/tools/tiny_muse/st_io.py": "539a6f4bce55e4dce42498f91f6804c2",
         "serving/tools/tiny_muse/verify_tiny.py": "e816f34500faa1a023224ac586c635cd",
         "serving/tools/tiny_muse/launch_tiny.sh": "44852ff750c95e98c2c07e9dc50a9d77",
         "serving/tools/tiny_muse/client.py": "9d00f2b16c7a908e235ef6e8e4b593c2"}
LAUNCHER = "serving/tools/tiny_muse/launch_tiny.sh"
ARMS = ("stock_a", "stock_b", "patched")
LOADS = {"c1": 1, "c4": 4}
TURNS, TOKENS, VOCAB, PORT = 3, 220, 8192, 30000
TINY_FILES = {"config.json", "hf_quant_config.json", "generation_config.json", "draft_config.json", "model.safetensors"}
GPU_FREE_MIB, MEM_AVAILABLE_MIB = 1024, 180000
LAYER_LINE = "[fast-moe] experts@0: stock Marlin (AdmissionRejected: 32 global experts: the self-test needs experts outside the rank)"
SUMMARY_LINE = "[fast-moe] EP rank 0 of 1: 2 experts layers prepared: 0 fast, 2 stock Marlin (reasons: precondition: 2)"
SUMMARY_RE = re.compile(r"\[fast-moe\] (.+?): (\d+) experts layers prepared: (\d+) fast, (\d+) stock Marlin \(reasons: (.*)\)")
BASE_MODIFIED = {"srt/environ.py": "bd3fb3447653cb50ab8138a7410d675f",
                 "srt/layers/muse_spark_fp4_moe.py": "dd41076f7e4f958a4907ef0d13367bfa",
                 "srt/layers/quantization/muse_spark_nvfp4_moe.py": "760f08d7b1f11404c1c727c62beac21b"}
TURN_RE = re.compile(r"^  req (\d+) turn (\d+): (.*)$")
PKG_RE = re.compile(r"/(?:python|site-packages|dist-packages)/sglang/")  # the producer's own selection (stage2b_arm.py)
SCHEDULER = "sglang::scheduler"  # SGLang's setproctitle name for the worker that loads the model (scheduler.py:5882)
TREECORE = "srt/mem_cache/rust_tree_core"  # the bundled Rust TreeCore .so lives here (box/make_overlay_m0e.py TREECORE)
TOK_RE = re.compile(r"^tokens\s+(\d+)\s+ttft ")
SUM_RE = re.compile(r"^(\d+) of (\d+) turns ok, (\d+) bad, (\d+) tokens in ")


def read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def read_text(p: Path):
    try:
        return p.read_text(errors="replace")
    except OSError:
        return None


def finite(*v) -> bool:
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)


def tree_m0e() -> dict:
    out = {}
    for line in (M0E / "manifest/tree_m0e.md5").read_text().splitlines():
        h, rel = line.split("  ", 1)
        out[rel.split("python/sglang/", 1)[1]] = h
    return out


# ------------------------------------------------------------------------------------------------ setup
def setup(d: Path) -> tuple:
    """(problems, facts): facts carry the two package roots and the overlay's .so md5s for the arm checks."""
    p, f = [], {}
    tools = {}
    for line in (read_text(d / "tools_md5.txt") or "").splitlines():
        if "  " in line:
            h, name = line.split("  ", 1)
            tools[name.strip()] = h
    for name, want in TOOLS.items():
        if tools.get(name) != want:
            p.append(("setup", f"{name} md5 {tools.get(name)} is not the pinned {want}"))
    for step in ("container_run", "image_pkg", "make_tiny", "verify_tiny", "overlay"):
        rc = (read_text(d / f"{step}.rc") or "missing").strip()
        if rc != "0":
            p.append(("setup", f"{step} exit {rc}"))
    if "verify_tiny: PASS" not in (read_text(d / "verify_tiny.log") or "").splitlines():
        p.append(("setup", "verify_tiny did not print 'verify_tiny: PASS'"))
    before = md5_listing(read_text(d / "tiny_md5_before.txt"))
    if set(before) != TINY_FILES:
        p.append(("model", f"tiny model files {sorted(before)} != {sorted(TINY_FILES)}"))
    f["tiny_md5_before"] = before
    image_pkg = (read_text(d / "image_pkg.txt") or "").strip()
    ov = read_json(d / "overlay.json") or {}
    if ov.get("ok") is not True:  # v6 sweep: the producer writes a bool; a truthy other value is not True
        p.append(("setup", f"overlay not OK: {ov.get('error')}"))
    if ov.get("patch_md5") != PATCH_MD5:
        p.append(("setup", f"overlay built from patch {ov.get('patch_md5')}, not {PATCH_MD5}"))
    if ov.get("compare_error_count") != 0:
        p.append(("setup", f"overlay differs from the reviewed tree in {ov.get('compare_error_count')} files"))
    if not image_pkg.startswith("/") or ov.get("image_pkg") != image_pkg:
        p.append(("setup", f"image package {image_pkg!r} vs overlay record {ov.get('image_pkg')!r}"))
    opkg = ov.get("overlay_pkg") or ""
    if not opkg.startswith("/") or opkg == image_pkg or opkg.startswith(image_pkg + "/") or image_pkg.startswith(opkg + "/"):
        p.append(("setup", f"overlay package {opkg!r} is not a separate absolute root"))
    si, so = ov.get("so_image"), ov.get("so_overlay")
    if not (isinstance(si, dict) and si and si == so):  # v6 sweep: {rel: md5} dicts (the producer's), non-empty, equal
        si = si if isinstance(si, dict) else {}
        p.append(("setup", "the overlay's bundled .so files are not exactly the image's"))
    line = str(ov.get("import_line") or "")
    if not (line.startswith("IMPORTS_OK ") and opkg and line.split()[1].startswith(opkg) and line.endswith(" True")):
        p.append(("setup", f"overlay import check {line[:160]!r} does not resolve to the overlay"))
    f.update(image_pkg=image_pkg, overlay_pkg=opkg, so_image=si)
    return p, f


def md5_listing(text) -> dict:
    out = {}
    for line in (text or "").splitlines():
        m = re.match(r"^([0-9a-f]{32})  (\S+)$", line.strip())
        if m:
            out[m.group(2)] = m.group(1)
    return out


# ------------------------------------------------------------------------------------------------ one arm
def client_problems(arm: str, load: str, out_text, rc, ids) -> list:
    c = LOADS[load]
    planned = {(i, t) for i in range(c) for t in range(TURNS)}
    p = []
    if rc != 0:
        p.append(("client", f"{arm} {load}: client exit {rc}"))
    lines = (out_text or "").splitlines()
    if not lines or not lines[0].startswith("server ok: HTTP 200"):
        p.append(("client", f"{arm} {load}: no 'server ok: HTTP 200' line"))
    seen = {}
    for ln in lines:
        m = TURN_RE.match(ln)
        if not m:
            continue
        k = (int(m.group(1)), int(m.group(2)))
        t = TOK_RE.match(m.group(3))
        if t is None:
            p.append(("turns", f"{arm} {load}: turn {k}: {m.group(3)[:120]}"))
            continue
        if k in seen:
            p.append(("turns", f"{arm} {load}: turn {k} reported twice"))
        seen[k] = int(t.group(1))
    if set(seen) != planned:
        p.append(("turns", f"{arm} {load}: completed turns {sorted(seen)} != the planned {len(planned)}"))
    bad_len = {k: v for k, v in seen.items() if v != TOKENS}
    if bad_len:
        p.append(("turns", f"{arm} {load}: turns not of {TOKENS} tokens: {bad_len}"))
    sums = [SUM_RE.match(ln) for ln in lines if SUM_RE.match(ln)]
    want = (len(planned), len(planned), 0, len(planned) * TOKENS)
    if len(sums) != 1 or tuple(int(x) for x in sums[0].groups()) != want:
        got = [s.group(0) for s in sums]
        p.append(("client", f"{arm} {load}: summary {got} != '{want[0]} of {want[1]} turns ok, 0 bad, {want[3]} tokens'"))
    if not isinstance(ids, dict):
        p.append(("ids", f"{arm} {load}: ids file missing or not a JSON object"))
    else:
        keys = {f"{i}.{t}" for i, t in planned}
        if set(ids) != keys:
            p.append(("ids", f"{arm} {load}: ids keys {sorted(ids)} != {sorted(keys)}"))
        for k, v in ids.items():
            if not (isinstance(v, list) and len(v) == TOKENS and all(isinstance(x, int) and not isinstance(x, bool)
                                                                       and 0 <= x < VOCAB for x in v)):
                p.append(("ids", f"{arm} {load}: turn {k} is not {TOKENS} token ids in [0, {VOCAB})"))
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
    pr = rec.get("proof")
    if not isinstance(pr, dict):
        return [("package", f"{arm}: no package proof (server never reached the clients?)")]
    p = []
    img, ov = f.get("image_pkg") or "", f.get("overlay_pkg") or ""
    files = pr.get("mapped_package_files") or []
    under = lambda root: [x for x in files if root and str(x.get("path", "")).startswith(root + "/")]  # noqa: E731
    want, other = (ov, img) if arm == "patched" else (img, ov)
    if not under(want):
        p.append(("package", f"{arm}: the server mapped no file of its expected package {want}"))
    if under(other):
        p.append(("package", f"{arm}: the server mapped files of the other package {other}: {[x['path'] for x in under(other)][:2]}"))
    stray = [x.get("path") for x in files if not any(r and str(x.get("path", "")).startswith(r + "/") for r in (img, ov))]
    if stray:
        p.append(("package", f"{arm}: the server mapped files of another sglang package (neither root): {stray[:2]}"))
    for x in files:  # v4 (f): every mapped bundled .so under either root has the image's md5, in both arms
        root = next((r for r in (img, ov) if r and str(x.get("path", "")).startswith(r + "/")), None)
        rel = str(x.get("path", ""))[len(root) + 1:] if root else ""
        if rel.endswith(".so") and f.get("so_image", {}).get(rel) != x.get("md5"):
            p.append(("package", f"{arm}: mapped {rel} md5 {x.get('md5')} is not the image's"))
    procs = pr.get("processes") or []
    if not procs:
        p.append(("package", f"{arm}: no server process recorded"))
    want_pp = str(Path(ov).parent) if arm == "patched" else None
    rec_roots = pr.get("roots") if isinstance(pr.get("roots"), dict) else {}
    roots = [str(r) for r in (img, ov, *rec_roots.values()) if r]
    raw = set()
    for q in procs:
        if not isinstance(q, dict):
            p.append(("package", f"{arm}: a process record is not readable: {str(q)[:80]}"))
            continue
        pid, cmd, pp = q.get("pid"), q.get("cmdline"), q.get("pythonpath")
        # v4 (a): process evidence must be readable; an unreadable process proves nothing, so the arm fails closed
        if not isinstance(cmd, str) or not cmd:
            p.append(("package", f"{arm}: process {pid}: command line unreadable"))
        if pp == "unreadable":
            p.append(("package", f"{arm}: process {pid}: environment unreadable"))
        if q.get("maps") == "unreadable" or not isinstance(q.get("mapped"), list):
            p.append(("package", f"{arm}: process {pid}: maps unreadable"))
        raw |= {m for m in q.get("mapped") or [] if any(str(m).startswith(r + "/") for r in roots) or PKG_RE.search(str(m))}
        if "pythonpath" not in q:  # v5 (Kimi 2a): the producer always records it; absent is not the recorded None
            p.append(("package", f"{arm}: process {pid}: no pythonpath field (incomplete record)"))
            continue
        if pp == "unreadable":
            continue
        if pp is not None and not isinstance(pp, str):  # v6 sweep: a str or None (the producer's); never compared as a path
            p.append(("package", f"{arm}: process {pid}: PYTHONPATH {pp!r} is not a string (malformed record)"))
            continue
        cmd = str(cmd or "")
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
    if not [q for q in procs if isinstance(q, dict) and "python" in str(q.get("cmdline") or "")]:
        p.append(("package", f"{arm}: no python process in the server's session"))
    # v4 (e): the aggregate list is exactly the package files of the processes' own raw maps (the producer's selection)
    agg = {str(x.get("path", "")) for x in files}
    if agg != raw:
        p.append(("package", f"{arm}: the aggregate mapped_package_files disagree with the raw maps: only in the aggregate "
                             f"{sorted(agg - raw)[:2]}, only in the maps {sorted(raw - agg)[:2]}"))
    # v4 (d): exactly one scheduler, whose own maps hold the arm's TreeCore .so under the arm's root and nothing of the other
    sched = [q for q in procs if isinstance(q, dict) and str(q.get("cmdline") or "").startswith(SCHEDULER)]
    if len(sched) != 1:
        p.append(("package", f"{arm}: want exactly one {SCHEDULER} process, found {len(sched)}"))
    else:
        own = [str(m) for m in sched[0].get("mapped") or []]
        so_rel = {r for r in (f.get("so_image") or {}) if r.startswith(TREECORE + "/") and r.endswith(".so")}
        if not any(m.startswith(want + "/") and m[len(want) + 1:] in so_rel for m in own if want):  # v5 (Kimi 2b)
            p.append(("package", f"{arm}: the {SCHEDULER} process maps no TreeCore .so ({TREECORE}) of its expected "
                                 f"package {want}"))
        if other and any(m.startswith(other + "/") for m in own):
            p.append(("package", f"{arm}: the {SCHEDULER} process maps files of the other package {other}"))
    t = pr.get("tree_m0e_files") or {}
    tm = tree_m0e()
    if set(t) != set(tm):
        p.append(("package", f"{arm}: tree_m0e file inventory {len(t)} != {len(tm)}"))
    for sub, h in tm.items():
        got = t.get(sub) or {}
        if arm == "patched" and got.get("overlay") != h:
            p.append(("package", f"patched: overlay {sub} md5 {got.get('overlay')} != tree_m0e {h}"))
        if "image" not in got:  # v5 sweep: absent would read as "the image lacks the file" (the producer records None)
            p.append(("package", f"{arm}: tree file {sub}: no image md5 field (incomplete record)"))
            continue
        if sub in BASE_MODIFIED:
            if got.get("image") != BASE_MODIFIED[sub]:
                p.append(("package", f"{arm}: image {sub} md5 {got.get('image')} is not a55ab7d5's {BASE_MODIFIED[sub]}"))
        elif got.get("image") is not None:
            p.append(("package", f"{arm}: the image package has the new file {sub} (stock must not)"))
    return p


def arm_problems(d: Path, arm: str, f: dict) -> list:
    a = d / arm
    if (a / "not_run").exists():
        return [("not_run", f"{arm}: {(read_text(a / 'not_run') or '').strip()[:160]}")]
    rec = read_json(a / "arm.json")
    if not isinstance(rec, dict):
        return [("server", f"{arm}: no arm record (driver exit {(read_text(d / f'{arm}.driver.rc') or 'missing').strip()})")]
    p = []
    if rec.get("arm") != arm:
        p.append(("server", f"{arm}: record is for arm {rec.get('arm')}"))
    if rec.get("launcher") != LAUNCHER or rec.get("launcher_md5") != TOOLS[LAUNCHER]:
        p.append(("server", f"{arm}: launcher {rec.get('launcher')} {rec.get('launcher_md5')} is not the pinned launch_tiny.sh"))
    if rec.get("client_md5") != TOOLS["serving/tools/tiny_muse/client.py"] or rec.get("port") != PORT:
        p.append(("server", f"{arm}: client md5 {rec.get('client_md5')} / port {rec.get('port')} not the pinned ones"))
    want_pp = str(Path(f.get("overlay_pkg") or "/").parent) if arm == "patched" else None
    given = rec.get("pythonpath_given")
    if "pythonpath_given" not in rec:  # v5 sweep: absent would read as stock's None (the producer always records it)
        p.append(("package", f"{arm}: no pythonpath_given field (incomplete record)"))
    # v6 (Kimi's v5 re-check, 3): explicit, never truthiness. The patched arm records exactly the overlay path (a str whose
    # realpath is the overlay's); a stock arm records exactly None. False, "", a list or any other value is a finding.
    if not (given is None if want_pp is None else
            isinstance(given, str) and os.path.realpath(given) == os.path.realpath(want_pp)):
        p.append(("package", f"{arm}: PYTHONPATH given {rec.get('pythonpath_given')!r}, want {want_pp!r}"))
    b = rec.get("before") or {}
    if b.get("port_open") is not False or not (finite(b.get("gpu_used_mib")) and b["gpu_used_mib"] <= GPU_FREE_MIB):
        p.append(("hygiene", f"{arm}: not started fresh: port open {b.get('port_open')}, GPU used {b.get('gpu_used_mib')} MiB"))
    caps = rec.get("caps") or {}
    h = rec.get("health_s")
    if "server_exit_before_healthy" in rec:
        p.append(("server", f"{arm}: the server exited with {rec['server_exit_before_healthy']} before it was healthy"))
    elif not (finite(h) and finite(caps.get("health_s")) and 0 < h <= caps["health_s"]):
        p.append(("server", f"{arm}: never healthy within {caps.get('health_s')} s"))
    clients = rec.get("clients") or {}
    for load, c in LOADS.items():
        cr = clients.get(load)
        if not isinstance(cr, dict):
            p.append(("client", f"{arm} {load}: client not run"))
            continue
        want_cmd = ["python3", "-I", "serving/tools/tiny_muse/client.py", "--concurrency", str(c), "--turns", str(TURNS),
                    "--save-ids", str(a / f"ids_{load}.json")]
        if cr.get("cmd") != want_cmd:
            p.append(("client", f"{arm} {load}: command {cr.get('cmd')} is not STAGES.md's"))
        if cr.get("server_alive_after") is not True:
            p.append(("server", f"{arm} {load}: the server died during the client run"))
        p += client_problems(arm, load, read_text(a / f"client_{load}.out"), cr.get("rc"), read_json(a / f"ids_{load}.json"))
    p += log_problems(arm, read_text(a / "server.log"))
    p += proof_problems(arm, rec, f)
    st, af = rec.get("stop") or {}, rec.get("after") or {}
    if st.get("term_sent") is not True or st.get("left") != []:
        p.append(("hygiene", f"{arm}: server not stopped: {st}"))
    if af.get("port_open") is not False or af.get("health_after_stop") is not False:
        p.append(("hygiene", f"{arm}: port still answering after the stop"))
    if not (finite(af.get("gpu_used_mib")) and af["gpu_used_mib"] <= GPU_FREE_MIB):
        p.append(("hygiene", f"{arm}: GPU memory after the stop {af.get('gpu_used_mib')} MiB"))
    return p


# ------------------------------------------------------------------------------------------------ final
def identical(a: dict, b: dict) -> tuple:
    keys = sorted(set(a) | set(b))
    same = sum(a.get(k) is not None and a.get(k) == b.get(k) for k in keys)
    return same, len(keys)


NOT_EVIDENCE = ("Stage 2b is not agreement evidence: on random weights stock has matched itself on 0 of 3 / 0 of 12 turns "
                "(RTX 5070 Ti) and 0 of 80 (H200); real output agreement is first evidenced at stage 4 (STAGES.md).")


def agreement(d: Path) -> tuple:
    """STAGES.md condition 2 per load: 'pass', 'FAIL' or 'not informative' (stock matched itself on no turn)."""
    p, out = [], {}
    for load in LOADS:
        ids = {arm: read_json(d / arm / f"ids_{load}.json") for arm in ARMS}
        if not all(isinstance(v, dict) for v in ids.values()):
            p.append(("agreement", f"{load}: an ids file is missing; no comparison"))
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
            p.append(("agreement", f"{load}: patched-vs-stock_a {xa} < stock-vs-stock {s} (of {n} turns)"))
        out[load] = {"turns": n, "stock_a_vs_stock_b": s, "patched_vs_stock_a": xa, "patched_vs_stock_b_report_only": xb,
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
    h = read_json(d / "handoff.json")
    if not isinstance(h, dict):
        return [("handoff", "no handoff record after the teardown")]
    p = []
    if h.get("container_present") is not False:
        p.append(("handoff", f"stage 2b container present or unknown: {h.get('container_present')}"))
    if h.get("sglang_processes") != []:
        p.append(("handoff", f"SGLang processes alive after the teardown: {h.get('sglang_processes')}"))
    if not (finite(h.get("gpu_used_mib")) and h["gpu_used_mib"] <= GPU_FREE_MIB) or h.get("gpu_compute_apps") != []:
        p.append(("handoff", f"GPU not free: {h.get('gpu_used_mib')} MiB, apps {h.get('gpu_compute_apps')}"))
    if not (finite(h.get("mem_available_mib")) and h["mem_available_mib"] >= MEM_AVAILABLE_MIB):
        p.append(("handoff", f"MemAvailable {h.get('mem_available_mib')} MiB < {MEM_AVAILABLE_MIB}"))
    if h.get("scratch_present") is not False:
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
    after = md5_listing(read_text(d / "tiny_md5_after.txt"))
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
    for load, a in agr.items():
        lines.append(f"- {load}: stock_a vs stock_b {a['stock_a_vs_stock_b']} of {a['turns']}; patched vs stock_a "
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
