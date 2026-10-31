#!/usr/bin/env python3
"""XP2 v4 WARM-ONLY launcher (stdlib only). Runs the UNCHANGED, pinned XP2 v2 MINB=2 build and v2 warm process and nothing else: no clean timing, no profile, no
P4, no analysis, no verdict about the grouping. It exists to bound that ONE first graph-route attempt and to contain and close it. Warm timings are THROWAWAY.

  python3 xp2_warm_launcher.py --seal <md5 of this dir's MD5SUMS as the root reviewed> [--out DIR] [--deadline 660]      (repo root, inside okc_dev)

Containment is the REVIEWED xp1_warm_v2 design, imported unchanged (its md5 is pinned in MD5SUMS and checked BEFORE the import): one monotonic whole-attempt
deadline, a Linux child SUBREAPER (every double-forked / setsid / TERM-resistant / orphaned descendant is the ppid-closure of the launcher), CONT+TERM then KILL loops
with reaping after EVERY step and at exit, a leftover descendant after a normal exit is INVALID, signals are latched (repeated TERM never interrupts cleanup).
v3 adds (Sol xp2_v2 review R1/R4/R7, warm scope only):
  * success is rejected if any step or the whole attempt finished after its deadline (including an already-exited child noticed late) or inside the cleanup reserve;
  * the root-supplied seal + EVERY manifest entry (all xp2_v2 bytes, the kernel, the xp1 containment module, this launcher) are re-asserted before the first child, after the
    build, after the warm and at the end; the xp1 module is imported only after that check passes (bad seal = no import, no child);
  * strict terminal receipts, nothing counted but exact identity: warm log ends 'XP2 WARM OK'; static gate (16 arms, 132 SMs, MINB 2, arm metadata, headline NB1/2 isolated,
    no errors); exactly the 224 = 16 x 7 x 2 numerical cases with their K, all ok; exactly the 32 = 4 NB x 2 shapes x 4 arms graph-route cases, no errors; arm_info == static arms;
  * build receipt: exact nvcc flags (sm_90a, -DXP2_MINB=2, shared, PIC), source md5 == the pinned kernel, final .so md5 == build md5, unchanged stat between build and warm end;
  * the LOADED object: while the warm runs, /proc/<pid>/maps of every descendant is sampled; the .so must be seen mapped at its canonical path with the dev:inode of the
    final file (not deleted/replaced). Path hashes are PATH hashes taken before/after, never mapped-memory hashes.
Every hardware phase (nvidia-smi receipts, build, warm) runs as a bounded step; every receipt read is size-bounded. warm_timing.json is read for its graph rows / error list /
cell keys only: no timing value is read, copied or quoted. The v2 numerical threshold is a diagnostic ACCEPTANCE SCREEN, not a worst-case guarantee; it is not changed here.
Exit 0 = `XP2 WARM_V4 OK`; exit 3 = `XP2 WARM_V4 INVALID <reason>`; nothing is retried.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
V2 = HERE.parent / "xp2_v2"
X1MOD = HERE.parent / "xp1_warm_v2" / "xp1_warm_launcher.py"
MAX_READ = 32 << 20
DEADLINE_S = 660.0
HW_CAPS = (40, 20)
BUILD_CAP, WARM_CAP = 120, 480
REQUIRED_ENTRIES = ("../xp2_v2/xp2_build.py", "../xp2_v2/xp2_run.py", "../xp2_v2/xp2_kernels.cu", "../xp1_warm_v2/xp1_warm_launcher.py",
                    "xp2_warm_launcher.py")
NS = (1, 2, 4, 8)
VARIANTS = ((1, 0), (1, 1), (2, 0), (2, 1))
SCENARIOS = ("equal", "contrast", "outlier", "cancel", "extreme", "random", "midpoint")
CHAIN_K = {"A": 1024, "B": 704}
GRAPH_K = {"short": 128, "long": 65536}
EXPECT_SMS = 132
SMEM = {1: 23040, 2: 55296, 4: 55296, 8: 55296}


def md5(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def aname(nb, g, tag):
    return f"NB{nb}_G{g}" + ("_twin" if tag else "")


def expected_arms():
    return [(aname(nb, g, t), nb, g, t) for nb in NS for g, t in VARIANTS]


def closure(seal_expected: str) -> str | None:
    """Root seal + every manifest entry (+ the required entries must be listed). stdlib only, no imports of pinned code. None = ok."""
    mf = HERE / "MD5SUMS"
    try:
        if md5(mf) != seal_expected:
            return f"MD5SUMS md5 {md5(mf)} != root-supplied seal {seal_expected}"
        listed = set()
        for line in mf.read_text().splitlines():
            if not line.strip():
                continue
            want, rel = line.split(None, 1)
            rel = rel.strip()
            listed.add(rel)
            if md5(HERE / rel) != want:
                return f"{rel}: md5 differs from the pinned {want}"
        missing = [r for r in REQUIRED_ENTRIES if r not in listed]
        if missing:
            return f"manifest does not pin required entries {missing}"
    except Exception as e:  # noqa: BLE001
        return f"closure check raised {type(e).__name__}: {e}"
    return None


def read_bounded(p: Path) -> str:
    if p.stat().st_size > MAX_READ:
        raise ValueError(f"{p.name} larger than {MAX_READ} bytes")
    return p.read_text()


def read_json(p: Path):
    return json.loads(read_bounded(p))


def finite01(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and 0 <= x <= 1.0


def check_build(out: Path, so: Path) -> str | None:
    try:
        bp = read_json(out / "build_pins_minb2.json")
        b = bp["build"]
        if not so.is_file():
            return "build produced no xp2_minb2.so"
        if b.get("minb") != 2 or b.get("arch") != "sm_90a":
            return f"build receipt minb/arch {b.get('minb')}/{b.get('arch')}"
        cmd = b["cmd"]
        want = ["-O3", "-std=c++17", "-gencode", "arch=compute_90a,code=sm_90a", "-DXP2_MINB=2", "--shared", "-Xcompiler", "-fPIC", "-Xptxas", "-v", "-o"]
        if not (isinstance(cmd, list) and len(cmd) == 14 and Path(cmd[0]).name == "nvcc" and cmd[1:12] == want
                and Path(cmd[12]).resolve() == so.resolve() and Path(cmd[13]).resolve() == (V2 / "xp2_kernels.cu").resolve()):
            return f"build command is not the pinned MINB=2 sm_90a command: {cmd}"
        if b.get("src_md5") != md5(V2 / "xp2_kernels.cu"):
            return "build source md5 != the pinned xp2_kernels.cu"
        if b.get("so_md5") != md5(so):
            return "xp2_minb2.so md5 != the build receipt (stale or replaced object)"
        for k in ("nvcc", "torch"):
            if str(bp.get("tools", {}).get(k, "UNAVAILABLE")).startswith("UNAVAILABLE"):
                return f"build_pins tools.{k} unavailable"
    except Exception as e:  # noqa: BLE001
        return f"build receipt check raised {type(e).__name__}: {e}"
    return None


def check_arms(arms, sms) -> str | None:
    if sms != EXPECT_SMS:
        return f"sms {sms} != {EXPECT_SMS}"
    exp = expected_arms()
    if not isinstance(arms, list) or len(arms) != 16:
        return f"{len(arms) if isinstance(arms, list) else arms} arms, expected 16"
    occ_by_nb = {}
    for i, (a, (nm, nb, g, t)) in enumerate(zip(arms, exp)):
        qg = 8 if nb == 1 else 64
        want = {"idx": i, "name": nm, "NB": nb, "G": g, "TAG": t, "QG": qg, "GW": qg // (8 * nb), "smem": SMEM[nb], "threads": 256}
        for k, v in want.items():
            if a.get(k) != v:
                return f"arm {i} {nm}: {k}={a.get(k)} expected {v}"
        occ = a.get("occ")
        if not (isinstance(occ, int) and occ >= 1) or a.get("grid") != sms * occ:
            return f"arm {nm}: occupancy/grid {occ}/{a.get('grid')}"
        if not (isinstance(a.get("regs"), int) and 1 <= a["regs"] <= 128) or not (isinstance(a.get("local"), int) and a["local"] >= 0):
            return f"arm {nm}: regs/local {a.get('regs')}/{a.get('local')} (MINB=2 caps at 128)"
        occ_by_nb.setdefault(nb, set()).add(occ)
    for nb in NS:
        twins = [a for a in arms if a["NB"] == nb]
        if len({(a["occ"]) for a in twins if a["G"] == 1}) != 1 or arms[NS.index(nb) * 4]["regs"] != arms[NS.index(nb) * 4 + 1]["regs"] \
                or arms[NS.index(nb) * 4 + 2]["regs"] != arms[NS.index(nb) * 4 + 3]["regs"]:
            return f"NB{nb}: A/A twins differ in regs/occupancy"
    return None


def check_warm_receipts(out: Path, so: Path) -> str | None:
    """None = ok. Exact identity of every case; never reads a timing value."""
    try:
        lines = [l for l in read_bounded(out / "warm.log").splitlines() if l.strip()]
        if not lines or lines[-1].strip() != "XP2 WARM OK":
            return "warm.log last line is not exactly 'XP2 WARM OK'"
        sg = read_json(out / "static_gate_warm.json")
        if sg["static"].get("errors") != [] or sg["sass"].get("pass") is not True or sg["sass"].get("fatal") != []:
            return "static_gate_warm.json: static errors or SASS gate not clean"
        if sg.get("minb") != 2:
            return f"static gate loaded MINB {sg.get('minb')} != 2"
        if sg.get("so_md5") != md5(so):
            return "static_gate_warm.json so_md5 != final xp2_minb2.so"
        why = check_arms(sg.get("arms"), sg.get("sms"))
        if why:
            return "static gate arms: " + why
        for nb in (1, 2):
            s, c = sg["sass"]["configs"].get(str(nb)), sg["static"]["configs"].get(str(nb))
            if not s or not c or s.get("isolated") is not True or c.get("static_isolated") is not True:
                return f"headline NB{nb} not isolated in the warm gates"
        nm = read_json(out / "numerics_warm.json")
        if nm.get("errors") != []:
            return f"numerics_warm.json errors {str(nm.get('errors'))[:200]}"
        rows = nm["rows"]
        want = {(a[0], s, c) for a in expected_arms() for s in SCENARIOS for c in ("A", "B")}
        got = [(r.get("arm"), r.get("scenario"), r.get("chain")) for r in rows]
        if len(rows) != len(want) or set(got) != want or len(set(got)) != len(got):
            return f"numerics rows are not exactly the {len(want)}-case Cartesian product (rows {len(rows)}, unique {len(set(got))}, missing {len(want - set(got))})"
        for r in rows:
            if r.get("ok") is not True or not finite01(r.get("ratio")) or r.get("K") != CHAIN_K[r["chain"]]:
                return f"numerics case {r.get('arm')}/{r.get('scenario')}/{r.get('chain')}: ok={r.get('ok')} ratio={r.get('ratio')} K={r.get('K')}"
        wt = read_json(out / "warm_timing.json")          # THROWAWAY: only graph rows / error list / cell keys are read
        if wt.get("graph_numeric_errors") != []:
            return f"graph numerics errors {str(wt.get('graph_numeric_errors'))[:200]}"
        gr = wt.get("graph_numerics")
        gwant = {(a[0], sh) for a in expected_arms() for sh in GRAPH_K}
        gg = [(r.get("arm"), r.get("shape")) for r in (gr or [])]
        if not isinstance(gr, list) or len(gr) != 32 or set(gg) != gwant or len(set(gg)) != 32:
            return f"graph-route receipts are not exactly the 32 (arm, shape) cases (rows {len(gr) if isinstance(gr, list) else gr}, unique {len(set(gg))})"
        for r in gr:
            if r.get("ok") is not True or not finite01(r.get("ratio")) or r.get("K") != GRAPH_K[r["shape"]]:
                return f"graph case {r.get('arm')}/{r.get('shape')}: ok={r.get('ok')} ratio={r.get('ratio')} K={r.get('K')}"
        expected_cells = {f"NB{nb}/{shape}" for nb in NS for shape in GRAPH_K}
        if not isinstance(wt.get("cells"), dict) or set(wt["cells"]) != expected_cells:
            return "warm timing pass did not visit exactly the 8 (NB, shape) cells"
        ai = read_json(out / "arm_info.json")
        if ai.get("arms") != sg["arms"] or ai.get("sms") != EXPECT_SMS:
            return "arm_info.json differs from the static gate arms / SM count"
    except Exception as e:  # noqa: BLE001 - any missing or malformed receipt is a failure
        return f"receipt check raised {type(e).__name__}: {e}"
    return None


class MapSampler(threading.Thread):
    """Samples /proc/<pid>/maps of every descendant while the warm runs: records how the object was ACTUALLY mapped (path, dev:inode, perms)."""

    def __init__(self, so_real: str, descendants):
        super().__init__(daemon=True)
        self.so_real, self.descendants, self.stop, self.seen = so_real, descendants, threading.Event(), {}

    def run(self):
        while not self.stop.is_set():
            try:
                for pid in self.descendants():
                    try:
                        txt = open(f"/proc/{pid}/maps").read()
                    except OSError:
                        continue
                    for line in txt.splitlines():
                        parts = line.split(None, 5)
                        if len(parts) == 6 and parts[5].startswith(self.so_real):
                            key = (pid, parts[3], parts[4], parts[5])
                            self.seen.setdefault(key, {"pid": pid, "perms": parts[1], "dev": parts[3], "inode": parts[4], "path": parts[5]})
            except Exception:  # noqa: BLE001 - never let the sampler kill the launcher
                pass
            self.stop.wait(0.1)


def check_mapping(seen: dict, so: Path) -> str | None:
    if not seen:
        return "the warm process was never observed mapping xp2_minb2.so (loaded object not identified)"
    st = os.stat(so)
    dev = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}"
    for v in seen.values():
        if v["path"] != str(so.resolve()):
            return f"mapped path {v['path']!r} != canonical {str(so.resolve())!r} (deleted or replaced object)"
        if v["inode"] != str(st.st_ino) or v["dev"] != dev:
            return f"mapped dev:inode {v['dev']}:{v['inode']} != final file {dev}:{st.st_ino} (replaced after load)"
    return None


def load_x1():
    spec = importlib.util.spec_from_file_location("xp1_warm_launcher_pinned", str(X1MOD))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_attempt(x1, out: Path, deadline_s: float):
    class Attempt3(x1.Attempt):
        def step3(self, name, cmd, cap_s, sampler=None):
            if self.stop_sig:
                self.fail = f"{name}: launcher signalled before the step started"
                return None
            t_begin = time.monotonic()
            if sampler:
                sampler.start()
            try:
                rc = self.step(name, cmd, cap_s)
            finally:
                if sampler:
                    sampler.stop.set()
                    sampler.join(timeout=2)
            now = time.monotonic()
            rec = self.steps[-1]
            if self.stop_sig and not self.fail:
                self.fail = f"{name}: launcher signalled before step acceptance"
            if not self.fail and rc is not None:
                cap = rec.get("cap_s", cap_s)
                if (now - t_begin) > cap + 0.5:
                    self.fail = f"{name}: finished after its {cap}s cap (exit noticed late)"
                elif now > self.deadline - x1.RESERVE_S + 0.5:
                    self.fail = f"{name}: finished inside the cleanup reserve / after the whole-attempt deadline"
            return None if self.fail else rc
    return Attempt3(out, deadline_s)


def main():
    t0 = time.monotonic()                         # one origin includes parsing, closure and helper import
    ap = argparse.ArgumentParser()
    ap.add_argument("--seal", required=True, help="md5 of xp2_warm_v4/MD5SUMS as reviewed by root")
    ap.add_argument("--out", default=None)
    ap.add_argument("--deadline", type=float, default=DEADLINE_S)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--nvidia-smi", default="nvidia-smi")
    a = ap.parse_args()
    out = Path(a.out) if a.out else REPO / "h200" / "results" / ("xp2_warm_v4_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        print(f"XP2 WARM_V4 INVALID results dir {out} is not empty")
        sys.exit(3)
    why = closure(a.seal)
    if why:                                           # BAD SEAL: nothing pinned is imported or executed
        (out / "launcher_receipt.json").write_text(json.dumps({"verdict": f"INVALID closure before start: {why}", "seal": a.seal}, indent=1))
        print(f"XP2 WARM_V4 INVALID closure before start: {why}")
        sys.exit(3)
    x1 = load_x1()
    att = make_attempt(x1, out, a.deadline)
    att.t0, att.deadline = t0, t0 + a.deadline
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, att.on_signal)
    so = out / "xp2_minb2.so"
    verdict, extra = None, {}

    def recheck(tag):
        w = closure(a.seal)
        if w:
            return f"closure {tag}: {w}"
        if time.monotonic() > att.deadline:
            return f"whole-attempt deadline passed during {tag}"
        return None
    try:
        x1.set_subreaper()
        (out / "MD5SUMS.pinned").write_bytes((HERE / "MD5SUMS").read_bytes())
        for nm, cmd, cap in (("hw_receipt_q", [a.nvidia_smi, "-q"], HW_CAPS[0]),
                             ("hw_receipt_csv", [a.nvidia_smi, "--query-gpu=name,uuid,driver_version,pstate,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,"
                                                 "power.limit,persistence_mode,clocks_event_reasons.active", "--format=csv"], HW_CAPS[1])):
            rc = att.step3(nm, cmd, cap)
            if att.fail or rc != 0:
                verdict = f"INVALID hardware receipt {nm}: rc={rc} {att.fail or ''}"
                break
        if verdict is None:
            rc = att.step3("build", [a.python, str(V2 / "xp2_build.py"), str(out), "2"], BUILD_CAP)
            if att.fail or rc != 0:
                verdict = f"INVALID build: rc={rc} {att.fail or ''}"
        if verdict is None:
            verdict = check_build(out, so) or recheck("after build")
            if verdict:
                verdict = "INVALID " + verdict
        if verdict is None:
            extra["so_stat_before"] = (os.stat(so).st_size, os.stat(so).st_mtime_ns, os.stat(so).st_ino)
            extra["path_hash_before_warm"] = md5(so)
            sampler = MapSampler(str(so.resolve()), x1.descendants)
            rc = att.step3("warm", [a.python, str(V2 / "xp2_run.py"), "--mode", "warm", "--so", str(so), "--out", str(out)], WARM_CAP, sampler)
            extra["loaded_mappings"] = list(sampler.seen.values())
            if att.fail or rc != 0:
                verdict = f"INVALID warm: rc={rc} {att.fail or ''} (classify from {out}/warm.log: compile/import/runtime error vs numerical screen vs graph route)"
        if verdict is None:
            st = os.stat(so)
            extra["so_stat_after"] = (st.st_size, st.st_mtime_ns, st.st_ino)
            extra["path_hash_after_warm"] = md5(so)
            why = (None if extra["so_stat_after"] == extra["so_stat_before"] else "xp2_minb2.so stat changed between build and warm end") \
                or check_mapping(sampler.seen, so) or check_build(out, so) or check_warm_receipts(out, so) or recheck("after warm")
            if why:
                verdict = f"INVALID {why}"
    except BaseException as e:  # noqa: BLE001
        verdict = f"INVALID launcher exception {type(e).__name__}: {e}"
    finally:
        left = x1.contain(att.events, "final")
        if left and verdict is None:
            verdict = f"INVALID survivors after final containment: {left}"
        if att.stop_sig and verdict is None:
            verdict = f"INVALID signal {att.stop_sig}"
        if att.fail and verdict is None:
            verdict = f"INVALID {att.fail}"
        if verdict is None:
            w = recheck("final")
            verdict = f"INVALID {w}" if w else None
        if verdict is None and time.monotonic() > att.deadline:
            verdict = "INVALID attempt finished after its whole-attempt deadline"
        # Re-settle after publication I/O. A signal/deadline crossing rewrites intended OK as INVALID.
        for _ in range(2):
            if verdict is None and att.stop_sig:
                verdict = f"INVALID signal {att.stop_sig} before terminal publication"
            if verdict is None and time.monotonic() > att.deadline:
                verdict = "INVALID attempt finished after its whole-attempt deadline during publication"
            (out / "launcher_receipt.json").write_text(json.dumps(
                {"verdict": verdict or "OK", "deadline_s": a.deadline, "elapsed_s": round(time.monotonic() - t0, 1), "steps": att.steps,
                 "containment_events": att.events, "seal": a.seal, "launcher_md5": md5(__file__), "descendants_at_exit": x1.descendants(),
                 "signal_received": att.stop_sig, "deadline_overrun": time.monotonic() > att.deadline,
                 "so_canonical_path": str(so.resolve()), "timing_policy": "warm_timing.json: graph rows/error list/cell keys only; no timing value read or quoted",
                 "mapping_note": "loaded mapping identified from /proc/<pid>/maps (path, dev:inode); hashes are PATH hashes, not mapped-memory hashes", **extra}, indent=1))
            if not att.stop_sig and time.monotonic() <= att.deadline:
                break
    print(f"XP2 WARM_V4 {verdict or 'OK'} ({round(time.monotonic() - t0)}s, receipts in {out})", flush=True)
    sys.exit(0 if verdict is None else 3)


if __name__ == "__main__":
    main()
