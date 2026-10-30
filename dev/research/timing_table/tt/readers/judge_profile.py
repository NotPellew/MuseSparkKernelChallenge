"""okc judge profile reader: `profiles/<cand>.<job>.json` (benchmarks[] + profiles[].report).

Gives, per scored shape: the judge's median_ns, event_median_ns, speed_of_light_ns and the profiler's per-kernel GPU time.
CAUTION: the profile's per-kernel time is a PROFILER pass in which PDL-overlapping kernels include their wait for the
predecessor (the report says so), so it is NOT a clean exclusive split; rows from it carry pass=profile and no A/B rule.
"""
import json
from pathlib import Path
import re

from ..model import KernelObs

_LINE = re.compile(r"^(?P<name>.+?)\s+(?P<us>[\d.]+) µs\s+(?P<share>[\d.]+)%\s+(?P<calls>\d+)\s*$")


def parse_report(report):
    kernels, busy = [], None
    hidden = 0
    for line in report.splitlines()[1:]:
        s = line.rstrip()
        if s.strip().startswith("..."):
            m = re.search(r"(\d+) more", s)
            hidden = int(m.group(1)) if m else 0
            continue
        if s.startswith("total") or s.startswith("an overlapping"):
            continue
        if s.startswith("GPU busy"):
            m = re.search(r"([\d.]+) µs", s)
            busy = float(m.group(1)) if m else None
            continue
        m = _LINE.match(s)
        if m:
            kernels.append((m.group("name").strip(), float(m.group("us")), int(m.group("calls"))))
    return kernels, busy, hidden


def read(path):
    """-> (summary dict, [ {case, median_us, event_median_us, sol_us, kernels[(name, us, calls)], busy_us} ])"""
    d = json.loads(Path(path).read_text())
    shapes = []
    profs = {p["index"]: p for p in d.get("profiles", [])}
    for b in d["benchmarks"]:
        p = profs.get(b["index"])
        ks, busy, hidden = parse_report(p["report"]) if p else ([], None, 0)
        shapes.append(dict(case=b["case"], median_us=b["median_ns"] / 1e3, event_median_us=b.get("event_median_ns", 0) / 1e3,
                           sol_us=b["speed_of_light_ns"] / 1e3, sol_ns=b["speed_of_light_ns"], kernels=ks, busy_us=busy,
                           baseline_us=b.get("baseline_ns", 0) / 1e3, hidden=hidden))
    return d.get("summary", {}), shapes


def to_kernel_obs(kernels, path):
    return [KernelObs(name=n, pos=-1, dur_us=us, calls=c, source=path, pass_name="profile",
                      note="profiler GPU time; PDL-overlapping kernels include their wait for the predecessor")
            for n, us, c in kernels]
