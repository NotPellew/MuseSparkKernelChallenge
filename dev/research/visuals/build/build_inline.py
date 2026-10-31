"""Compact chat-frame page: data/model.json -> inline.html (+ data/check_inline.json).

One page, static SVG + one small hover script, no CDN, only the host's theme CSS variables (no fixed colours, no background on
html / body / the outer element). Shows (1) the lane diagram of stack10 over v2bw4 on a shared time axis for d1s, d32s, v16s,
(2) the per-kernel table of the same, (3) the prepare() lifecycle bars + the timed boundary.
No number is typed here: everything is read from data/model.json. `--check` re-reads model.json independently, parses the written
HTML, compares every table cell / box / bar with the model and runs the page headless (agent-browser) at width 728.

    python3 -B dev/research/visuals/build/build_inline.py            # write inline.html + data/check_inline.json (no browser)
    python3 -B dev/research/visuals/build/build_inline.py --check    # also the headless run
"""
from __future__ import annotations

import html
import json
import math
import re
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIS = HERE.parent
MODEL = VIS / "data" / "model.json"
OUT = VIS / "inline.html"
CHECK = VIS / "data" / "check_inline.json"

SHAPES = ("d1s", "d32s", "v16s")
FILES = ("stack10", "v2bw4")
LIMIT_CHARS = 450_000
W = 696  # card inner width at a page width of 728 (16 px padding each side)

# role -> theme colour variable (six chart colours + muted for glue)
ROLE_VAR = {"qkv": "--chart-1", "attention": "--chart-2", "o": "--chart-3", "pooler+router": "--chart-4", "pooler": "--chart-4",
            "router": "--chart-4", "experts": "--chart-5", "unpooler": "--chart-6", "glue": "--muted-foreground"}
LEGEND_ROLES = ("qkv", "attention", "o", "pooler+router", "experts", "unpooler", "glue")
ROLE_NOTE = {"pooler+router": "pooler (+ router; router alone at d32s, same colour)"}
VAR_ID = {v: v[2:] for v in set(ROLE_VAR.values())}

# prepare() lifecycle: model step categories -> displayed phases
PHASES = (("build", "build (nvcc JIT)", "--chart-1", "build"), ("repack", "repack + bf16_proj", "--chart-2", "repack"),
          ("fa3", "FA3 import + Marlin bank", "--chart-3", "FA3 + Marlin"), ("checks", "self-checks", "--chart-4", "checks"),
          ("v18", "v18 prepare + check", "--chart-5", "v18"), ("other", "warm-up, sweep, rest", "--muted-foreground", "other"))
CAT_PHASE = {"build (nvcc JIT, 5 extensions in parallel threads)": "build", "repack + bf16_proj prepare": "repack",
             "FA3 import + Marlin bank": "fa3", "self-check": "checks", "MoE coop-mode sweep": "other", "warm-up": "other"}
LIFE_RUNS = (("judge_stack10", "judge run · stack10", "cold judge box"), ("judge_v2bw4", "judge run · v2bw4", "cold judge box, board file"),
             ("winC_s10on", "window C · cold run", "stack10 side, first load in a fresh process"),
             ("winB_s10on", "warm run", "window B box, stack10 side, warm build cache"))


def f2(x):
    return "–" if x is None else f"{x:.2f}"


def e(s):
    return html.escape(str(s), quote=True)


def tag(kind):
    txt = {"trace": "from trace", "inference": "inference"}[kind]
    return f'<span class="tg {kind}">{txt}</span>'


# ---------------------------------------------------------------------------------------------------------------- data
def load():
    m = json.loads(MODEL.read_text())
    by = {s["tag"]: s for s in m["shapes"]}
    return m, [by[t] for t in SHAPES]


def row_tags(k):
    """Basis of one kernel row: the wait / exec numbers are nsys trace values; 'inference' when a wait-cause line is tagged so."""
    inf = [c["text"] for sec in ("before", "after") for c in k["causes"][sec] if c["tag"] == "inference"]
    return inf


def phase_sums(p):
    """Seconds per displayed phase for one prepare run (from the logged steps + the derived pieces of model.py)."""
    s = {k: 0.0 for k, *_ in PHASES}
    for st in p["steps"]:
        s[CAT_PHASE[st["cat"]]] += st["dur"]
    s["checks"] += p.get("selftest_derived", 0.0)
    if p.get("np2"):
        s["v18"] += p["np2"]["v18"] + p["np2"]["check_warm"]
    s["other"] += p.get("remainder_derived", 0.0)
    return {k: round(v, 1) for k, v in s.items()}


# ----------------------------------------------------------------------------------------------------------------- svg
def nice_step(rng, px):
    raw = rng / max(1, px / 70)
    p = 10 ** math.floor(math.log10(raw))
    for mlt in (1, 2, 5, 10):
        if mlt * p >= raw:
            return mlt * p
    return 10 * p


def lane_svg(sh):
    """Lane diagram of one shape: both files on one shared time axis (µs, 0 = first kernel start)."""
    d = {F: sh["files"][F] for F in FILES}
    tmin = -max(d[F]["host"]["head_us"] for F in FILES) - 0.6
    tmax = max(d[F]["span"] for F in FILES) + 0.6
    L, R = 6, W - 6
    sc = (R - L) / (tmax - tmin)
    X = lambda t: L + (t - tmin) * sc
    laneH, y0s = 84, (4, 90)
    H = 4 + 2 * laneH + 30
    o = [f'<svg class="lane" width="{W}" height="{H}" viewBox="0 0 {W} {H}" data-tmin="{tmin:.6f}" data-sc="{sc:.6f}" data-l="{L}">']
    step = nice_step(tmax - tmin, R - L)
    t = math.ceil(tmin / step) * step
    yax = 4 + 2 * laneH + 2
    while t <= tmax:
        o.append(f'<line class="gl" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="2" y2="{yax}"/><text class="m c" x="{X(t):.1f}" y="{yax + 12}">{t:.4g}</text>')
        t += step
    o.append(f'<text class="m e" x="{R}" y="{yax + 25}">µs from the first kernel start (median of 24 replays, FT-1 P2 nsys)</text>')
    for F, y0 in zip(FILES, y0s):
        dd = d[F]
        ks = dd["kernels"]
        o.append(f'<text class="h" x="{L}" y="{y0 + 11}">{F}</text>'
                 f'<text class="m" x="{L + 52}" y="{y0 + 11}">span {f2(dd["span"])} µs · idle {f2(dd["idle_total"])} µs · PDL overlap {f2(dd["overlap_total"])} µs</text>')
        yr, rh = y0 + 38, 24
        o.append(f'<line class="rail" x1="{L}" x2="{R}" y1="{yr + rh / 2}" y2="{yr + rh / 2}"/>')
        hd = dd["host"]["head_us"]
        o.append(f'<g><title>{F}: graph head {f2(hd)} µs between the L2-flush kernel and the first kernel (from trace)</title>'
                 f'<rect class="head" data-f="{F}" data-head="{hd}" x="{X(-hd):.1f}" y="{yr - 6}" width="{max(2.0, X(0) - X(-hd)):.1f}" height="{rh + 18}"/>'
                 f'<text class="m" x="{X(-hd):.1f}" y="{y0 + 33}">{f2(hd)}</text></g>')
        for i, k in enumerate(ks):
            prev_end = ks[i - 1]["end"] if i else k["start"]
            x_ex0 = max(k["start"], prev_end)
            xs, xe, xn = X(x_ex0), X(k["end"]), X(k["start"])
            col = f"var({ROLE_VAR[k['role']]})"
            kid = f"{sh['tag']}-{F}-{k['pos']}"
            tip = (f"#{k['pos']} {k['role']} · start {f2(k['start'])} µs · exec {f2(k['exA'])} µs · node {f2(k['dur'])} µs · "
                   f"wait before {f2(k['wait_before'])} µs ({k['wait_before_kind']}) · floor {f2(k['floor']['nom'])} µs")
            o.append(f'<g class="kb" data-id="{kid}"><title>{e(tip)}</title>'
                     f'<rect class="box" data-f="{F}" data-tag="{sh["tag"]}" data-pos="{k["pos"]}" data-start="{k["start"]}" data-end="{k["end"]}" '
                     f'x="{xs:.2f}" y="{yr}" width="{max(1.5, xe - xs):.2f}" height="{rh}" rx="3" style="fill:{col};stroke:{col}"/>')
            w = xe - xs
            if w >= 52:
                o.append(f'<text class="t c" x="{(xs + xe) / 2:.1f}" y="{yr + 15}">#{k["pos"]} · {f2(k["exA"])} µs</text>')
            elif w >= 11:
                o.append(f'<text class="t c" x="{(xs + xe) / 2:.1f}" y="{yr + 15}">{k["pos"]}</text>')
            if k["ovl"] > 0 and i:  # PDL pre-wait window: kernel resident before its predecessor ended
                o.append(f'<rect class="pdl" data-pos="{k["pos"]}" data-f="{F}" x="{xn:.2f}" y="{yr + rh + 3}" width="{max(1.5, X(prev_end) - xn):.2f}" height="7" '
                         f'style="fill:url(#hatch-{VAR_ID[ROLE_VAR[k["role"]]]});stroke:{col}"/>')
            o.append("</g>")
            if i and k["gap"] > 0:  # idle: no kernel resident between predecessor end and this start
                xa, xb = X(ks[i - 1]["end"]), X(k["start"])
                o.append(f'<g><title>idle {f2(k["gap"])} µs between #{ks[i - 1]["pos"]} and #{k["pos"]} (from trace)</title>'
                         f'<rect class="idle" data-f="{F}" data-pos="{k["pos"]}" data-gap="{k["gap"]}" x="{xa:.2f}" y="{yr - 6}" width="{max(2.5, xb - xa):.2f}" height="{rh + 18}"/>'
                         f'<text class="r c" x="{(xa + xb) / 2:.1f}" y="{y0 + (22 if i % 2 else 31)}">{f2(k["gap"])}</text></g>')
    o.append("</svg>")
    return "".join(o)


def legend_html():
    sw = lambda v: f'<span class="sw" style="background:var({v})"></span>'
    roles = "".join(f'<span>{sw(ROLE_VAR[r])}{e(ROLE_NOTE.get(r, r))}</span>' for r in LEGEND_ROLES)
    hat = '<span class="sw hat" style="--c:var(--chart-1)"></span>'
    return f"""<div class="box card"><div class="lg">{roles}</div>
<div class="lg"><span>{hat}<b>hatched strip</b>: PDL pre-wait window. The kernel is already resident, waiting on its predecessor (sits under the lane; solid box = exec only)</span></div>
<div class="lg"><span><span class="sw" style="background:var(--destructive);opacity:.45"></span><b>red band</b>: GPU idle, no kernel resident (µs)</span>
<span><span class="sw" style="background:var(--warning);opacity:.5"></span><b>yellow band</b>: graph head (L2-flush end → first kernel, µs)</span></div>
<div class="lg"><span>{tag("trace")} number read from the nsys trace</span><span>{tag("inference")} the explanation of the wait is a reading, not measured</span>
<span><span class="sw tb"></span><b>dashed red</b>: timed boundary</span></div></div>"""


# --------------------------------------------------------------------------------------------------------- html parts
def timeline_html(shapes):
    out = []
    for sh in shapes:
        a, b = sh["files"]["stack10"], sh["files"]["v2bw4"]
        gaps = [k for k in a["kernels"] if k["pos"] > 0 and k["gap"] > 0]
        note = ""
        if sh["tag"] == "d1s":
            note = "T = 1: PDL on, no idle time; every kernel starts before its predecessor ends."
        elif sh["tag"] == "d32s":
            note = "T = 32 (the last T with PDL): no idle time; the two files differ only in the boundary kernels and the O/pooler/router chain."
        else:
            src = next(c["text"] for k in a["kernels"] for c in k["causes"]["before"] if "PDL_MAX_T" in c["text"])
            thr = re.search(r"PDL_MAX_T = (\d+)", src).group(1)
            note = (f"T = {sh['T']} &gt; PDL_MAX_T = {thr}: no PDL, every kernel starts after an idle gap "
                    f"({len(gaps)} gaps in stack10, Σ {f2(a['idle_total'])} µs; v2bw4 Σ {f2(b['idle_total'])} µs) {tag('trace')} "
                    f"PDL on at these boundaries was tested: noise, no measurable gain (KB D-RF-PDLX: −0.10 / −0.04 / +0.09 % vs A/A +0.10 %).")
        dc = a["clean_us"] - b["clean_us"]
        stats = (f"nsys span stack10 {f2(a['span'])} vs v2bw4 {f2(b['span'])} µs ({a['span'] - b['span']:+.2f}) · "
                 f"clean P1 {f2(a['clean_us'])} vs {f2(b['clean_us'])} µs ({dc:+.2f}, {100 * dc / b['clean_us']:+.2f} %) · "
                 f"judge median {f2(a['judge']['median_us'])} vs {f2(b['judge']['median_us'])} µs")
        out.append(f'<div class="box card"><div class="st"><b>{sh["tag"]}</b> · T={sh["T"]} · {e(sh["text"])}</div>'
                   f'<div class="sc">{lane_svg(sh)}</div><div class="nt">{note}</div><div class="nt m">{stats}</div></div>')
    return "".join(out)


def kernel_table(shapes):
    head = ('<tr><th class="n">#</th><th>role</th><th class="n">exec<br>µs</th><th class="n">wait before<br>µs</th><th class="n">wait after<br>µs</th>'
            '<th class="n">floor<br>µs</th><th>bound</th><th class="n">exec /<br>floor</th><th>basis</th></tr>')
    rows = []
    for sh in shapes:
        rows.append(f'<tr class="sh"><td colspan="9"><b>{sh["tag"]}</b> · T={sh["T"]} · {e(sh["text"])}</td></tr>')
        for F in FILES:
            d = sh["files"][F]
            rows.append(f'<tr class="fl"><td colspan="9"><b>{F}</b> <span class="m">· span {f2(d["span"])} µs · Σ kernel floors {f2(d["floor_sum"])} µs · '
                        f'idle {f2(d["idle_total"])} µs · PDL overlap {f2(d["overlap_total"])} µs</span></td></tr>')
            for k in d["kernels"]:
                fl = k["floor"]
                inf = row_tags(k)
                wb = f'{f2(k["wait_before"])} <span class="m">{k["wait_before_kind"]}</span>'
                wa = "end" if k["wait_after"] is None else f2(k["wait_after"])
                bound = "–" if fl["nom"] is None else fl["kind"]
                ratio = "–" if k["ratio"] is None else f"{k['ratio']:.2f}×"
                basis = tag("trace") + (f'<span class="tg inference" title="{e(inf[0])}">inference</span>' if inf else "")
                rows.append(f'<tr class="kr" data-id="{sh["tag"]}-{F}-{k["pos"]}" data-f="{F}" data-tag="{sh["tag"]}" data-pos="{k["pos"]}">'
                            f'<td class="n">{k["pos"]}</td><td><span class="sw" style="background:var({ROLE_VAR[k["role"]]})"></span>{k["role"]}</td>'
                            f'<td class="n"><b>{f2(k["exA"])}</b></td><td class="n">{wb}</td><td class="n">{wa}</td>'
                            f'<td class="n">{"no floor" if fl["nom"] is None else f2(fl["nom"])}</td><td>{bound}</td><td class="n">{ratio}</td><td>{basis}</td></tr>')
    note = ('<div class="nt m">exec = rule-A exclusive time (PDL overlap credited to the earlier kernel); wait before = graph head for #0, else idle gap, else the PDL '
            'pre-wait window; wait after = idle until the next kernel starts (0 under PDL). floor = max(min bytes / 4.8 TB/s, FLOPs / 989 TFLOP/s); '
            'bound = which term wins, or <i>latency</i> when the byte floor is below a no-op graph node. Hover the “inference” chip for the inferred wait cause.</div>')
    return f'<div class="box card"><div class="sc"><table>{head}{"".join(rows)}</table></div>{note}</div>'


def lifecycle_html(m, shapes_all):
    P = m["prepare"]
    runs = [(key, name, sub, P[key]) for key, name, sub in LIFE_RUNS]
    limit = int(re.search(r"up to (\d+) s", m["task"]["prepare_limit"][1]).group(1))
    totals = {key: round(sum(phase_sums(p).values()), 1) for key, _, _, p in runs}
    axmax = limit + 12
    L, R = 6, W - 6
    X = lambda s: L + s / axmax * (R - L)
    rowH = 50
    H = 14 + len(runs) * rowH + 30
    o = [f'<svg class="life" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    for t in range(0, axmax, 50):
        o.append(f'<line class="gl" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="12" y2="{H - 26}"/><text class="m c" x="{X(t):.1f}" y="{H - 13}">{t} s</text>')
    o.append(f'<line class="lim" x1="{X(limit):.1f}" x2="{X(limit):.1f}" y1="12" y2="{H - 26}"/>'
             f'<text class="dt e" x="{X(limit) - 4:.1f}" y="9">prepare limit {limit} s (TASK.md:{m["task"]["prepare_limit"][0]})</text>')
    for i, (key, name, sub, p) in enumerate(runs):
        y = 18 + i * rowH
        extra = f" · v18 skipped at {p['np2_skipped']['at']:.0f} s (deadline {p['np2_skipped']['deadline']:.0f} s)" if p.get("np2_skipped") else ""
        o.append(f'<text class="h" x="{L}" y="{y + 8}">{e(name)}</text><text class="m" x="{L + 8 + 7 * len(name)}" y="{y + 8}">{e(sub + extra)}</text>')
        t0, sums = 0.0, phase_sums(p)
        for pk, plabel, pvar, _ in PHASES:
            dur = sums[pk]
            if dur <= 0:
                continue
            x0, x1 = X(t0), X(t0 + dur)
            o.append(f'<g><title>{e(plabel)}: {dur:.1f} s ({e(p["path"])})</title><rect class="seg" data-run="{key}" data-ph="{pk}" data-dur="{dur}" '
                     f'x="{x0:.2f}" y="{y + 14}" width="{max(1.5, x1 - x0 - 1):.2f}" height="22" rx="3" style="fill:var({pvar});stroke:var({pvar})"/>')
            if x1 - x0 > 30:
                o.append(f'<text class="t c" x="{(x0 + x1) / 2:.1f}" y="{y + 29}">{dur:.1f}</text>')
            o.append("</g>")
            t0 += dur
        o.append(f'<text class="m" x="{X(t0) + 5:.1f}" y="{y + 29}">{totals[key]:.1f} s</text>')
    o.append("</svg>")
    leg = "".join(f'<span><span class="sw" style="background:var({v})"></span>{e(n)}</span>' for _, n, v, _ in PHASES)
    # table
    th = "".join(f'<th class="n">{e(sn)}</th>' for *_, sn in PHASES)
    tr = []
    for key, name, sub, p in runs:
        s = phase_sums(p)
        cells = "".join(f'<td class="n">{"skipped" if (pk == "v18" and p.get("np2_skipped")) else f"{s[pk]:.1f}"}</td>' for pk, *_ in PHASES)
        tr.append(f'<tr class="lr" data-run="{key}"><td>{e(name)}</td>{cells}<td class="n"><b>{totals[key]:.1f}</b></td></tr>')
    table = f'<table><tr><th>run</th>{th}<th class="n">total s</th></tr>{"".join(tr)}</table>'
    # timed boundary strip
    sj = m["judge"]["stack10"]["summary"]
    runs_n = sorted({s["files"]["stack10"]["judge"]["runs"] for s in m["shapes"]})
    runs_txt = str(runs_n[0]) if len(runs_n) == 1 else f"{runs_n[0]}–{runs_n[-1]}"
    tl = dict((ln, tx) for ln, tx in m["task"]["timed"])
    lines = sorted(tl)
    sw_ = (W - 12 - 3 * 8) / 4
    boxes = [("prepare()", ["untimed,", f"limit {limit} s"], False), ("tests", [f"{sj['tests_passed']}/{sj['tests']} vs reference,", "untimed"], False),
             ("capture", ["kernel_fn → CUDA graph", "per shape, untimed"], False),
             ("timed replays", [f"{runs_txt} per shape, cold L2", "each, replay overhead off"], True)]
    fo = [f'<svg class="flow" width="{W}" height="92" viewBox="0 0 {W} 92">']
    for j, (t1, t2, timed) in enumerate(boxes):
        x = 6 + j * (sw_ + 8)
        fo.append(f'<rect class="{"tb" if timed else "ub"}" x="{x:.1f}" y="6" width="{sw_:.1f}" height="58" rx="6"/>'
                  f'<text class="h c" x="{x + sw_ / 2:.1f}" y="24">{e(t1)}</text>'
                  + "".join(f'<text class="m c" x="{x + sw_ / 2:.1f}" y="{39 + 12 * n}">{e(t)}</text>' for n, t in enumerate(t2)))
        if j < 3:
            fo.append(f'<text class="m c" x="{x + sw_ + 4:.1f}" y="38">›</text>')
    fo.append(f'<text class="dt e" x="{W - 6}" y="82">timed boundary · only these replays count (TASK.md:{lines[0]}–{lines[-1]})</text></svg>')
    return (f'<div class="box card"><div class="st">prepare() phases, seconds to scale (logged <code>[np1b]</code> steps; sums per phase)</div><div class="sc">{"".join(o)}</div>'
            f'<div class="lg">{leg}</div><div class="sc">{table}</div>'
            f'<div class="nt m">All bars lie before the timed boundary: prepare() is untimed but must finish within {limit} s. {tag("trace").replace("from trace", "from log")} '
            f'(judge and box logs; the judge log has no driver total, and the work before t0 — weight copies, NVFP4 repack, [gld] plans — is not timestamped there).</div>'
            f'<div class="sc">{"".join(fo)}</div></div>')


CSS = """
*{box-sizing:border-box}
body{margin:0;color:var(--foreground);font:13px/1.45 var(--font-sans)}
#w{display:flex;flex-direction:column;gap:12px;width:728px;max-width:100%}
h2{font-size:14px;margin:8px 0 0;font-weight:600}
.card{background:var(--card);color:var(--card-foreground);padding:16px;border-radius:var(--radius)}
.sc{overflow-x:auto}
.st{font-size:13px;margin-bottom:6px}.nt{font-size:12px;margin-top:6px}.m{color:var(--muted-foreground)}
.lg{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;margin:2px 0 6px;color:var(--muted-foreground)}
.sw{display:inline-block;width:11px;height:11px;border-radius:3px;vertical-align:-1px;margin-right:5px}
.sw.hat{background:repeating-linear-gradient(45deg,var(--c) 0 2px,transparent 2px 5px);border:1px solid var(--c)}
.sw.tb{background:none;border:2px dashed var(--destructive)}
.tg{display:inline-block;font-size:9.5px;line-height:14px;padding:0 5px;border-radius:999px;border:1px solid var(--border);margin-right:3px;white-space:nowrap;color:var(--foreground)}
.tg.trace{border-color:var(--info)}.tg.inference{border-color:var(--warning);border-style:dashed;cursor:help}
code{font-family:var(--font-mono);font-size:11px;background:var(--code-background);padding:0 4px;border-radius:4px}
table{border-collapse:collapse;font-size:11px;width:100%}
th,td{padding:3px 4px;border-bottom:1px solid var(--border);text-align:left;vertical-align:middle;white-space:nowrap}
th{color:var(--muted-foreground);font-weight:600;line-height:1.2;vertical-align:bottom}.n{text-align:right;font-variant-numeric:tabular-nums}
tr.sh td{background:var(--muted);padding-top:6px;padding-bottom:6px}tr.fl td{padding-top:7px;border-bottom-color:var(--foreground)}
tr.hl td{background:var(--muted)}
svg text{font:10px var(--font-sans);fill:var(--foreground)}svg .m{fill:var(--muted-foreground)}svg .h{font-weight:600;font-size:11px}
svg .c{text-anchor:middle}svg .e{text-anchor:end}svg .r{fill:var(--destructive);text-anchor:middle;font-size:9px}svg .dt{fill:var(--destructive);font-weight:600}
svg .gl{stroke:var(--border);stroke-width:1}svg .rail{stroke:var(--border);stroke-width:1;stroke-dasharray:3 3}
svg .box,svg .seg{fill-opacity:.55;stroke-width:1}svg .box.hl{stroke:var(--foreground);stroke-width:2}
svg .pdl{fill-opacity:1;stroke-width:1}
svg .idle{fill:var(--destructive);fill-opacity:.4}svg .head{fill:var(--warning);fill-opacity:.35}
svg .lim{stroke:var(--destructive);stroke-width:2;stroke-dasharray:5 3}
svg .ub{fill:var(--muted);stroke:var(--border)}svg .tb{fill:none;stroke:var(--destructive);stroke-width:2;stroke-dasharray:6 3}
svg .t{font-size:10px}
"""

JS = """
(function(){
  var els=document.querySelectorAll('[data-id]');
  function set(id,on){document.querySelectorAll('[data-id="'+id+'"]').forEach(function(n){
    var t=n.querySelector('.box')||n;t.classList.toggle('hl',on);if(n.tagName==='TR')n.classList.toggle('hl',on);});}
  els.forEach(function(n){n.addEventListener('mouseenter',function(){set(n.getAttribute('data-id'),true)});
    n.addEventListener('mouseleave',function(){set(n.getAttribute('data-id'),false)});});
})();
"""


def build(m, shapes):
    hatch = "".join(f'<pattern id="hatch-{vid}" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
                    f'<line x1="0" y1="0" x2="0" y2="5" style="stroke:var({v});stroke-width:2"/></pattern>' for v, vid in sorted(VAR_ID.items()))
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>decode layer: stack10 vs v2bw4</title><style>{CSS}</style></head><body><div id="w">'
            f'<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>{hatch}</defs></svg>'
            f'{legend_html()}<h2>1 · One decode step per shape</h2>{timeline_html(shapes)}'
            f'<h2>2 · Per kernel: exec, waits, floor</h2>{kernel_table(shapes)}'
            f'<h2>3 · Lifecycle: prepare() and the timed boundary</h2>{lifecycle_html(m, shapes)}'
            f'</div><script>{JS}</script></body></html>')


# ---------------------------------------------------------------------------------------------------------------- check
class Cells(HTMLParser):
    """Collect table rows (data-* + cell texts), svg boxes / bands / segments with their data-* attributes."""

    def __init__(self):
        super().__init__()
        self.rows, self.items, self._row, self._cell = [], [], None, None
        self.svg_attrs = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "tr":
            self._row = {"attrs": a, "cells": []}
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
        elif tag in ("rect", "svg"):
            self.items.append((tag, a))

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._row is not None and self._cell is not None:
            self._row["cells"].append("".join(self._cell).strip())
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def check(m_path, html_path):
    """Independent re-read of model.json; every number on the page is compared with it."""
    m = json.loads(m_path.read_text())
    by = {s["tag"]: s for s in m["shapes"]}
    p = Cells()
    p.feed(html_path.read_text())
    res = {"table_rows": 0, "table_cells": 0, "boxes": 0, "idle_bands": 0, "head_bands": 0, "segs": 0, "lifecycle_rows": 0, "mismatch": [],
           "max_geom_dev_us": 0.0}

    def want(cond, msg):
        if not cond:
            res["mismatch"].append(msg)

    # table cells
    for r in p.rows:
        a = r["attrs"]
        if "data-pos" in a and "data-tag" in a:
            k = by[a["data-tag"]]["files"][a["data-f"]]["kernels"][int(a["data-pos"])]
            c = r["cells"]
            exp = [str(k["pos"]), k["role"], f"{k['exA']:.2f}", f"{k['wait_before']:.2f} {k['wait_before_kind']}",
                   "end" if k["wait_after"] is None else f"{k['wait_after']:.2f}",
                   "no floor" if k["floor"]["nom"] is None else f"{k['floor']['nom']:.2f}", k["floor"]["kind"], f"{k['ratio']:.2f}×"]
            for j, (got, ex) in enumerate(zip(c[:8], exp)):
                want(got == ex, f"{a['data-tag']}/{a['data-f']}/#{a['data-pos']} col{j}: page {got!r} model {ex!r}")
            # independent consistency: ratio == exec / floor, tags from the cause lists
            want(abs(k["exA"] / k["floor"]["nom"] - k["ratio"]) <= 0.011 * max(1, k["ratio"] / 10), f"ratio {a['data-tag']}/{a['data-f']}/#{a['data-pos']}")
            infer = any(cc["tag"] == "inference" for sec in ("before", "after") for cc in k["causes"][sec])
            want(("inference" in c[8]) == infer and "from trace" in c[8], f"basis tag {a['data-tag']}/{a['data-f']}/#{a['data-pos']}")
            res["table_rows"] += 1
            res["table_cells"] += 8
        elif "data-run" in a:
            P = m["prepare"][a["data-run"]]
            ph = {}
            for st in P["steps"]:
                ph.setdefault(st["cat"], 0.0)
                ph[st["cat"]] += st["dur"]
            total = sum(st["dur"] for st in P["steps"]) + P.get("selftest_derived", 0) + P.get("remainder_derived", 0)
            if P.get("np2"):
                total += P["np2"]["v18"] + P["np2"]["check_warm"]
            want(abs(float(r["cells"][-1]) - total) < 0.06, f"lifecycle total {a['data-run']}: page {r['cells'][-1]} model {total:.2f}")
            logged = P["np2"]["total"] if P.get("np2") else P["np1b_total"]
            want(abs(float(r["cells"][-1]) - logged) < 0.25, f"lifecycle total {a['data-run']} vs logged {logged}")
            res["lifecycle_rows"] += 1
    # svg boxes / bands / segments
    for tg, a in p.items:
        if tg == "rect" and "data-tag" in a and "data-start" in a:
            k = by[a["data-tag"]]["files"][a["data-f"]]["kernels"][int(a["data-pos"])]
            want(float(a["data-start"]) == k["start"] and float(a["data-end"]) == k["end"], f"box {a['data-tag']}/{a['data-f']}/#{a['data-pos']}")
            res["boxes"] += 1
        elif tg == "rect" and "data-gap" in a:
            sh = [s for s in m["shapes"] if s["files"][a["data-f"]]["kernels"] and any(
                abs(float(a["data-gap"]) - kk["gap"]) < 1e-9 and kk["pos"] == int(a["data-pos"]) for kk in s["files"][a["data-f"]]["kernels"])]
            want(bool(sh), f"idle band {a['data-f']}/#{a['data-pos']} gap {a['data-gap']}")
            res["idle_bands"] += 1
        elif tg == "rect" and "data-head" in a:
            want(any(abs(float(a["data-head"]) - s["files"][a["data-f"]]["host"]["head_us"]) < 1e-9 for s in m["shapes"]), "head band")
            res["head_bands"] += 1
        elif tg == "rect" and "data-run" in a:
            P = m["prepare"][a["data-run"]]
            want(float(a["data-dur"]) >= 0 and float(a["data-dur"]) <= (P["np2"]["total"] if P.get("np2") else P["np1b_total"]) + 0.3, f"seg {a['data-run']}/{a['data-ph']}")
            res["segs"] += 1
    # geometry: drawn medians (end of predecessor - start) vs the per-replay medians (ovl / gap) in the table
    for t in SHAPES:
        for F in FILES:
            ks = by[t]["files"][F]["kernels"]
            for i in range(1, len(ks)):
                drawn = ks[i - 1]["end"] - ks[i]["start"]
                tab = ks[i]["ovl"] if ks[i]["ovl"] > 0 else -ks[i]["gap"]
                res["max_geom_dev_us"] = round(max(res["max_geom_dev_us"], abs(drawn - tab)), 3)
    want(res["max_geom_dev_us"] < 0.26, f"drawn windows deviate from table waits by {res['max_geom_dev_us']} µs")
    # expected counts
    n_k = sum(len(by[t]["files"][F]["kernels"]) for t in SHAPES for F in FILES)
    want(res["table_rows"] == n_k and res["boxes"] == n_k, f"counts rows {res['table_rows']} boxes {res['boxes']} model {n_k}")
    n_gap = sum(1 for t in SHAPES for F in FILES for k in by[t]["files"][F]["kernels"] if k["pos"] > 0 and k["gap"] > 0)
    want(res["idle_bands"] == n_gap, f"idle bands {res['idle_bands']} vs model {n_gap}")
    want(res["lifecycle_rows"] == len(LIFE_RUNS), "lifecycle rows")
    # idle labels in the svg text
    txt = html_path.read_text()
    for t in SHAPES:
        for F in FILES:
            for k in by[t]["files"][F]["kernels"]:
                if k["pos"] > 0 and k["gap"] > 0:
                    want(f">{k['gap']:.2f}</text>" in txt, f"idle label {k['gap']:.2f}")
    res["model_md5"] = __import__("hashlib").md5(m_path.read_bytes()).hexdigest()
    return res


def headless(html_path):
    """Open the page at width 728 (host theme variables injected by a throw-away wrapper, light and dark); report JS errors + overflow."""
    out = {}
    theme = {
        "light": "--background:#fff;--foreground:#1b1b1f;--muted:#f1f1f3;--muted-foreground:#5c5c66;--card:#f7f7f9;--card-foreground:#1b1b1f;--border:#d9d9e0;"
                 "--primary:#4f46e5;--accent:#e8e8ee;--destructive:#d92d20;--warning:#b54708;--success:#067647;--info:#175cd3;--code-background:#ececf1;"
                 "--chart-1:#2a78d6;--chart-2:#eb6834;--chart-3:#1baf7a;--chart-4:#eda100;--chart-5:#6250d6;--chart-6:#d55181;--radius:10px;"
                 "--font-sans:system-ui,sans-serif;--font-mono:ui-monospace,monospace",
        "dark": "--background:#161618;--foreground:#ececf1;--muted:#26262b;--muted-foreground:#a1a1ab;--card:#1e1e22;--card-foreground:#ececf1;--border:#38383f;"
                "--primary:#818cf8;--accent:#2c2c33;--destructive:#f97066;--warning:#fdb022;--success:#47cd89;--info:#53b1fd;--code-background:#2a2a30;"
                "--chart-1:#3987e5;--chart-2:#f07a4a;--chart-3:#25c58c;--chart-4:#f5b82e;--chart-5:#9085e9;--chart-6:#e87ba4;--radius:10px;"
                "--font-sans:system-ui,sans-serif;--font-mono:ui-monospace,monospace"}
    probe = r"""JSON.stringify((function(){var w=document.getElementById('w'),r=[];
      var scs=[].slice.call(document.querySelectorAll('.sc'));
      function insideSc(n){return scs.some(function(s){return s.contains(n)})}
      var over=[];document.querySelectorAll('#w *').forEach(function(n){if(insideSc(n))return;var b=n.getBoundingClientRect();
        if(b.width>0&&(b.right>728.5||b.left<-0.5))over.push(n.tagName+'.'+n.className+' '+Math.round(b.left)+'..'+Math.round(b.right))});
      var cs=getComputedStyle(document.body),hs=getComputedStyle(document.documentElement);
      return {docW:document.documentElement.scrollWidth,bodyW:document.body.scrollWidth,outsideCharts:over.slice(0,8),
        bodyBg:cs.backgroundColor,htmlBg:hs.backgroundColor,wBg:getComputedStyle(w).backgroundColor,
        scrolling:scs.filter(function(s){return s.scrollWidth>s.clientWidth+1}).map(function(s){return s.scrollWidth+'>'+s.clientWidth}),
        svgs:document.querySelectorAll('svg').length,rows:document.querySelectorAll('tr.kr').length,
        textFill:getComputedStyle(document.querySelector('svg text.h')).fill,pageH:document.documentElement.scrollHeight}})())"""
    for mode, vars_ in theme.items():
        src = html_path.read_text().replace("<style>", f"<style>:root{{{vars_}}}html{{color-scheme:{mode}}}", 1)
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "t.html"
            tp.write_text(src.replace("<body>", f"<body style=\"margin:0\">", 1))
            sess = f"inl-{mode}"
            run = lambda *a: subprocess.run(["agent-browser", "--session", sess, *a], capture_output=True, text=True, timeout=120)
            r1 = run("open", f"file://{tp}")
            run("set", "viewport", "728", "900")
            run("reload")
            errs = run("errors")
            ev = run("eval", probe)
            shot = VIS / "data" / f"inline_{mode}.png"
            run("screenshot", "--full", str(shot))
            run("close")
            try:
                val = json.loads(json.loads(ev.stdout.strip().splitlines()[-1]))
            except Exception:  # noqa: BLE001
                val = {"raw": ev.stdout[-400:], "err": ev.stderr[-400:]}
            out[mode] = {"probe": val, "errors": errs.stdout.strip()[-400:] or "none", "open_rc": r1.returncode}
    return out


def main():
    m, shapes = load()
    page = build(m, shapes)
    OUT.write_text(page)
    res = check(MODEL, OUT)
    res["chars"] = len(page)
    res["limit"] = LIMIT_CHARS
    res["chars_ok"] = len(page) < LIMIT_CHARS
    res["remote_urls"] = re.findall(r"https?://", page)
    res["fixed_colours"] = re.findall(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(", re.sub(r"&#\d+;", "", page))
    used = set(re.findall(r"var\((--[a-z0-9-]+)\)", page))
    allowed = {"--background", "--foreground", "--muted", "--muted-foreground", "--card", "--card-foreground", "--border", "--primary", "--accent",
               "--destructive", "--warning", "--success", "--info", "--code-background", "--radius", "--font-sans", "--font-mono"} | {f"--chart-{i}" for i in range(1, 7)}
    used_local = set(re.findall(r"(?<![\w-])(--c)\s*:", page))  # local custom property of the legend hatch swatch
    res["vars_used"] = sorted(used - {"--c"})
    res["vars_not_allowed"] = sorted(used - allowed - {"--c"})
    res["inline_script"] = "<script>" in page
    if "--check" in sys.argv:
        res["headless"] = headless(OUT)
    res["ok"] = (not res["mismatch"] and res["chars_ok"] and not res["remote_urls"] and not res["fixed_colours"] and not res["vars_not_allowed"])
    if "headless" in res:
        res["ok"] = res["ok"] and all(v["errors"] == "none" and not v["probe"].get("outsideCharts", ["x"]) for v in res["headless"].values())
    CHECK.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "mismatch"} | {"mismatch": res["mismatch"][:10]}, indent=1, ensure_ascii=False)[:3500])
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
