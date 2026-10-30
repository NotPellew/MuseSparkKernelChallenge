"""Readers for the window-B full-timing outputs: FT-2 (`h200/spec/ft2/`), the all-kernel phase pass (`h200/spec/ft_phase/`) and the
P1 file of FT-1 (`h200/spec/ft1/`).  Each function only parses; `tt/inputs.py` maps the result onto the build_table objects.

FT-2 / ft_phase job directory (written by `ftdrv.py` + `nsys_report.py` + `phase_report.py`):
  time_A.jsonl / time_B.jsonl   one line per shape: index, label, weight, load, n, p10_us, p50_us, p90_us, min_us, runs_us,
                                task_floor_us, ref_floor_us, component_floor_us, route, overhead_ns          (P1, process A and B)
  kernels_n.csv                 shape_idx, shape, weight, ordinal, kernel, dur_us, dur_p10, dur_p90, excl_us, overlap_us, start_us, exclb_us
  gaps_n.csv                    shape_idx, shape, before_ordinal, after_ordinal, before, after, gap_us, n_present
  shapes_n.csv                  shape_idx, shape, weight, n, n_odd, n_kernels, span_us, span_p10, span_p90, head_us
  meta_time_<A|B>.json          route table of each process (bf16), gpu, overhead
  smi_p1A.csv / smi_p1B.csv     nvidia-smi 100 ms log (same line format as the c7 logs; FT counts only utilization >= 50 % as busy)
  phase_<key>_c<N>.csv          (ft_phase) kernel x phase rows: problem, shape, ordinal, kernel, phase, samples, sample_share, exec_warp_insts,
                                exec_share, n_static_insts, phase_us, kernel_clean_us, top_stalls, label
FT-1 P1 (`<res>/<p>/p1/time_main.json`): {"overhead": {...}, "shapes": {"<idx>": {"idx","tag","text","seed","T","sides": {side:
  {"routing": {"routes","distinct","src"} | null, "median_us","p10_us","p90_us","runs_us","median_minus_ov_us","check"}}}}}.

Nothing here invents a number: every value is copied from a file column.  Floors are NEVER read from these files (build_table computes
them from `reference.py`); the files' `task_floor_us` / `floor_sol_us` are only returned for the cross-check test.
"""
import csv
import json
from pathlib import Path
import re

from .. import roles
from ..model import KernelObs, PhaseObs

TASK_PATH = {"decode_layer": "problems/decode_layer/TASK.md", "prefill_layer": "problems/prefill_layer/TASK.md",
             "moe_w4a16": "problems/moe_w4a16/TASK.md", "attention_decode": "problems/attention_decode/TASK.md", "bf16_proj": "TASK.md"}
DEFAULT_OVERHEAD_US = 4.06      # ft2_report.py: used when the measured replay overhead is unusable (0 / missing), the judge's median
LOW_SAMPLES = 300               # phase_report.py LOW_SAMPLES
NO_DATA = "no phase data"       # phase name of the explicit no-data row (tools/ft1_phase_split.py)
SMI_BUSY_UTIL = 50              # ftlib.smi_summary busy criterion (the c7 reader of build_table counts util > 0)


def _num(v):
    try:
        return None if v in ("", None) else float(v)
    except ValueError:
        return None


def parse_shape(text):
    """`replica_core.parse_shape`: 'batch 1, ctx 80000, layer sliding' -> {batch: 1, ...}"""
    case = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        key, _, val = part.partition(" ")
        val = val.strip()
        for conv in (int, float):
            try:
                val = conv(val)
                break
            except ValueError:
                pass
        case[key] = val
    return case


def task_cases(root, problem):
    """The scored shapes of a problem's TASK.md, in table order (= the `shape_idx` / `index` of every FT job):
    [dict(idx, case (build_table keys), label (replica_core.case_label), text, load, weight, task_floor_us)]."""
    text = (Path(root) / TASK_PATH[problem]).read_text()
    row = re.compile(r"^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*([\d.,]+)\s*µs\s*\|\s*$")
    out = []
    for line in text.splitlines():
        m = row.match(line)
        if not m:
            continue
        c = parse_shape(m.group(2))
        c["load"] = m.group(1)
        label = " ".join(f"{k}={c[k]}" for k in sorted(c))           # replica_core.case_label of {shape fields + load}
        out.append(dict(idx=len(out), case=roles.case_from_label(problem, c), label=label, text=m.group(2), load=m.group(1),
                        weight=int(m.group(3)), task_floor_us=float(m.group(4).replace(",", ""))))
    return out


# ------------------------------------------------------------------------------------------------ P1 (time_A / time_B)
def _jsonl(path):
    out = {}
    for ln in Path(path).read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[int(r["index"])] = r
    return out


def read_p1(dir_, problem, process="A", pair="B", overhead_default_us=DEFAULT_OVERHEAD_US):
    """-> {index: dict(case, label, clean_us, p50_us, overhead_us, overhead_note, n, p10_us, p90_us, pair_p50_us, aa_pct, route,
    task_floor_us, ref_floor_us)}.  clean_us = P1 p50 of `process` MINUS the replay overhead (ft2_report.py / FT-1 convention);
    the measured overhead is used when positive, else the judge's 4.06 us (as ft2_report.py does, and says so)."""
    d = Path(dir_)
    A = _jsonl(d / f"time_{process}.jsonl")
    B = _jsonl(d / f"time_{pair}.jsonl") if pair and (d / f"time_{pair}.jsonl").exists() else {}
    out = {}
    for i, a in sorted(A.items()):
        ov_ns = a.get("overhead_ns")
        ov = ov_ns / 1e3 if ov_ns else overhead_default_us
        b = B.get(i)
        out[i] = dict(case=roles.case_from_label(problem, a["label"]), label=a["label"], weight=a.get("weight"), load=a.get("load"),
                      p50_us=a["p50_us"], p10_us=a["p10_us"], p90_us=a["p90_us"], n=a["n"], overhead_us=ov,
                      overhead_note=("measured" if ov_ns else f"measured value unusable (0): the judge median {overhead_default_us} us is used"),
                      clean_us=a["p50_us"] - ov, pair_p50_us=None if b is None else b["p50_us"],
                      aa_pct=None if b is None else 100 * abs(a["p50_us"] - b["p50_us"]) / a["p50_us"],
                      route=a.get("route"), task_floor_us=a.get("task_floor_us"), ref_floor_us=a.get("ref_floor_us"),
                      routing=pool_routing(a.get("routing")))
    return out


def pool_routing(rec):
    """PROPOSED time_*.jsonl field `routing` (NOT written by h200/spec/ft_phase/ftdrv.py yet, see WINDOWB_GAPS.md B1): one
    {"routes": int, "distinct": int, "src": str} per input of the traced run's fresh-input pool; -> their mean (the table uses it as the
    ACTUAL routing; the reference's own bound applies ROUTING_SHARE to the mean over inputs).  None when absent / all null."""
    if not rec:
        return None
    items = [r for r in (rec if isinstance(rec, list) else [rec]) if r and r.get("distinct") is not None]
    if not items:
        return None
    return dict(routes=sum(r["routes"] for r in items) / len(items), distinct=sum(r["distinct"] for r in items) / len(items),
                src=f"mean over {len(items)} pool input(s): {items[0].get('src', '')}")


def read_route_tables(dir_, process="A"):
    p = Path(dir_) / f"meta_time_{process}.json"
    return json.loads(p.read_text()).get("route_table", {}) if p.exists() else {}


# ------------------------------------------------------------------------------------------------ P2 (kernels_n / gaps_n / shapes_n)
def _rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def read_nsys(dir_, problem, tag="n"):
    """-> {shape_idx: dict(case, label, span_us, n, n_odd, head_us, kernels [KernelObs], source)}.  A shape the driver failed on
    (n = 0, empty span) is returned with kernels = [] and is skipped by the caller."""
    d = Path(dir_)
    sh = {int(r["shape_idx"]): r for r in _rows(d / f"shapes_{tag}.csv")}
    ker, gaps = {}, {}
    for r in _rows(d / f"kernels_{tag}.csv"):
        ker.setdefault(int(r["shape_idx"]), []).append(r)
    gp = d / f"gaps_{tag}.csv"
    for r in (_rows(gp) if gp.exists() else []):
        key = (int(r["shape_idx"]), int(r["after_ordinal"]))
        gaps[key] = gaps.get(key, 0.0) + float(r["gap_us"])
    src = str(d / f"kernels_{tag}.csv")
    out = {}
    for i, s in sorted(sh.items()):
        span = _num(s["span_us"])
        ks = []
        for r in sorted(ker.get(i, []), key=lambda r: int(r["ordinal"])):
            if "exclb_us" not in r or r["exclb_us"] in ("", None):
                raise ValueError(f"{src}: no exclb_us column (rule B): the node trace is from a pre-rule-B nsys_report.py")
            o = int(r["ordinal"])
            ks.append(KernelObs(name=r["kernel"], pos=o, dur_us=float(r["dur_us"]), excl_a_us=float(r["excl_us"]),
                                excl_b_us=float(r["exclb_us"]), overlap_us=float(r["overlap_us"]), gap_before_us=gaps.get((i, o), 0.0),
                                grid=None, source=src, pass_name="nsys",
                                note=f"dur p10 {r['dur_p10']} p90 {r['dur_p90']} us; start +{r['start_us']} us"))
        out[i] = dict(case=roles.case_from_label(problem, s["shape"]), label=s["shape"], span_us=span, n=int(s["n"] or 0),
                      n_odd=int(s["n_odd"] or 0), head_us=_num(s["head_us"]), kernels=ks if span is not None else [], source=src)
    return out


# ------------------------------------------------------------------------------------------------ phase pass
def _norm(n):
    """phase_report.norm: kernel name -> comparison key (name before '(', no 'void', no spaces, lower case, 40 chars)"""
    n = re.sub(r"\(.*$", "", n.strip())
    n = re.sub(r"^void\s+", "", n)
    return re.sub(r"\s+", "", n).lower()[:40]


def align_blocks(blocks, nsys_kernels, tol_us=0.002):
    """Phase blocks (one per profiled kernel, ncu order) -> the nsys KernelObs of the same shape.  `phase_report._norm` cuts a name at
    its first '(' and so reduces every `sk2_kernel<(int)1, ...>` / `lsk_kernel<(int)...>` instantiation to the same key; the match
    therefore walks the nsys kernels in order (memset / memcpy nodes skipped, as `phase_report.align_times` does) and takes the next
    one with the same key AND the block's own `kernel_clean_us` (= that kernel's node duration, 3 decimals), else the next with the
    same key, else the same ordinal when the lists have equal length.  A block with `nsys_pos` (the FT-1 phase files of
    tools/ft1_phase_split.py) is matched to the nsys kernel of that position, no guessing.  -> [(KernelObs | None, how)]"""
    ks = [k for k in nsys_kernels if not k.name.startswith("[CUDA")]
    out, j = [], 0
    by_pos = {k.pos: k for k in ks}
    for i, b in enumerate(blocks):
        if b.get("nsys_pos") is not None:      # tools/ft1_phase_split.py writes the P2 position of every kernel it describes
            hit = by_pos.get(b["nsys_pos"])
            out.append((hit, "FT-1 P2 position") if hit is not None else (None, "unmatched"))
            continue
        nb = _norm(b["kernel"])
        cand = [t for t in range(j, len(ks)) if _norm(ks[t].name) == nb]
        hit = next((t for t in cand if b["clean_us"] is not None and abs(ks[t].dur_us - b["clean_us"]) <= tol_us), None)
        how = "name+time"
        if hit is None and cand:
            hit, how = cand[0], "name"
        if hit is None and len(ks) == len(blocks):
            hit, how = i, "ordinal"
        if hit is None:
            out.append((None, "unmatched"))
            continue
        if b["clean_us"] is not None and abs(ks[hit].dur_us - b["clean_us"]) > tol_us:
            how += f" (clean time {b['clean_us']} != nsys dur {ks[hit].dur_us})"
        out.append((ks[hit], how))
        j = hit + 1
    return out


def read_phase_csvs(paths):
    """phase_<key>_c<N>.csv files -> {shape label: [block]} ; block = dict(ordinal, kernel (short), phases {name: row},
    reasons {name: row}, samples (total), clean_us, top_stalls).  Rows with a phase `reason:*` are the stall-reason slicing."""
    shapes = {}
    for p in paths:
        for r in _rows(p):
            blocks = shapes.setdefault(r["shape"], {})
            b = blocks.setdefault(int(r["ordinal"]), dict(ordinal=int(r["ordinal"]), kernel=r["kernel"], phases={}, reasons={},
                                                          clean_us=_num(r.get("kernel_clean_us")), file=str(p), samples=0.0,
                                                          nsys_pos=None if _num(r.get("nsys_pos")) is None else int(float(r["nsys_pos"])),
                                                          nodata=None))
            if r["phase"] == NO_DATA:        # ft1_phase_split.py: an explicit row for a kernel without phase data (reason in `reason`)
                b["nodata"] = r
            elif r["phase"].startswith("reason:"):
                b["reasons"][r["phase"][7:]] = r
            else:
                b["phases"][r["phase"]] = r
                b["samples"] += float(r["samples"] or 0)
    return {sh: [bl[o] for o in sorted(bl)] for sh, bl in shapes.items()}


def phase_obs(candidate, problem, label, block, kobs, how, include_reasons=False, source=""):
    """One PhaseObs per phase with samples > 0 of one kernel block (descriptive shares only, never a time to gain)."""
    case = roles.case_from_label(problem, label)
    role, _ = roles.role_of(kobs.name, problem) if kobs is not None else ("unmapped", "")
    tot = block["samples"]
    notes = []
    if block.get("nodata"):      # explicit "no phase data" row: the kernel is in the replay, nothing was sampled
        nd = block["nodata"]
        if kobs is None:
            return []
        return [PhaseObs(candidate=candidate, problem=problem, case=case, kernel_role=role, phase=NO_DATA, us=None, share=None, method="no_data",
                         source=source or block["file"], pass_name="ft1_phase_split.py (FT-1 P3 ncu node report)",
                         note=nd.get("reason") or "no reason given", order=100, kernel_clean_us=kobs.dur_us, kernel_pos=kobs.pos)]
    if tot < LOW_SAMPLES:
        notes.append(f"LOW: only {tot:.0f} warp-stall samples (< {LOW_SAMPLES}), shares noisy")
    oth = block["phases"].get("other")
    if oth and tot and float(oth["samples"]) / tot > 0.5:
        notes.append(f"weak table: `other` holds {100 * float(oth['samples']) / tot:.0f} % of the samples")
    if kobs is None:
        notes.append("kernel not found in kernels_n.csv: attached to no kernel row")
    elif how not in ("name+time", "FT-1 P2 position"):
        notes.append(f"ncu block aligned to the nsys kernel by {how}")
    rows = [(n, r, False) for n, r in block["phases"].items()] + ([(n, r, True) for n, r in block["reasons"].items()] if include_reasons else [])
    rows = [(n, r, rs) for n, r, rs in rows if float(r["samples"] or 0) > 0]
    rows.sort(key=lambda x: (x[2], -float(x[1]["sample_share"] or 0)))
    out = []
    for i, (name, r, rs) in enumerate(rows):
        note = [f"{r['samples']} of {tot:.0f} warp-stall samples (the share is warp-weighted, not time-weighted)"]
        if rs:
            note.append("stall reason at any PC: an independent slicing, does not partition with the opcode phases")
        elif r.get("top_stalls"):
            note.append(f"top stalls {r['top_stalls']}")
        if _num(r.get("phase_us")) is not None:
            note.append(f"ft_phase file: share x {r.get('time_basis') or 'node duration'} {_num(r['phase_us']):.3f} us")
        out.append(PhaseObs(candidate=candidate, problem=problem, case=case, kernel_role=role, phase=("reason:" + name) if rs else name, us=None, share=float(r["sample_share"] or 0), method="ncu_share", source=source or block["file"],
                            pass_name="ft_phase ncu SourceCounters PC sampling (phase_attr.py rules)",
                            note="; ".join(note + notes), order=100 + i, kernel_clean_us=None if kobs is None else kobs.dur_us,
                            kernel_pos=None if kobs is None else kobs.pos, stall_reason=rs))
    return out


# ------------------------------------------------------------------------------------------------ FT-1 P1
def read_ft1_p1(path, problem, root, side="board", aa_path=None):
    """FT-1 `p1/time_main.json` -> {idx: dict(case, clean_us, median_us, ov_us, n, p10_us, p90_us, aa_pct, routing)}.
    The shape of `idx` is the idx-th scored row of the problem's TASK.md (FT-1 writes only the shape text, no load)."""
    d = json.loads(Path(path).read_text())
    aa = json.loads(Path(aa_path).read_text()) if aa_path else None
    tc = task_cases(root, problem)
    ov = d["overhead"]["overhead_ns"] / 1e3 if d.get("overhead") else None
    out = {}
    for k, row in sorted(d["shapes"].items(), key=lambda kv: int(kv[0])):
        i = int(k)
        if side not in row["sides"]:
            continue
        t = tc[i]
        if row.get("text") and row["text"] != t["text"]:
            raise ValueError(f"{path}: shape {i} text {row['text']!r} != TASK.md row {t['text']!r}")
        s = row["sides"][side]
        if "median_us" not in s:
            continue
        a = aa["shapes"].get(k, {}).get("sides", {}).get(side) if aa else None
        out[i] = dict(case=t["case"], clean_us=s.get("median_minus_ov_us", s["median_us"] - (ov or 0.0)), median_us=s["median_us"],
                      ov_us=ov, n=len(s.get("runs_us", [])), p10_us=s.get("p10_us"), p90_us=s.get("p90_us"),
                      aa_pct=None if not a else 100 * abs(a["median_us"] - s["median_us"]) / s["median_us"],
                      routing=dict(s["routing"], src=f"{s['routing'].get('src', '')}; ONE input (the judge case seed) of the FT-1 P1 process")
                      if s.get("routing") else None, check=s.get("check"), task_floor_us=t["task_floor_us"])
    return out


def routing_dicts(rows, source_name, side=""):
    """FT-1 rows (read_ft1_p1) or FT-2-style rows with a `routing` dict -> [dict(case, touched, routes, source)] for ctx.routing.
    FT-1's routing_stats counts the input's LOCAL experts (moe: ids 0..31; decode: (ids - local_start) % 256 < 32), distinct = touched."""
    out = []
    for i, r in sorted(rows.items()):
        rt = r.get("routing")
        if rt and rt.get("distinct") is not None:
            out.append(dict(case=r["case"], touched=rt["distinct"], routes=rt["routes"],
                            source=f"{source_name} shape {i}{' ' + side if side else ''}: {rt.get('src', '')}"))
    return out
