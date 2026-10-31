"""Step 2 of the visuals: data/*.json (extract.py) + FT-1 report rows + stamps + judge profiles + prepare logs -> data/model.json.

Every number in the model is read from a file or computed here from read numbers; every cause line carries a tag:
  trace      = read from the nsys CUPTI kernel / runtime tables (FT-1 P2, 24 replays per shape, medians)
  stamps     = in-graph %globaltimer stamps of the stack10 stamp copy (FT-1 P1s; 3 shapes; stamped lab build)
  source     = read from the candidate file (line cited)
  computed   = arithmetic on measured numbers / the reference formula (stated)
  judge      = okc judge profile JSON / log
  log        = a prepare() log line
  hypothesis = KB / FT-1 report 'why' text (not yet causally tested)
  mechanism  = ncu / nsys gpu-metrics counters (mechanism, not cause)
  inference  = my reading of the above; not measured directly
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIS = HERE.parent
REPO = VIS.parents[2]
DATA = VIS / "data"
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO / "h200"))

BW = 4.8e12            # h200/replica_core.py JUDGE_HW hbm_bytes_per_s (checked below)
FL = 989e12            # h200/replica_core.py JUDGE_HW bf16_dense_flops_per_s
SIDE_FILE = {"cand": "stack10", "board": "v2bw4"}
SRC = {"stack10": "problems/decode_layer/stack/stack10/cand_stack10.py",
       "v2bw4": "problems/decode_layer/np2rr_v2b/cand_v2bw4.py"}
JUDGE = {"stack10": "problems/decode_layer/stack/stack10/profiles/cand_stack10.b51f1ab584ea41e1",
         "v2bw4": "problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.72eeacf87bc548ee"}
FT1_CSV = "h200/results/ft1/decode/ft1_decode.csv"
STAMPS = "h200/results/ft1/phase_split/decode/phases_stamps.json"
REPORT = "h200/results/ft1/decode/report.md"
LOGS = {
    "judge_stack10": (JUDGE["stack10"] + ".log", "judge run b51f1ab5 (stack10), cold judge box", None),
    "judge_v2bw4": (JUDGE["v2bw4"] + ".log", "judge run 72eeacf8 (v2bw4, the board file), cold judge box", None),
    "winC_s10on": ("h200/results/s10_skew_k30/run.log", "window C box, side s10on (first load in a fresh process)", "s10on"),
    "winB_s10on": ("h200/results/s10_skew/cases_run.log", "window B box, side s10on (warm build cache)", "s10on"),
    "ft1_cand": ("h200/results/ft1/decode/p2/nsys_cand.log", "FT-1 P2 nsys run of stack10 (the traced run of the timeline)", None),
    "ft1_board": ("h200/results/ft1/decode/p2/nsys_board.log", "FT-1 P2 nsys run of v2bw4 (the traced run of the timeline)", None),
}
ROLE_KEY = {"qkv": "qkv", "attn": "attention", "o": "o", "pooler": "pooler+router", "router": "router", "moe": "experts",
            "unpooler": "unpooler", "glue": "glue"}
INPUTS = set()


def rd(path):
    INPUTS.add(path)
    return (REPO / path).read_text()


def f3(x):
    return None if x is None else round(float(x), 3)


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def line_of(path, pattern):
    for i, ln in enumerate(rd(path).splitlines(), 1):
        if re.search(pattern, ln):
            return i, ln.strip()
    raise SystemExit(f"{pattern!r} not in {path}")


# ------------------------------------------------------------------------------------------------ inputs
def hw_check():
    from replica_core import JUDGE_FACTS, JUDGE_HW   # noqa: PLC0415
    INPUTS.add("h200/replica_core.py")
    assert JUDGE_HW["hbm_bytes_per_s"] == BW and JUDGE_HW["bf16_dense_flops_per_s"] == FL
    return dict(bw=BW, flops=FL, sms=JUDGE_FACTS["sms"], judge_sm_clock_mhz=JUDGE_FACTS["sm_clock_mhz"],
                src="h200/replica_core.py JUDGE_HW / JUDGE_FACTS")


def ft1_clock():
    """FT-1 report clocks table: busy SM median of the P1 main and P2 nsys runs"""
    out = {}
    for ln in rd(REPORT).splitlines():
        m = re.match(r"\|\s*(p1/clk_main\.csv|p2/clk_nsys_cand\.csv|p2/clk_nsys_board\.csv)\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)", ln)
        if m:
            out[m.group(1)] = dict(busy_n=int(m.group(2)), sm_median=float(m.group(3)), sm_min=float(m.group(4)))
    return out


def ft1_rows():
    rows = list(csv.DictReader(open(REPO / FT1_CSV)))
    INPUTS.add(FT1_CSV)
    busy, tot = {}, {}
    for r in rows:
        if r["kind"] == "busy":
            busy.setdefault((r["file"], r["shape"]), []).append(r)
        elif r["kind"] == "total":
            tot[(r["file"], r["shape"])] = r
    return busy, tot


def stamps():
    d = json.loads(rd(STAMPS))
    out = {}
    tagof = {(1, 1): "d1s", (1, 8): "v1s", (16, 1): "d16s"}
    for s in d["shapes"]:
        c = s["case"]
        assert c["layer"] == "sliding"
        tag = tagof[(c["batch"], c["q_len"])]
        ph = {p["phase"].split(" (")[0]: p for p in s["phases"]}
        w, k = ph["PDL wait"], ph["work"]
        m = re.search(r"includes the tail \(median CTA end -> last CTA end\) ([\d.]+) us", k["note"])
        nc = re.search(r"(\d+) CTAs", w["note"])
        out[(tag, s["kernel_pos"])] = dict(role=s["kernel_role"], node_us=s["kernel_clean_us"], pdl_wait=w["us"], work=k["us"],
                                           tail=float(m.group(1)) if m else None, ctas=int(nc.group(1)) if nc else None,
                                           note=w["note"].split(";")[0] + ";" + w["note"].split(";")[1])
    return out


def judge(fname):
    d = json.loads(rd(JUDGE[fname] + ".json"))
    out = {}
    for b in d["benchmarks"]:
        c = b["case"]
        key = (c["batch"], c["layer"], c["load"])
        ro = b["replay_overhead"]
        out[key] = dict(median_us=b["median_ns"] / 1e3, sol_us=b["speed_of_light_ns"] / 1e3, runs=b["runs"],
                        sum_runs_us=sum(b["runs_ns"]) / 1e3, sglang_us=b["baseline_ns"] / 1e3, speedup=b["speedup"],
                        overhead_us=ro["overhead_ns"] / 1e3, one_us=ro["one_ns"] / 1e3, two_us=ro["two_ns"] / 1e3,
                        gate_us=ro["gate_ns"] / 1e3, sglang_runs=b["baseline_stats"]["runs"])
    return dict(job=d["job_id"], summary=d["summary"], shapes=out)


# ------------------------------------------------------------------------------------------------ prepare logs
STEP_CAT = [("builds", "build (nvcc JIT, 5 extensions in parallel threads)"), ("ma_prepare", "repack + bf16_proj prepare"),
            ("coop sweep", "MoE coop-mode sweep"), ("Marlin bank", "FA3 import + Marlin bank"), ("check", "self-check"),
            ("warm-up", "warm-up")]


def step_cat(label):
    for k, c in STEP_CAT:
        if k in label:
            return c
    return label


def parse_prepare(path, side=None):
    """first prepare block in the log (for a multi-side box log: the block that ends with '<side>: loaded')"""
    lines = rd(path).splitlines()
    if side:
        end = next(i for i, ln in enumerate(lines) if re.search(rf"\] {side}: loaded", ln))
        start = max([i for i in range(end) if "] t=" in lines[i] and "builds" in lines[i]])
        block = lines[start:end + 1]
    else:
        block = lines
    steps, out, prev = [], dict(path=path, side=side), 0.0
    for ln in block:
        m = re.match(r"\[np1b\] t=\s*([\d.]+)s (.+)$", ln)
        if m:
            t = float(m.group(1))
            steps.append(dict(label=m.group(2), t_end=t, dur=round(t - prev, 1), cat=step_cat(m.group(2))))
            prev = t
            continue
        m = re.match(r"\[np1b\] prepare ([\d.]+)s", ln)
        if m and "np1b_total" not in out:
            out["np1b_total"] = float(m.group(1))
        m = re.match(r"\[np2\] v18 prepare ([\d.]+)s, check \+ warm ([\d.]+)s.*total ([\d.]+)s", ln)
        if m and "np2" not in out:
            out["np2"] = dict(v18=float(m.group(1)), check_warm=float(m.group(2)), total=float(m.group(3)))
        m = re.match(r"\[np2\] v18 skipped at (\d+)s \(deadline (\d+)s\)", ln)
        if m:
            out["np2_skipped"] = dict(at=float(m.group(1)), deadline=float(m.group(2)))
        m = re.search(r"\] \S+: loaded, prepare ([\d.]+) s \((\d+) s incl\. import\)", ln)
        if m:
            out["driver_prepare"], out["driver_import_prepare"] = float(m.group(1)), float(m.group(2))
        m = re.search(r"import\+prepare ([\d.]+) s \(prepare ([\d.]+) s\)", ln)
        if m:
            out["driver_import_prepare"], out["driver_prepare"] = float(m.group(1)), float(m.group(2))
        if ln.startswith("[path]") or ln.startswith("[o1]"):
            out.setdefault("notes", []).append(ln[:220])
        m = re.match(r"\[gld\] (.+)", ln)
        if m:
            out.setdefault("gld", []).append(m.group(1))
    out["steps"] = steps
    if "np2" in out and "np1b_total" in out:
        out["selftest_derived"] = round(out["np2"]["total"] - out["np2"]["v18"] - out["np2"]["check_warm"] - out["np1b_total"], 1) + 0.0   # + 0.0: no "-0.0"
    if "driver_prepare" in out:
        last = out["np2"]["total"] if "np2" in out else out.get("np1b_total")
        out["remainder_derived"] = round(out["driver_prepare"] - last, 1)
    return out


# ------------------------------------------------------------------------------------------------ kernels
def floor_index(side):
    fl = json.loads((DATA / f"floors_{side}.json").read_text())
    idx = {}
    for r in fl["kernels"]:
        idx.setdefault(r["shape"], []).append(r)
    return idx


def shape_key(label):
    from_label = dict(re.findall(r"(\w+)=(\S+(?: \d+)?)", label))
    return int(from_label["batch"]), from_label["layer"], from_label["load"]


def tt_shape_id(label, load):
    """judge words (tt.roles.shape_id) of an FT-1 shape label, to find the floor rows"""
    c = dict(re.findall(r"(\w+)=(.+?)(?= \w+=|$)", label))
    ql = f" q_len={c['q_len']}" if c.get("q_len", "1") != "1" else ""
    sp = f" spread={c['spread']}" if c.get("spread", "fixed") != "fixed" else ""
    return f"batch={c['batch']} ctx={c['ctx']} layer={c['layer']} load={load}{ql}{sp}"


def cause(text, tag):
    return dict(text=text, tag=tag)


def kernel_model(fname, sh, k, prev, nxt, frow, ft1, stp, host, hw, pdl_src, judge_sh):
    sms = hw["sms"]
    ctas = k["launch"]["grid"][0] * k["launch"]["grid"][1] * k["launch"]["grid"][2]
    thr = k["launch"]["block"][0] * k["launch"]["block"][1] * k["launch"]["block"][2]
    # display role: FT-1's graph-position role (qkv before attention, unpooler after the MoE, ...); the timing_table role table
    # (tt/roles.py SK2_ROLE) only where FT-1 says dense_group (T > 32). The two disagree at d32 only (pooler <-> unpooler swapped in
    # SK2_ROLE); the floor is the same there (both 67.1 MB at T = 32), so only the label differs. The line is shown in the causes.
    role = k["role_ft1"] if k["role_ft1"] != "dense_group" else ROLE_KEY[frow["role"]]
    if role == "pooler+router" and "folded" not in frow["floor_note"]:
        role = "pooler"
    tt_disp = ROLE_KEY[frow["role"]].replace("pooler+router", "pooler")
    role_note = None if tt_disp == role.replace("pooler+router", "pooler") else (
        f"Role by graph position (FT-1 ft1_trace.roles) = {role}; the timing_table role table (tt/roles.py SK2_ROLE) says "
        f"{tt_disp} for this instance. Same floor either way here; the label in the window-B final tables follows SK2_ROLE.")
    fnom, fach = num(frow["floor_nominal_us"]), num(frow["floor_achievable_us"])
    bytes_mb, gflop = num(frow["bytes_floor_mb"]), num(frow["flop_floor_gflop"])
    ex = k["exA"]
    gap_after = nxt["gap"] if nxt else None
    succ_ovl = nxt["ovl"] if nxt else None
    K = dict(pos=k["pos"], name=k["name"], short=k["short"], role=role, tt_role=frow["role"], ft1_role=k["role_ft1"],
             grid=k["launch"]["grid"], block=k["launch"]["block"], ctas=ctas, threads=thr, regs=k["launch"]["regs"],
             smem=k["launch"]["smem"], waves=round(ctas / sms, 3),
             start=f3(k["start"]), end=f3(k["end"]), dur=f3(k["dur"]), dur_p10=f3(k["dur_p10"]), dur_p90=f3(k["dur_p90"]),
             start_p10=f3(k["start_p10"]), start_p90=f3(k["start_p90"]), exA=f3(ex), exB=f3(k["exB"]), ovl=f3(k["ovl"]),
             gap=f3(k["gap"]), gap_after=f3(gap_after), succ_ovl=f3(succ_ovl),
             wait_before=f3(host["head_us"] if k["pos"] == 0 else (k["gap"] if k["gap"] > 0 else k["ovl"])),
             wait_before_kind=("head" if k["pos"] == 0 else "idle" if k["gap"] > 0 else "pdl" if k["ovl"] > 0 else "none"),
             wait_after=f3(gap_after if gap_after and gap_after > 0 else 0.0) if nxt else None,
             floor=dict(nom=fnom, bind=frow["binding_nominal"], kind=frow["floor_kind"], bytes_mb=bytes_mb, gflop=gflop,
                        byte_us=num(frow["byte_floor_nominal_us"]), flop_us=num(frow["flop_floor_nominal_us"]), ach=fach,
                        ach_bw=num(frow["achievable_bw_tbps"]), ach_basis=frow["achievable_basis"],
                        latency_us=num(frow["floor_latency_us"]), note=frow["floor_note"]),
             ratio=round(ex / fnom, 2) if fnom else None, ratio_ach=round(ex / fach, 2) if fach else None,
             above_floor=f3(ex - fnom) if fnom else None,
             eff_tbps=round(bytes_mb * 1e6 / (ex * 1e-6) / 1e12, 3) if bytes_mb and ex else None,
             stamps=stp, why=ft1.get("why_hypothesis", ""), falsifier=ft1.get("falsifier_test", ""),
             mechanism=ft1.get("mechanism", ""), evidence=ft1.get("evidence", ""))
    if K["eff_tbps"] is not None:
        K["eff_pct"] = round(100 * K["eff_tbps"] * 1e12 / BW, 1)
    # ---------------------------------------------------------------- wait before
    B = []
    if k["pos"] == 0:
        B.append(cause(f"{host['head_us']:.2f} µs (p10 {host['head_p10']:.2f}, p90 {host['head_p90']:.2f}) from the end of the FT-1 "
                       f"driver's L2-flush kernel to the start of this first graph kernel.", "trace"))
        B.append(cause(f"The host had enqueued this replay's cudaGraphLaunch at least {host['host_lead_min_us']:.0f} µs earlier "
                       f"(median {host['host_lead_us']:.0f} µs), so the host was not what the GPU waited for.", "trace"))
        B.append(cause("The gap is the GPU front end starting the graph after the preceding stream work (launch latency).", "inference"))
        if judge_sh:
            B.append(cause(f"The judge subtracts a fixed graph-replay cost from both sides: overhead_ns = {judge_sh['overhead_us']:.2f} µs "
                           f"in the {fname} judge profile (TASK.md: 'about 4 µs').", "judge"))
    elif k["gap"] > 0:
        B.append(cause(f"GPU idle {k['gap']:.2f} µs: {prev['short']} ended, then this kernel started. No kernel was resident.", "trace"))
        B.append(cause(f"At T = {sh['T']} tokens the launches are plain stream-ordered, without PDL: {pdl_src}. So this kernel "
                       f"is launched only when its predecessor has fully completed.", "source"))
        B.append(cause("The idle time is the dependent-launch latency of a graph node without programmatic early launch.", "inference"))
    elif k["ovl"] > 0:
        B.append(cause(f"Programmatic dependent launch: started {k['ovl']:.2f} µs before {prev['short']} ended (its pre-wait "
                       f"window). The GPU is never idle here.", "trace"))
        B.append(cause("During that window its CTAs run the prologue (weights / inputs no kernel in this call writes) and then block in "
                       "griddepcontrol.wait until the predecessor's data is visible (file docstring 'Launch order').", "source"))
        if stp:
            B.append(cause(f"Median CTA spends {stp['pdl_wait']:.3f} µs from entry to griddepcontrol.wait returning "
                           f"({stp['ctas']} CTAs; stamp copy, A/A +0.38 µs).", "stamps"))
        else:
            B.append(cause("How much of the pre-wait window is blocked vs useful prologue is not measured for this kernel / file / shape "
                           "(stamps exist only for stack10 sk2 + MoE kernels at d1s, v1s, d16s).", "inference"))
    else:
        B.append(cause("Started exactly as the predecessor ended (no idle, no overlap).", "trace"))
    # ---------------------------------------------------------------- wait after
    A = []
    if nxt is None:
        A.append(cause("Last kernel of the replay: the replay span ends here. Whatever the judge's end event adds after this is "
                       "inside its subtracted replay overhead (not traced per kernel).", "inference"))
    elif nxt["gap"] > 0:
        A.append(cause(f"GPU idle {nxt['gap']:.2f} µs until {nxt['short']} starts (no PDL at T = {sh['T']}).", "trace"))
    else:
        A.append(cause(f"No idle time after: {nxt['short']} was already resident for its last {nxt['ovl']:.2f} µs (PDL early launch).",
                       "trace"))
        A.append(cause("Those overlapped µs are counted in THIS kernel's exec (rule A: overlap credited to the earlier kernel). "
                       "Under rule B they move to the successor.", "computed"))
    if stp and stp.get("tail") is not None:
        A.append(cause(f"Inside the kernel: the last CTA ends {stp['tail']:.3f} µs after the median CTA (tail).", "stamps"))
        A.append(cause("During that tail most SMs have finished their CTA of this kernel while the stragglers run.", "inference"))
    # ---------------------------------------------------------------- exec vs floor
    E = [cause(f"Exec {ex:.2f} µs = exclusive time (rule A, median of {sh['used']} replays); node duration {k['dur']:.2f} µs "
               f"(p10 {k['dur_p10']:.2f}, p90 {k['dur_p90']:.2f}); rule B {k['exB']:.2f} µs.", "trace")]
    if fnom and fnom > 0:
        E.append(cause(f"Floor = max(bytes {bytes_mb:.2f} MB / 4.8 TB/s = {K['floor']['byte_us']:.2f} µs, FLOPs {gflop:.3f} GFLOP / "
                       f"989 TFLOP/s = {K['floor']['flop_us']:.2f} µs) = {fnom:.2f} µs, {frow['binding_nominal']}-bound "
                       f"({frow['floor_note'][:140]}).", "computed"))
        E.append(cause(f"Exec / floor = {K['ratio']:.2f}x, {ex - fnom:.2f} µs above the floor.", "computed"))
        if K.get("eff_tbps") is not None and frow["binding_nominal"] == "bytes":
            E.append(cause(f"Minimum bytes over exec time = {K['eff_tbps']:.2f} TB/s ({K['eff_pct']:.0f} % of 4.8 TB/s). Real traffic "
                           "can exceed the minimum (re-reads, workspaces), so this is a lower bound on the achieved rate.", "computed"))
        if fach:
            E.append(cause(f"Achievable floor {fach:.2f} µs: the same bytes at the measured single-kernel stream rate "
                           f"{K['floor']['ach_bw']:.2f} TB/s for {bytes_mb:.1f} MB (job-0245 curve); exec / achievable = "
                           f"{K['ratio_ach']:.2f}x.", "computed"))
        if K["floor"]["kind"] == "latency":
            E.append(cause(f"The byte floor is below the measured no-op graph-node latency {K['floor']['latency_us']:.3f} µs, so the "
                           "floor here is a latency floor.", "computed"))
    else:
        E.append(cause("no floor (the reference formula assigns this kernel no bytes or FLOPs).", "computed"))
    E.append(cause(f"Launch: {ctas} CTAs x {thr} threads, {K['regs']} regs/thread, {K['smem'] / 1024:.0f} KiB smem/CTA; "
                   f"{ctas / sms:.2f} CTAs per SM on {sms} SMs" + (f": at least {sms - ctas} SMs get no CTA" if ctas < sms else "")
                   + ".", "trace"))
    if stp:
        E.append(cause(f"Stamps: work (wait return -> last CTA end) {stp['work']:.3f} µs of the {stp['node_us']:.3f} µs node.", "stamps"))
    if ft1.get("why_hypothesis"):
        E.append(cause(ft1["why_hypothesis"], "hypothesis"))
    if ft1.get("falsifier_test"):
        E.append(cause("Test that would decide it: " + ft1["falsifier_test"], "hypothesis"))
    if ft1.get("mechanism"):
        E.append(cause(ft1["mechanism"], "mechanism"))
    if role_note:
        E.append(cause(role_note, "computed"))
    K["role_note"] = role_note
    K["causes"] = dict(before=B, after=A, exec=E)
    return K


def build():
    hw = hw_check()
    busy, tot = ft1_rows()
    stp_all = stamps()
    jd = {f: judge(f) for f in SIDE_FILE.values()}
    pdl_line = {f: line_of(SRC[f], r"^PDL_MAX_T = ") for f in SIDE_FILE.values()}
    traces = {s: json.loads((DATA / f"trace_{s}.json").read_text()) for s in SIDE_FILE}
    floors = {s: floor_index(s) for s in SIDE_FILE}
    shapes = []
    for i in range(12):
        sh_any = traces["cand"]["shapes"][i]
        jkey = shape_key(sh_any["label"])
        S = dict(idx=i, tag=sh_any["tag"], T=sh_any["T"], text=sh_any["text"], load=sh_any["load"], weight=sh_any["weight"],
                 files={})
        for side, fname in SIDE_FILE.items():
            sh = traces[side]["shapes"][i]
            assert sh["tag"] == S["tag"]
            fr = floors[side][tt_shape_id(sh["label"], sh["load"])]
            fr_by = {}
            for r in fr:   # floor rows are sorted by gain: match each graph kernel by its exact (duration, rule A, rule B) triple
                fr_by.setdefault(tuple(round(float(r[c]), 3) for c in ("dur_us", "excl_rule_a_us", "excl_rule_b_us")), []).append(r)
            fr_o = []
            for k in sh["kernels"]:
                c = fr_by[tuple(round(k[c], 3) for c in ("dur", "exA", "exB"))]
                assert len(c) == 1, (fname, sh["tag"], k["short"])
                fr_o.append(c[0])
            fr = fr_o
            b = busy[(fname, sh["tag"])]
            assert [r["item"] for r in b] == [k["short"] for k in sh["kernels"]], (fname, sh["tag"])
            ln, txt = pdl_line[fname]
            pdl_src = f"{SRC[fname]}:{ln} `{txt.split('#')[0].strip()}` (comment: '{txt.split('#', 1)[1].strip()}')"
            js = jd[fname]["shapes"].get(jkey)
            ks = []
            for j, k in enumerate(sh["kernels"]):
                stp = stp_all.get((sh["tag"], j)) if fname == "stack10" else None
                if stp:
                    assert abs(stp["node_us"] - k["dur"]) < 0.002, (sh["tag"], j)
                ks.append(kernel_model(fname, sh, k, sh["kernels"][j - 1] if j else None,
                                       sh["kernels"][j + 1] if j + 1 < len(sh["kernels"]) else None,
                                       fr[j], b[j], stp, sh["host"], hw, pdl_src, js))
            t = tot[(fname, sh["tag"])]
            roles = {}
            for k in ks:
                roles[k["role"]] = round(roles.get(k["role"], 0.0) + k["exA"], 3)
            S["files"][fname] = dict(
                span=f3(sh["span"]), span_p10=f3(sh["span_p10"]), span_p90=f3(sh["span_p90"]), used=sh["used"],
                dropped=sh["dropped"], streams=sh["streams"], host={k: f3(v) if isinstance(v, float) else v for k, v in sh["host"].items()},
                clean_us=num(t["clean_us"]), sol_us=num(t["floor_sol_us"]), sglang_ft1_us=num(t["sglang_us"]),
                floor_actual_us=num(t["floor_actual_us"]), judge=js,
                idle_total=f3(sum(k["gap"] for k in ks)), overlap_total=f3(sum(k["ovl"] for k in ks)),
                floor_sum=f3(sum(k["floor"]["nom"] or 0 for k in ks)), exec_by_role=roles, kernels=ks)
        shapes.append(S)
    prep = {k: dict(parse_prepare(p, side), title=t) for k, (p, t, side) in LOGS.items()}
    v18_line = line_of(SRC["stack10"], r"^def _np2_v18_prepare")
    lim_line = line_of("problems/decode_layer/TASK.md", r"runs once, untimed, for up to 300 s")
    run_line = line_of("problems/decode_layer/TASK.md", r"A run has \d+ minutes in all")
    timed = [line_of("problems/decode_layer/TASK.md", p) for p in (r"captured as a CUDA graph and timed by replaying",
                                                                    r"Every timed replay starts with a cold L2",
                                                                    r"subtracts a graph replay's fixed cost")]
    model = dict(
        hw=hw, ft1_clock=ft1_clock(), sources=dict(src=SRC, judge=JUDGE, ft1=FT1_CSV, stamps=STAMPS),
        sqlite={s: traces[s]["sqlite"] for s in SIDE_FILE}, streams_in_db={s: traces[s]["streams_in_db"] for s in SIDE_FILE},
        judge={f: dict(job=jd[f]["job"], summary=jd[f]["summary"]) for f in jd},
        shapes=shapes, prepare=prep,
        task=dict(prepare_limit=lim_line, run_limit=run_line, timed=timed, v18_def=v18_line),
    )
    return model


def md5(p):
    return hashlib.md5((REPO / p).read_bytes()).hexdigest()


def main():
    m = build()
    for s in SIDE_FILE:
        INPUTS.update([m["sqlite"][s], f"h200/results/ft1/decode/p2/plan_{s}.json"])
    INPUTS.update(["h200/results/ft1/decode/p1/time_main.json", "h200/results/ft1/decode/p1/time_aa.json",
                   "dev/research/windowB_results_2026-10-31/configs/final/windowB_ft1/decode_stack10.json",
                   "dev/research/windowB_results_2026-10-31/configs/final/windowB_ft1/decode_board.json",
                   "dev/research/timing_table/measured_floors_earlier/tt_stream.json", "h200/results/floors_b/tt_noop.json",
                   "problems/decode_layer/reference.py",
                   "dev/research/windowB_results_2026-10-31/final/decode_stack10_numeric.csv",
                   "dev/research/windowB_results_2026-10-31/final/decode_v2bw4_numeric.csv", "problems/decode_layer/TASK.md"])
    m["inputs"] = [dict(path=p, md5=md5(p), bytes=(REPO / p).stat().st_size) for p in sorted(INPUTS)]
    (DATA / "model.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
    print(f"model: {len(m['shapes'])} shapes, {sum(len(f['kernels']) for s in m['shapes'] for f in s['files'].values())} kernels, "
          f"{len(m['inputs'])} inputs")


if __name__ == "__main__":
    main()
