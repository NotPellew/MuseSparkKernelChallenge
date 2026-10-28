"""Turn workdist ncu raw exports into one JSON table.

usage: python3 dev/research/workdist/parse.py dev/research/workdist/results
Reads <tag>.order.json + <tag>_raw.csv for every tag that has both, writes rows.json.
"""
import csv
import json
import math
import os
import re
import sys

SMS = 132


def num(cell):
    if cell is None:
        return float("nan")
    v = cell.split("(")[0].strip().replace(",", "")
    try:
        return float(v)
    except ValueError:
        return float("nan")


def instances(cell):
    if not cell or "(" not in cell or ")" not in cell:
        return []
    inner = cell[cell.index("(") + 1:cell.rindex(")")]
    out = []
    for x in inner.split(";"):
        x = x.strip().replace(",", "")
        if not x:
            continue
        try:
            out.append(float(x))
        except ValueError:
            out.append(float("nan"))
    return out


def short(n):
    n = n.replace("void ", "")
    m = re.match(r"(?:<unnamed>::|okc::|qb_[0-9a-f]+::)?([A-Za-z_0-9]+)", n)
    return (m.group(1) if m else n)[:32]


def label(text):
    b = re.search(r"batch (\d+)", text).group(1)
    return f"{'verify' if 'q_len 8' in text else 'decode'} {b} {'sliding' if 'sliding' in text else 'full'}"


def stage_labels(names):
    lab, stage = [], "qkv"
    for n in names:
        low = n.lower()
        if "attn" in low:
            stage = "attn"
        elif "_boundary1" in n:
            stage = "bnd1"
        elif "_route" in n:
            stage = "route"
        elif "moe" in low:
            stage = "moe"
        elif "_boundary2" in n:
            stage = "bnd2"
        else:
            stage = {"qkv": "qkv", "attn": "o", "o": "o", "bnd1": "pr", "pr": "pr", "route": "moe",
                     "moe": "un", "un": "un", "bnd2": "bnd2"}[stage]
        lab.append(stage)
    return lab


def load_raw(path):
    rows = list(csv.reader(open(path, errors="replace")))
    h = next(i for i, r in enumerate(rows) if r and r[0] == "ID")
    hdr = rows[h]
    body = [r for r in rows[h + 1:] if r and r[0][:1].isdigit()]
    # a units row sits between the header and the data when --print-units is set
    if body and not body[0][0][:1].isdigit():
        body = body[1:]
    body = [r for r in body if r and r[0][:1].isdigit()]
    return hdr, body


def colmap(hdr):
    return {name: i for i, name in enumerate(hdr)}


def cell(row, col, key):
    i = col.get(key)
    if i is None or i >= len(row):
        return ""
    return row[i]


def main():
    outdir = sys.argv[1]
    tags = sorted(p[:-11] for p in os.listdir(outdir) if p.endswith(".order.json"))
    all_rows = []
    for tag in tags:
        order = json.load(open(os.path.join(outdir, tag + ".order.json")))
        raw = os.path.join(outdir, tag + "_raw.csv")
        if not os.path.exists(raw):
            print(f"missing {raw}", file=sys.stderr)
            continue
        hdr, body = load_raw(raw)
        col = colmap(hdr)
        # drop the units row if load_raw kept it (first data cell of Kernel Name is a unit word)
        if body and cell(body[0], col, "Kernel Name") in ("", "dimensionless", "us", "ns", "cycle"):
            body = body[1:]
        k = 0
        sms = order.get("sms") or SMS
        for shape in order["shapes"]:
            names = shape["kernels"]
            got = body[k:k + len(names)]
            k += len(names)
            stages = stage_labels([cell(r, col, "Kernel Name") or n for r, n in zip(got, names)])
            if len(got) != len(names):
                print(f"WARN {tag} shape {shape['i']}: order {len(names)} ncu {len(got)}", file=sys.stderr)
            for n, r, stage in zip(names, got, stages):
                grid = num(cell(r, col, "launch__grid_size"))
                waves = num(cell(r, col, "launch__waves_per_multiprocessor"))
                dur = num(cell(r, col, "gpu__time_duration.sum"))
                avg = num(cell(r, col, "sm__cycles_active.avg"))
                mx = num(cell(r, col, "sm__cycles_active.max"))
                mn = num(cell(r, col, "sm__cycles_active.min"))
                sm_sum = num(cell(r, col, "sm__cycles_active.sum"))
                limit_names = (
                    "launch__occupancy_limit_blocks", "launch__occupancy_limit_registers",
                    "launch__occupancy_limit_shared_mem", "launch__occupancy_limit_warps",
                    "launch__occupancy_limit_barriers")
                limits = [num(cell(r, col, m)) for m in limit_names]
                limits = [x for x in limits if x == x and x > 0]
                # waves = grid / (sms * binding CTAs/SM). This fusion metric set only
                # requests the register limit, which is not always the binding one.
                full_limits = len(limits) == len(limit_names)
                derived = (grid / (waves * sms)) if (waves == waves and waves > 0 and grid == grid) else float("nan")
                if full_limits:
                    ctas = min(limits)
                    ctas_src = "MEASURED"
                elif derived == derived:
                    ctas = derived
                    ctas_src = "DERIVED"
                elif limits:
                    ctas = min(limits)
                    ctas_src = "MEASURED"
                else:
                    ctas = float("nan")
                    ctas_src = "missing"
                if waves == waves and waves > 1 and waves != math.floor(waves):
                    fill = waves - math.floor(waves)
                elif waves == waves and waves < 1:
                    fill = waves
                elif waves == waves:
                    fill = 1.0
                else:
                    fill = float("nan")
                imb = (1.0 - avg / mx) if (mx == mx and mx > 0 and avg == avg) else float("nan")
                loss = dur * imb if imb == imb else float("nan")
                inst = instances(cell(r, col, "sm__cycles_active.avg"))
                # a real per-SM list is one value per SM; the occupancy charts are longer
                per_sm = inst if len(inst) in (sms, 132) else []
                if per_sm and mx == mx and mx > 0:
                    idle = sum(1 for v in per_sm if v <= 0.01 * mx)
                    idle_src = "MEASURED"
                elif grid == grid:
                    idle = max(0, int(sms) - min(int(grid), int(sms)))
                    idle_src = "DERIVED"
                else:
                    idle, idle_src = float("nan"), "missing"
                rd = num(cell(r, col, "dram__bytes_read.sum"))
                wr = num(cell(r, col, "dram__bytes_write.sum"))
                tb = num(cell(r, col, "dram__throughput.avg.pct_of_peak_sustained_elapsed"))
                weight = 46 if "sliding" in shape["text"] else 16
                all_rows.append({
                    "shape": label(shape["text"]), "i": shape["i"], "T": shape["T"], "weight": weight,
                    "stage": stage, "kernel": short(cell(r, col, "Kernel Name") or n),
                    "grid": grid, "gx": num(cell(r, col, "launch__grid_dim_x")),
                    "gy": num(cell(r, col, "launch__grid_dim_y")),
                    "gz": num(cell(r, col, "launch__grid_dim_z")),
                    "block": num(cell(r, col, "launch__block_size")),
                    "bx": num(cell(r, col, "launch__block_dim_x")),
                    "ctas_sm": ctas, "ctas_src": ctas_src, "waves": waves, "fill": fill,
                    "dur_us": dur, "act_avg": avg, "act_max": mx, "act_min": mn, "act_sum": sm_sum,
                    "imb": imb, "loss_us": loss, "idle": idle, "idle_src": idle_src,
                    "dram_mb": (rd + wr) / 1e6 if rd == rd else float("nan"),
                    "dram_pct": tb, "per_sm_n": len(per_sm), "tag": tag,
                })
        if k != len(body):
            print(f"WARN {tag}: consumed {k} of {len(body)} ncu rows", file=sys.stderr)
    dest = os.path.join(outdir, "rows.json")
    json.dump(all_rows, open(dest, "w"), indent=1)
    print(f"rows {len(all_rows)} -> {dest}")
    # ranked preview, glue at T<=32 held out
    glue = lambda r: r["stage"] in ("bnd1", "route", "bnd2") and r["T"] <= 32
    ranked = sorted((r for r in all_rows if not glue(r) and r["loss_us"] == r["loss_us"]),
                    key=lambda r: -(r["loss_us"] * r["weight"]))
    print("rank  us*w   loss_us  shape                 stage  kernel")
    for r in ranked[:12]:
        print(f"{r['loss_us'] * r['weight']:8.1f} {r['loss_us']:7.2f}  {r['shape']:<22} {r['stage']:<6} {r['kernel']}")


if __name__ == "__main__":
    main()
