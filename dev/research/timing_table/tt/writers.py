import csv
import os

from .table import COLUMNS


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".") if abs(v) < 1e7 else f"{v:.6g}"
    return v


def write_csv(path, rows, columns=None):
    columns = columns or COLUMNS
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        for r in rows:
            w.writerow([_fmt(r.get(c, "")) for c in columns])


def _short(s, n=48):
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def _cell(v, nd=2):
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v).replace("|", "/")


NUM_MD = [("#", None), ("shape", "shape"), ("operation", "operation"), ("clean µs", "clean_us"), ("% shape", "pct_of_shape_total"),
          ("floor nom µs", "floor_nominal_us"), ("bind", "binding_nominal"), ("floor ach µs", "floor_achievable_us"), ("floor kind", "floor_kind"),
          ("verdict (nominal)", "verdict_nominal"), ("gain nom µs", "gain_nominal_us"), ("gain ach µs", "gain_achievable_us"), ("Δscore % nom", "gain_nominal_score_pct"),
          ("moved", "time_moved"), ("moved to/from", "moved_to_from"), ("phase split source", "phase_split_pass"), ("source", "clean_source"), ("pass", "clean_pass")]


def write_md(path, title, preface, rows, cols=NUM_MD, limit=None, extra=""):
    with open(path, "w") as fh:
        fh.write(f"# {title}\n\n{preface}\n\n")
        fh.write("| " + " | ".join(c[0] for c in cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n")
        for n, r in enumerate(rows[:limit] if limit else rows, 1):
            cells = []
            for h, key in cols:
                v = n if key is None else r.get(key, "")
                cells.append(_cell(_short(v, 60) if key in ("operation", "phase_split_pass", "clean_source", "clean_pass", "verdict_nominal", "shape", "kernel", "moved_to_from") else v))
            fh.write("| " + " | ".join(cells) + " |\n")
        fh.write(extra)
