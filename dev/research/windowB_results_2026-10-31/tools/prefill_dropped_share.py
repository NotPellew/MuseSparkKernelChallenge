#!/usr/bin/env python3
"""Prefill: the ncu-share phase rows the table does NOT emit  ->  out_final/prefill_dropped_share_rows.csv  (KernelLab 31v ruling 2, optional file).

Why rows are dropped (tt/table.py, phases loop): a phase row is attached only to a NON-group kernel of its role (the group row carries the floor, its
members carry none), and only to a kernel found in the nsys node trace.  So two kinds of ncu-share observations have no row in prefill_numeric.csv:
  in_group_kernel      the phase belongs to a kernel (role + replay position) that is a member of a group row (prefill's cuBLAS `dense_group`, the `attn` group)
  unmatched_ncu_block  the ncu block was not found in kernels_n.csv (PhaseObs.kernel_pos None, role `unmapped`: "attached to no kernel row")
This file lists them (DESCRIPTIVE: PC-sampling shares x the kernel's clean time; a share is not a time, no gain is computed, P4 as for the kept ncu rows).
It is a SEPARATE file outside the agent CSV (the frozen md5 does not move).  Nothing here changes a number of any table.
Cross-check (asserted): kept phase rows in prefill_numeric.csv + rows in this file = all ncu_share observations the inputs deliver.
usage (repo root): python3 dev/research/windowB_results_2026-10-31/tools/prefill_dropped_share.py     (run_pipeline.sh: after run_all.py/mark_p4.py, before finalize.py)"""
import csv, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
R = ROOT / "dev/research/windowB_results_2026-10-31"
sys.path.insert(0, str(ROOT / "dev/research/timing_table"))
sys.path.insert(0, str(R / "tools"))
from tt import inputs                              # noqa: E402
from tt.roles import shape_id                      # noqa: E402
import finalize                                    # noqa: E402  (p4_of only; its main() is not run)

CFG = R / "configs/final/windowB/prefill.json"
NUM = R / "out_final/windowB/windowB_prefill_hard2b__final_numeric.csv"
OUT = R / "out_final/prefill_dropped_share_rows.csv"
LABEL = ("DESCRIPTIVE (not a table row): ncu PC-sampling share x the kernel's clean time (overlap not resolved); a share is not a time, "
         "no gain, no floor; no 'why' text")
COLS = ["row_kind", "shape", "kernel_pos", "kernel", "role", "group_row", "phase", "phase_share_pct", "kernel_clean_us", "phase_us_share_x_clean",
        "affected_by_ruling4", "ncu_note", "source_file", "p4_status", "label"]


def main():
    cfg = json.loads(CFG.read_text())
    ctx = inputs.load_config(cfg, str(ROOT))
    table = cfg["table"]
    num = list(csv.DictReader(open(NUM, newline="")))
    kept = {r["row_id"] for r in num if r["op_type"] == "phase"}
    krow = {r["row_id"]: r for r in num if r["op_type"] == "kernel"}
    grow = {(r["shape"], r["role"]): r for r in num if r["op_type"] == "group"}
    out, n_all = [], 0
    for sid, ph in ctx.phases.items():
        so = ctx.shapes[sid]
        has_prep_t = any("attn_prep_kernel<" in k.name for k in so.kernels)
        n_attn_wo_prep_t = sum(1 for k in so.kernels if re.search(r"attn_(fwd|combine2|prep2)_kernel|attn_kernel", k.name))
        for p in ph:
            if p.method != "ncu_share":
                raise SystemExit(f"{sid}: unexpected phase method {p.method}")
            n_all += 1
            rid = f"{table}|{sid}|k{p.kernel_pos}|p{p.order}" if p.kernel_pos is not None else None
            if rid in kept:
                continue
            base = dict(shape=sid, phase=p.phase, phase_share_pct=round(100 * p.share, 4), ncu_note=p.note, source_file=p.source,
                        p4_status=finalize.p4_of(p.source), label=LABEL)
            if p.kernel_pos is None:
                base.update(row_kind="unmatched_ncu_block", kernel="(ncu block not found in kernels_n.csv)", role=p.kernel_role,
                            kernel_pos="", group_row="", kernel_clean_us="", phase_us_share_x_clean="",
                            affected_by_ruling4=("yes: before ruling 4 these rows were pinned on the then-unmapped attn_prep_kernel<N> kernel of this shape" if has_prep_t else "no"))
            else:
                kr = krow.get(f"{table}|{sid}|k{p.kernel_pos}")
                if kr is None:
                    raise SystemExit(f"{sid}: phase of kernel pos {p.kernel_pos} has no kernel row")
                g = grow.get((sid, kr["role"]))
                if g is None:
                    raise SystemExit(f"{sid}: phase row of non-group kernel pos {p.kernel_pos} ({kr['kernel']}) was not emitted")
                clean = float(kr["clean_us"])
                base.update(row_kind="in_group_kernel", kernel=kr["kernel"], role=kr["role"], kernel_pos=p.kernel_pos, group_row=g["operation"],
                            kernel_clean_us=clean, phase_us_share_x_clean=round(p.share * clean, 4),
                            affected_by_ruling4=("yes: this role is a group only since attn_prep_kernel< maps to `attn`" if (kr["role"] == "attn" and has_prep_t and n_attn_wo_prep_t == 1) else "no"))
            out.append(base)
    n_kept = sum(1 for r in num if r["op_type"] == "phase")
    assert n_kept + len(out) == n_all, (n_kept, len(out), n_all)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, COLS)
        w.writeheader()
        w.writerows(out)
    by = {}
    for r in out:
        k = (r["row_kind"], r["affected_by_ruling4"][:3])
        by[k] = by.get(k, 0) + 1
    print(f"{OUT.relative_to(ROOT)}: {len(out)} rows (kept in the table: {n_kept}; all ncu_share observations: {n_all})")
    for k, v in sorted(by.items()):
        print("  ", k, v)


if __name__ == "__main__":
    main()
