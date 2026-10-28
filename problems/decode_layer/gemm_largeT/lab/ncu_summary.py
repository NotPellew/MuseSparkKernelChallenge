"""Summarise an ncu --page raw --csv export: one line per kernel with the GEMM-relevant metrics, and the top stall reasons.
usage: python3 ncu_summary.py raw.csv"""
import csv
import sys

COLS = [("gpu__time_duration.sum", "us", 1e-3), ("launch__grid_size", "grid", 1), ("launch__block_size", "blk", 1),
        ("launch__cluster_dim_x", "clx", 1), ("launch__cluster_dim_y", "cly", 1),
        ("launch__waves_per_multiprocessor", "waves", 1), ("launch__registers_per_thread", "regs", 1),
        ("dram__bytes_read.sum", "dramMB", 1e-6), ("lts__t_bytes.sum", "l2MB", 1e-6),
        ("dram__throughput.avg.pct_of_peak_sustained_elapsed", "dram%", 1),
        ("lts__throughput.avg.pct_of_peak_sustained_elapsed", "l2%", 1),
        ("sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active", "tens%act", 1),
        ("sm__throughput.avg.pct_of_peak_sustained_elapsed", "sm%", 1),
        ("sm__warps_active.avg.pct_of_peak_sustained_active", "occ%", 1)]


def main(path):
    rows = list(csv.reader(open(path)))
    hdr = rows[0]
    idx = {h: i for i, h in enumerate(hdr)}
    data = [r for r in rows[2:] if len(r) == len(hdr)]
    name_col = idx.get("Kernel Name", idx.get("Function Name"))
    nvtx = [h for h in hdr if h.startswith("NVTX") or "nvtx" in h.lower()]
    stall_cols = [h for h in hdr if h.startswith("smsp__average_warp_latency_issue_stalled_") or
                  (h.startswith("smsp__average_warps_issue_stalled_") and h.endswith("_per_issue_active.ratio"))]
    for r in data:
        parts = []
        for m, lab, sc in COLS:
            if m in idx and r[idx[m]] not in ("", "n/a"):
                try:
                    parts.append(f"{lab} {float(r[idx[m]].replace(',', '')) * sc:.1f}")
                except ValueError:
                    pass
        tag = " ".join(r[idx[h]] for h in nvtx if r[idx[h]])[:40]
        print(f"[{tag}] {r[name_col][:70]}\n    " + "  ".join(parts))
        st = []
        for h in stall_cols:
            try:
                st.append((float(r[idx[h]].replace(',', '')), h.split("stalled_")[1].replace("_per_issue_active.ratio", "")))
            except ValueError:
                pass
        st.sort(reverse=True)
        if st:
            print("    stalls/issue: " + ", ".join(f"{n} {v:.2f}" for v, n in st[:6]))


if __name__ == "__main__":
    main(sys.argv[1])
