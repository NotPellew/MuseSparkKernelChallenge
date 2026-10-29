"""rr minus w per shape for every stamp quantity (results/p4_w.json, results/p4_rr.json). usage: python3 p4_compare.py"""
import json, os
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
w = json.load(open(os.path.join(H, "p4_w.json")))["shapes"]
r = json.load(open(os.path.join(H, "p4_rr.json")))["shapes"]
keys = ["sk_end_max", "gap_after_pred", "moe_entry_minus_sk_end", "moe_wait_med", "prologue", "tables", "phaseA", "phaseB",
        "tail", "moe_span", "moe_incr_proxy"]
print("shape | " + " | ".join(keys))
for a, b in zip(w, r):
    print(f"T={a['T']:2d} {a['text'][:30]} | " + " | ".join(f"{a['q'].get(k, 0):.2f}->{b['q'].get(k, 0):.2f} ({b['q'].get(k, 0) - a['q'].get(k, 0):+.2f})" for k in keys))
